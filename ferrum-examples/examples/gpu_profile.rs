//! Per-step profile of `train_shakespeare` training: what one step asks of
//! the GPU.
//!
//!     cargo run --release --example gpu_profile -- --data input.txt [--device cuda]
//!         [--batch 16] [--seq 128] [--warmup 5] [--steps 20] [--profile]
//!
//! Same model and optimizer as `train_shakespeare` (5 layers, 128 wide).
//! After `--warmup` steps (kernel compilation, first allocations) it runs
//! `--steps` more and prints, per step: kernel launches, cuBLAS calls,
//! `cuMemAlloc`/`cuMemFree` calls, host-to-device, device-to-host and
//! device-to-device copies with their bytes, memsets, explicit syncs, driver
//! symbol lookups, and allocations served from the cache, all counted by
//! `ferrum_core::gpu::stats`. It ends with one line,
//!
//!     PROFILE device=.. batch=.. seq=.. step_ms=.. tokens_per_sec=.. launches=.. ...
//!
//! for scripts. `step_ms` is wall time per step (each step reads its loss
//! back, so queued GPU work is included).
//!
//! `--profile` (or `FERRUM_GPU_PROFILE=1`) also synchronizes the device
//! around every counted call and reports the time spent in each kind of
//! call: cuBLAS, NVRTC kernels, copies, allocation and free. What is left of
//! the step is host time (Rust, autograd, launch overhead). The syncs make
//! that step slower than a normal one; the split is the useful part, and the
//! unprofiled `step_ms` of a run without `--profile` is the speed.
//!
//! Per-op attribution: one more set of `--steps` steps (the profiled steps
//! when `--profile` is given, otherwise extra unsynchronized ones) runs with
//! `gpu::set_op_attribution(true)`, which tags every kernel launch and cuBLAS
//! call with its op (`mul`, `copy_strided`, `softmax`, `gemm`...), the phase
//! of the step (forward, backward, optimizer) and the layer type (embedding,
//! attention, rmsnorm, swiglu, residual, lm_head, cross_entropy, clip_grad,
//! adamw; set in `ferrum_examples::lm`). It prints, per step, the top 15 ops
//! by launch count and (with `--profile`) by GPU time, the launches of every
//! phase x layer group and op, a check that the groups sum to the launch
//! counter, and one line
//!
//!     PROFILE_OPS steps=.. launches=.. attributed=.. top_launches=op:n,.. top_ms=op:ms,.. phase=.. layer=..
//!
//! For ops that note their shapes (softmax, log_softmax, softmax_backward)
//! it also prints the shape, dtype and dim each ran on and the memory floor:
//! bytes read plus written divided by `--peak-gbs` (default 320, a T4's
//! peak), next to the measured time per call.
//!
//! `--top N` changes 15; `--no-ops` skips the attribution steps. The
//! steps before them, which give `step_ms`, run with attribution off.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use ferrum::core::gpu::{self, GpuEvent, OpCount, OpKey, EVENT_NAMES, N_EVENTS};
use ferrum::core::Device;
use ferrum::data::text::{split_by_position, CharTokenizer, Tokenizer};
use ferrum_examples::lm::{LmConfig, Trainer};

struct Args {
    data: PathBuf,
    device: Device,
    batch: usize,
    seq: usize,
    warmup: usize,
    steps: usize,
    profile: bool,
    top: usize,
    ops: bool,
    peak_gbs: f64,
}

fn parse_args() -> Args {
    let mut a = Args {
        data: PathBuf::new(),
        device: Device::Cuda(0),
        batch: 16,
        seq: 128,
        warmup: 5,
        steps: 20,
        profile: false,
        top: 15,
        ops: true,
        peak_gbs: 320.0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--data" => a.data = PathBuf::from(v()),
            "--device" => {
                a.device = match v().as_str() {
                    "cpu" => Device::Cpu,
                    "cuda" | "gpu" => Device::Cuda(0),
                    o => panic!("--device: expected cpu or cuda, got {o}"),
                }
            }
            "--batch" => a.batch = v().parse().expect("--batch"),
            "--seq" => a.seq = v().parse().expect("--seq"),
            "--warmup" => a.warmup = v().parse().expect("--warmup"),
            "--steps" => a.steps = v().parse().expect("--steps"),
            "--profile" => a.profile = true,
            "--top" => a.top = v().parse().expect("--top"),
            "--no-ops" => a.ops = false,
            "--peak-gbs" => a.peak_gbs = v().parse().expect("--peak-gbs"),
            o => panic!("unknown argument {o}"),
        }
    }
    assert!(!a.data.as_os_str().is_empty(), "--data is required");
    assert!(a.steps > 0, "--steps must be at least 1");
    a
}

fn main() -> ferrum::core::Result<()> {
    let a = parse_args();
    if let Device::Cuda(i) = a.device {
        if let Err(e) = ferrum_cuda::CudaDevice::new(i) {
            panic!("--device cuda:{i}: no usable CUDA device ({e})");
        }
        ferrum_cuda::backend::register_gpu_backend();
    }
    let text = std::fs::read_to_string(&a.data).expect("read --data");
    let tok = CharTokenizer::from_text(&text);
    let ids = tok.encode(&text)?;
    let (train, _) = split_by_position(&ids, 0.9);
    let total = a.warmup + a.steps;
    let cfg = LmConfig {
        vocab: tok.vocab_size(),
        d_model: 128,
        n_layers: 5,
        n_heads: 4,
        hidden: 344,
        seq_len: a.seq,
        batch: a.batch,
        lr: 3e-3,
        min_lr: 3e-4,
        // The schedule does not change the work done per step.
        warmup_steps: 20,
        total_steps: 2 * total + 21,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        grad_clip: 1.0,
        init_seed: 1,
        data_seed: 2,
    };
    let mut trainer = Trainer::new_on(cfg, train, a.device)?;
    for _ in 0..a.warmup {
        trainer.train_step()?;
    }

    // Untimed by the profiler, attribution off: the speed of a normal step.
    assert!(!gpu::op_attribution(), "op attribution must be off for the timed steps");
    let before = gpu::stats();
    let start = Instant::now();
    let mut last_loss = f64::NAN;
    for _ in 0..a.steps {
        last_loss = trainer.train_step()?.loss;
    }
    let wall = start.elapsed().as_secs_f64();
    let per_step = gpu::stats() - before;

    let n = a.steps as f64;
    let step_ms = wall / n * 1e3;
    let tokens_per_sec = (a.batch * a.seq) as f64 / (wall / n);
    println!(
        "device {:?}, batch {} x seq {} = {} tokens/step, {} warmup + {} measured steps, last loss {last_loss:.4}",
        a.device, a.batch, a.seq, a.batch * a.seq, a.warmup, a.steps
    );
    println!("step time {step_ms:.2} ms, {tokens_per_sec:.0} tokens/s\n");
    println!("{:<22} {:>12} {:>14}", "per step", "calls", "bytes");
    for i in 0..N_EVENTS {
        println!(
            "{:<22} {:>12.1} {:>14.0}",
            EVENT_NAMES[i],
            per_step.counts[i] as f64 / n,
            per_step.bytes[i] as f64 / n
        );
    }

    let c = |e: GpuEvent| per_step.count(e) as f64 / n;
    let b = |e: GpuEvent| per_step.bytes(e) as f64 / n;
    let mut line = format!(
        "PROFILE device={:?} batch={} seq={} step_ms={step_ms:.3} tokens_per_sec={tokens_per_sec:.0} \
         launches={:.0} cublas={:.0} alloc={:.0} alloc_bytes={:.0} cached_alloc={:.0} free={:.0} \
         h2d={:.0} h2d_bytes={:.0} d2h={:.0} d2h_bytes={:.0} d2d={:.0} d2d_bytes={:.0} memset={:.0} \
         syncs={:.0} lookups={:.0}",
        a.device, a.batch, a.seq,
        c(GpuEvent::Launch), c(GpuEvent::Cublas), c(GpuEvent::Alloc), b(GpuEvent::Alloc),
        c(GpuEvent::CachedAlloc), c(GpuEvent::Free), c(GpuEvent::HostToDevice),
        b(GpuEvent::HostToDevice), c(GpuEvent::DeviceToHost), b(GpuEvent::DeviceToHost),
        c(GpuEvent::DeviceToDevice), b(GpuEvent::DeviceToDevice), c(GpuEvent::Memset),
        c(GpuEvent::Sync), c(GpuEvent::SymbolLookup),
    );

    // Attribution runs: the profiled steps (counts and times), or the same
    // number of plain steps (counts only).
    gpu::reset_op_stats();
    gpu::set_op_attribution(a.ops);
    let launches_before = gpu::stats().count(GpuEvent::Launch);
    // Launches of each step: gradient clipping adds one launch per
    // parameter on the steps where the norm exceeds the limit.
    let mut step_launches: Vec<u64> = Vec::with_capacity(a.steps);
    if a.profile {
        // Same number of steps again, now with a sync around every call.
        gpu::set_profiling(true);
        let before = gpu::stats();
        let start = Instant::now();
        for _ in 0..a.steps {
            let l0 = gpu::stats().count(GpuEvent::Launch);
            trainer.train_step()?;
            step_launches.push(gpu::stats().count(GpuEvent::Launch) - l0);
        }
        let wall = start.elapsed().as_secs_f64() / n * 1e3;
        let s = gpu::stats() - before;
        gpu::set_profiling(false);
        let ms = |e: GpuEvent| s.seconds(e) / n * 1e3;
        let copies = ms(GpuEvent::HostToDevice) + ms(GpuEvent::DeviceToHost) + ms(GpuEvent::DeviceToDevice);
        let alloc = ms(GpuEvent::Alloc) + ms(GpuEvent::Free) + ms(GpuEvent::Memset);
        let counted = ms(GpuEvent::Cublas) + ms(GpuEvent::Launch) + copies + alloc;
        let host = (wall - counted).max(0.0);
        println!("\nprofiled step (sync around every call): {wall:.2} ms");
        for (name, t) in [
            ("cuBLAS", ms(GpuEvent::Cublas)),
            ("NVRTC kernels", ms(GpuEvent::Launch)),
            ("copies (H2D+D2H+D2D)", copies),
            ("alloc+free+memset", alloc),
            ("host (the rest)", host),
        ] {
            println!("  {:<22} {:>9.3} ms  {:>5.1}%", name, t, 100.0 * t / wall);
        }
        line += &format!(
            " profiled_step_ms={wall:.3} cublas_ms={:.3} kernels_ms={:.3} copies_ms={copies:.3} \
             alloc_free_ms={alloc:.3} host_ms={host:.3}",
            ms(GpuEvent::Cublas),
            ms(GpuEvent::Launch)
        );
    } else if a.ops {
        for _ in 0..a.steps {
            let l0 = gpu::stats().count(GpuEvent::Launch);
            trainer.train_step()?;
            step_launches.push(gpu::stats().count(GpuEvent::Launch) - l0);
        }
    }
    gpu::set_op_attribution(false);
    let launches = gpu::stats().count(GpuEvent::Launch) - launches_before;
    if !a.ops {
        println!("\n{line}");
        return Ok(());
    }
    let ops_line = report_ops(&gpu::op_stats(), launches, a.steps, a.top, a.profile);
    let ops_line = format!("{ops_line}{}", report_shapes(&gpu::op_stats(), a.steps, a.peak_gbs, a.profile));
    let ops_line = ops_line.replacen("PROFILE_OPS ", &format!("PROFILE_OPS device={:?} batch={} seq={} ", a.device, a.batch, a.seq), 1);
    let mut hist: BTreeMap<u64, usize> = BTreeMap::new();
    for l in &step_launches {
        *hist.entry(*l).or_default() += 1;
    }
    let hist = hist.iter().map(|(l, k)| format!("{l}x{k}")).collect::<Vec<_>>().join(",");
    println!("launches of each attributed step (launches x steps): {hist}");
    let ops_line = format!("{ops_line} step_launches={hist}");
    println!("\n{line}");
    println!("{ops_line}");
    Ok(())
}

/// Phases and layer types in report order; anything else is listed after.
const PHASES: [&str; 3] = ["forward", "backward", "optimizer"];
const LAYERS: [&str; 10] = [
    "embedding", "attention", "rmsnorm", "swiglu", "residual", "lm_head", "cross_entropy", "clip_grad", "adamw", "",
];

/// Display name of an attributed op: cuBLAS calls get a `cublas.` prefix.
fn op_label(k: &OpKey) -> String {
    match k.event {
        GpuEvent::Cublas => format!("cublas.{}", k.op),
        _ => k.op.to_string(),
    }
}

fn or_none(s: &str) -> &str {
    if s.is_empty() { "(none)" } else { s }
}

/// Print the per-op tables and return the `PROFILE_OPS` line. `ops` holds
/// `steps` steps; `launches` is the launch counter over the same steps.
fn report_ops(ops: &BTreeMap<OpKey, OpCount>, launches: u64, steps: usize, top: usize, timed: bool) -> String {
    let n = steps as f64;
    let per = |c: u64| c as f64 / n;
    let fmt_count = |c: u64| {
        let v = per(c);
        if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v:.2}") }
    };
    let is_launch = |k: &OpKey| k.event == GpuEvent::Launch;

    // By op name, over all phases and layers.
    let mut by_op: BTreeMap<String, (u64, u64, GpuEvent)> = BTreeMap::new();
    for (k, c) in ops {
        let e = by_op.entry(op_label(k)).or_insert((0, 0, k.event));
        e.0 += c.count;
        e.1 += c.nanos;
    }
    let total_ns: u64 = ops.values().map(|c| c.nanos).sum();
    let attributed: u64 = ops.iter().filter(|(k, _)| is_launch(k)).map(|(_, c)| c.count).sum();

    let mut rows: Vec<_> = by_op.iter().filter(|(_, v)| v.2 == GpuEvent::Launch).collect();
    rows.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then(a.0.cmp(b.0)));
    println!("\nper-op attribution over {steps} steps, per step");
    println!("top {top} kernel ops by launch count:");
    println!("  {:<4} {:<20} {:>10} {:>7} {:>11}", "#", "op", "launches", "%", "ms (sync)");
    let mut top_launches = Vec::new();
    for (i, (name, (c, ns, _))) in rows.iter().take(top).enumerate() {
        let ms = if timed { format!("{:.3}", *ns as f64 / n / 1e6) } else { "-".into() };
        println!("  {:<4} {:<20} {:>10} {:>6.1}% {:>11}", i + 1, name, fmt_count(*c), 100.0 * *c as f64 / attributed.max(1) as f64, ms);
        top_launches.push(format!("{name}:{}", fmt_count(*c)));
    }

    let mut top_ms = Vec::new();
    if timed {
        let mut rows: Vec<_> = by_op.iter().collect();
        rows.sort_by(|a, b| b.1 .1.cmp(&a.1 .1).then(a.0.cmp(b.0)));
        println!("top {top} ops by GPU time (sync around every call; cuBLAS included):");
        println!("  {:<4} {:<20} {:>10} {:>11} {:>7} {:>10}", "#", "op", "calls", "ms", "%", "us/call");
        for (i, (name, (c, ns, _))) in rows.iter().take(top).enumerate() {
            let ms = *ns as f64 / n / 1e6;
            println!(
                "  {:<4} {:<20} {:>10} {:>11.3} {:>6.1}% {:>10.2}",
                i + 1, name, fmt_count(*c), ms, 100.0 * *ns as f64 / total_ns.max(1) as f64,
                *ns as f64 / (*c).max(1) as f64 / 1e3
            );
            top_ms.push(format!("{name}:{ms:.3}"));
        }
    }

    // Launches per phase x layer.
    let mut phases: Vec<&str> = PHASES.to_vec();
    let mut layers: Vec<&str> = LAYERS.to_vec();
    for k in ops.keys() {
        if !phases.contains(&k.phase) { phases.push(k.phase); }
        if !layers.contains(&k.layer) { layers.push(k.layer); }
    }
    let cell = |p: &str, l: &str| -> u64 {
        ops.iter().filter(|(k, _)| is_launch(k) && k.phase == p && k.layer == l).map(|(_, c)| c.count).sum()
    };
    println!("\nkernel launches per step by phase and layer type:");
    print!("  {:<14}", "layer");
    for p in &phases { print!(" {:>10}", or_none(p)); }
    println!(" {:>10}", "total");
    let mut layer_parts = Vec::new();
    for l in &layers {
        let row: Vec<u64> = phases.iter().map(|p| cell(p, l)).collect();
        let t: u64 = row.iter().sum();
        if t == 0 { continue; }
        print!("  {:<14}", or_none(l));
        for c in &row { print!(" {:>10}", fmt_count(*c)); }
        println!(" {:>10}", fmt_count(t));
        layer_parts.push(format!("{}:{}", or_none(l), fmt_count(t)));
    }
    print!("  {:<14}", "total");
    let mut phase_parts = Vec::new();
    for p in &phases {
        let t: u64 = layers.iter().map(|l| cell(p, l)).sum();
        print!(" {:>10}", fmt_count(t));
        if t > 0 { phase_parts.push(format!("{}:{}", or_none(p), fmt_count(t))); }
    }
    println!(" {:>10}", fmt_count(attributed));
    let diff = launches as i64 - attributed as i64;
    println!(
        "  check: groups sum to {} launches/step, launch counter {} launches/step, difference {}",
        fmt_count(attributed), fmt_count(launches), if diff == 0 { "0".to_string() } else { format!("{:.2}", diff as f64 / n) }
    );

    // Every (phase, layer, op).
    println!("\nkernel launches per step by phase, layer and op:");
    println!("  {:<10} {:<14} {:<20} {:>10}", "phase", "layer", "op", "launches");
    for p in &phases {
        for l in &layers {
            let mut r: Vec<_> = ops.iter().filter(|(k, _)| is_launch(k) && k.phase == *p && k.layer == *l).collect();
            r.sort_by(|a, b| b.1.count.cmp(&a.1.count).then(a.0.op.cmp(b.0.op)));
            for (k, c) in r {
                println!("  {:<10} {:<14} {:<20} {:>10}", or_none(p), or_none(l), k.op, fmt_count(c.count));
            }
        }
    }

    format!(
        "PROFILE_OPS steps={steps} launches={} attributed={} top_launches={} top_ms={} phase={} layer={}",
        fmt_count(launches),
        fmt_count(attributed),
        top_launches.join(","),
        if top_ms.is_empty() { "-".to_string() } else { top_ms.join(",") },
        phase_parts.join(","),
        layer_parts.join(","),
    )
}

/// Print the shapes noted by `gpu::note_op_shape` with their memory floor,
/// and return ` shape_<op>=.. floor_ms_<op>=.. ms_<op>=..` for PROFILE_OPS.
fn report_shapes(ops: &BTreeMap<OpKey, OpCount>, steps: usize, peak_gbs: f64, timed: bool) -> String {
    let shapes = gpu::op_shapes();
    if shapes.is_empty() {
        return String::new();
    }
    let n = steps as f64;
    println!("\nop shapes, per step (floor = bytes read + written / {peak_gbs} GB/s):");
    println!(
        "  {:<18} {:>6} {:<58} {:>12} {:>12} {:>9}",
        "op", "calls", "shape dtype dim", "floor ms/call", "ms/call", "x floor"
    );
    let mut out = String::new();
    for ((op, desc), (calls, bytes)) in &shapes {
        let per_call_bytes = *bytes as f64 / *calls as f64;
        let floor_ms = per_call_bytes / (peak_gbs * 1e9) * 1e3;
        let (launch_ns, launches): (u64, u64) = ops
            .iter()
            .filter(|(k, _)| k.event == GpuEvent::Launch && k.op == *op)
            .fold((0, 0), |(t, c), (_, v)| (t + v.nanos, c + v.count));
        let ms_call = if timed && launches > 0 { Some(launch_ns as f64 / launches as f64 / 1e6) } else { None };
        println!(
            "  {:<18} {:>6} {:<58} {:>12.4} {:>12} {:>9}",
            op,
            format!("{:.0}", *calls as f64 / n),
            desc,
            floor_ms,
            ms_call.map_or("-".into(), |m| format!("{m:.4}")),
            ms_call.map_or("-".into(), |m| format!("{:.1}", m / floor_ms)),
        );
        let compact: String = desc.chars().filter(|c| !c.is_whitespace()).collect();
        out += &format!(" shape_{op}={compact} floor_ms_{op}={floor_ms:.4}");
        if let Some(m) = ms_call {
            out += &format!(" ms_{op}={m:.4}");
        }
    }
    out
}
