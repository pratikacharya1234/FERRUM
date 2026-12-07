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

use std::path::PathBuf;
use std::time::Instant;

use ferrum::core::gpu::{self, GpuEvent, EVENT_NAMES, N_EVENTS};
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

    // Untimed by the profiler: the speed of a normal step.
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

    if a.profile {
        // Same number of steps again, now with a sync around every call.
        gpu::set_profiling(true);
        let before = gpu::stats();
        let start = Instant::now();
        for _ in 0..a.steps {
            trainer.train_step()?;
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
    }
    println!("\n{line}");
    Ok(())
}
