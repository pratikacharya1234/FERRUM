//! Train the tiny decoder LM (`ferrum_examples::lm`) on a text file with a
//! character tokenizer, on the CPU or (`--device cuda`) on a GPU.
//!
//! ```text
//! cargo run --release -p ferrum-examples --example train_shakespeare -- \
//!     --data /path/to/tinyshakespeare/input.txt --out /path/to/run
//! ```
//!
//! Data: the first 90% of the characters train, the last 10% validate.
//! Output in `--out`:
//! - `metrics.jsonl`: one JSON object per step
//!   `{"step", "loss", "lr", "grad_norm", "tokens_per_sec", "elapsed_s"}`, and
//!   every `--eval-every` steps (and at the end)
//!   `{"step", "val_loss", "train_eval_loss"}` over `--eval-batches` fixed windows;
//! - `checkpoint.ckpt`: written every `--ckpt-every` steps and at the end;
//! - `sample.txt`: `--sample-len` characters sampled at temperature 0.8 after
//!   the prompt "\n" at the end.
//!
//! `--device cpu` (default), `cuda` or `cuda:N` picks where the model trains.
//! The weights are drawn on the host either way, so a CPU and a GPU run with
//! the same flags start from the same weights and see the same batches.
//!
//! The last line on stderr is a summary for scripts:
//! `RESULT device=<d> steps=<n> final_loss=<l> mean_loss_last10=<l> tokens_per_sec=<t>`,
//! with `tokens_per_sec` over the steps after the first 10 of this invocation
//! (the first steps include one-time GPU kernel compilation), counting step
//! time only (forward, backward, clip, update), not evaluation or checkpoints.
//!
//! `--grad-accum N` (default 1) adds the gradients of N batches of `--batch`
//! windows, each loss divided by N, before one clip and update: an effective
//! batch of `N * --batch` in the memory of one `--batch`.
//!
//! When the GPU runs out of memory the run prints the requested, free and total
//! bytes and exits with status 2.
//!
//! `--stop-at N` ends the run after step N (checkpoint written), and
//! `--resume` continues from `checkpoint.ckpt` in `--out`, appending to
//! `metrics.jsonl`. `--steps` is the schedule length and must be the same.
//! The thread count comes from `RAYON_NUM_THREADS`.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use ferrum::core::{Device, FerrumError};
use ferrum::data::text::{split_by_position, CharTokenizer, Tokenizer};
use ferrum_examples::lm::{metrics_eval_line, metrics_step_line, sample, LmConfig, Trainer};

const VAL_SEED: u64 = 1234;
const TRAIN_EVAL_SEED: u64 = 4321;
const SAMPLE_SEED: u64 = 2024;

struct Args {
    data: PathBuf,
    out: PathBuf,
    steps: usize,
    warmup: usize,
    batch: usize,
    grad_accum: usize,
    seq: usize,
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    hidden: usize,
    lr: f64,
    eval_every: usize,
    eval_batches: usize,
    ckpt_every: usize,
    stop_at: Option<usize>,
    resume: bool,
    sample_len: usize,
    seed: u64,
    device: Device,
}

fn parse_device(v: &str) -> Device {
    match v {
        "cpu" => Device::Cpu,
        "cuda" | "gpu" => Device::Cuda(0),
        _ => match v.strip_prefix("cuda:").and_then(|i| i.parse().ok()) {
            Some(i) => Device::Cuda(i),
            None => panic!("--device: expected cpu, cuda or cuda:N, got {v}"),
        },
    }
}

/// On a CUDA device: check it exists and install the GPU backend.
fn init_device(device: Device) {
    if let Device::Cuda(i) = device {
        if let Err(e) = ferrum_cuda::CudaDevice::new(i) {
            panic!("--device cuda:{i}: no usable CUDA device ({e})");
        }
        ferrum_cuda::backend::register_gpu_backend();
    }
}

fn parse_args() -> Args {
    let mut a = Args {
        data: PathBuf::new(),
        out: PathBuf::from("run"),
        steps: 2000,
        warmup: 100,
        batch: 16,
        grad_accum: 1,
        seq: 128,
        d_model: 128,
        n_layers: 5,
        n_heads: 4,
        hidden: 344,
        lr: 3e-3,
        eval_every: 100,
        eval_batches: 20,
        ckpt_every: 500,
        stop_at: None,
        resume: false,
        sample_len: 500,
        seed: 1,
        device: Device::Cpu,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--resume" {
            a.resume = true;
            continue;
        }
        let v = it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        let n = || v.parse::<usize>().unwrap_or_else(|_| panic!("{flag}: not a number: {v}"));
        match flag.as_str() {
            "--data" => a.data = PathBuf::from(&v),
            "--out" => a.out = PathBuf::from(&v),
            "--steps" => a.steps = n(),
            "--warmup" => a.warmup = n(),
            "--batch" => a.batch = n(),
            "--grad-accum" => a.grad_accum = n(),
            "--seq" => a.seq = n(),
            "--d-model" => a.d_model = n(),
            "--layers" => a.n_layers = n(),
            "--heads" => a.n_heads = n(),
            "--hidden" => a.hidden = n(),
            "--lr" => a.lr = v.parse().expect("--lr"),
            "--eval-every" => a.eval_every = n(),
            "--eval-batches" => a.eval_batches = n(),
            "--ckpt-every" => a.ckpt_every = n(),
            "--stop-at" => a.stop_at = Some(n()),
            "--sample-len" => a.sample_len = n(),
            "--seed" => a.seed = n() as u64,
            "--device" => a.device = parse_device(&v),
            other => panic!("unknown flag {other}"),
        }
    }
    assert!(!a.data.as_os_str().is_empty(), "--data is required");
    assert!(a.grad_accum > 0, "--grad-accum must be at least 1");
    a
}

fn main() -> ferrum::core::Result<()> {
    match run() {
        Err(e @ FerrumError::OutOfMemory { .. }) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
        r => r,
    }
}

/// Peak device memory of the whole run, counted by the allocator.
fn print_memory(device: Device) {
    if device.is_cuda() {
        let m = ferrum::core::gpu::memory_stats();
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        eprintln!("MEMORY peak_allocated_mib={:.1} peak_reserved_mib={:.1}", mib(m.peak_allocated), mib(m.peak_reserved));
    }
}

fn run() -> ferrum::core::Result<()> {
    let a = parse_args();
    init_device(a.device);
    let text = std::fs::read_to_string(&a.data).expect("read --data");
    let tok = CharTokenizer::from_text(&text);
    let ids = tok.encode(&text)?;
    assert_eq!(tok.decode(&ids)?, text, "tokenizer round trip");
    let (train, val) = split_by_position(&ids, 0.9);

    let cfg = LmConfig {
        vocab: tok.vocab_size(),
        d_model: a.d_model,
        n_layers: a.n_layers,
        n_heads: a.n_heads,
        hidden: a.hidden,
        seq_len: a.seq,
        batch: a.batch,
        grad_accum: a.grad_accum,
        lr: a.lr,
        min_lr: a.lr / 10.0,
        warmup_steps: a.warmup,
        total_steps: a.steps,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        grad_clip: 1.0,
        init_seed: a.seed,
        data_seed: a.seed + 1,
    };
    std::fs::create_dir_all(&a.out).expect("create --out");
    let ckpt = a.out.join("checkpoint.ckpt");
    let mut trainer = if a.resume {
        Trainer::resume_on(cfg.clone(), train, &tok, &ckpt, a.device)?
    } else {
        Trainer::new_on(cfg.clone(), train, a.device)?
    };
    let mut log = OpenOptions::new()
        .create(true)
        .write(true)
        .append(a.resume)
        .truncate(!a.resume)
        .open(a.out.join("metrics.jsonl"))
        .expect("open metrics.jsonl");

    eprintln!(
        "{} chars, vocab {}, train {} / val {} tokens; {} parameters; device {:?}; {cfg:?}; threads {}; start at step {}",
        text.chars().count(),
        tok.vocab_size(),
        train.len(),
        val.len(),
        trainer.model.num_params(),
        trainer.device()?,
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".into()),
        trainer.step
    );

    let log_eval = |t: &Trainer, log: &mut std::fs::File| -> ferrum::core::Result<f64> {
        let v = t.evaluate(val, a.eval_batches, VAL_SEED)?;
        let tr = t.evaluate(train, a.eval_batches, TRAIN_EVAL_SEED)?;
        writeln!(log, "{}", metrics_eval_line(t.step, v, tr)).unwrap();
        eprintln!("step {:5}  val {v:.4}  train(eval) {tr:.4}", t.step);
        Ok(v)
    };

    if trainer.step == 0 {
        log_eval(&trainer, &mut log)?;
    }
    let start = Instant::now();
    let end = a.stop_at.unwrap_or(a.steps).min(a.steps);
    let first = trainer.step;
    let mut losses = Vec::new();
    // Throughput: step time (forward, backward, clip, update; no eval or
    // checkpoint) summed over the steps after the first 10 of this run.
    let tokens_per_step = (cfg.batch * cfg.grad_accum * cfg.seq_len) as f64;
    let (mut timed_steps, mut timed_secs) = (0usize, 0.0f64);
    let print_step_loss = std::env::var("FERRUM_PRINT_STEP_LOSS").as_deref() == Ok("1");
    while trainer.step < end {
        let s = trainer.train_step()?;
        losses.push(s.loss);
        // Diagnostic: wall clock at the end of every step, to join with
        // nvidia-smi clock samples.
        if std::env::var("FERRUM_STEP_TIME").as_deref() == Ok("1") {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            eprintln!("STEPTIME {} {t:.6}", s.step);
        }
        if s.step > first + 10 {
            timed_steps += 1;
            timed_secs += tokens_per_step / s.tokens_per_sec;
        }
        writeln!(log, "{}", metrics_step_line(&s, start.elapsed().as_secs_f64())).unwrap();
        // Diagnostic (FERRUM_PRINT_STEP_LOSS=1): every step's loss, 9
        // digits and its exact f64 bits, for bitwise run-to-run comparison.
        // The loss is already on the host; nothing else changes.
        if print_step_loss {
            eprintln!("STEPLOSS {} {:.9} {:016x}", s.step, s.loss, s.loss.to_bits());
        }
        if s.step % 10 == 0 {
            eprintln!("step {:5}  loss {:.4}  lr {:.2e}  {:.0} tok/s", s.step, s.loss, s.lr, s.tokens_per_sec);
        }
        if s.step % a.eval_every == 0 || s.step == end {
            log_eval(&trainer, &mut log)?;
        }
        if s.step % a.ckpt_every == 0 || s.step == end {
            trainer.save(&ckpt, &tok)?;
        }
    }
    log.flush().unwrap();

    let tokens_per_sec =
        if timed_steps > 0 { timed_steps as f64 * tokens_per_step / timed_secs } else { f64::NAN };
    let last = &losses[losses.len().saturating_sub(10)..];
    let mean_last = last.iter().sum::<f64>() / last.len().max(1) as f64;

    if trainer.step == a.steps {
        let text = sample(&trainer.model, &tok, cfg.seq_len, "\n", a.sample_len, 0.8, SAMPLE_SEED)?;
        std::fs::write(a.out.join("sample.txt"), &text).expect("write sample.txt");
        eprintln!("--- sample ---\n{text}");
    }
    print_memory(a.device);
    eprintln!(
        "RESULT device={:?} steps={} final_loss={:.4} mean_loss_last10={mean_last:.4} tokens_per_sec={tokens_per_sec:.0}",
        trainer.device()?,
        trainer.step,
        losses.last().copied().unwrap_or(f64::NAN),
    );
    Ok(())
}
