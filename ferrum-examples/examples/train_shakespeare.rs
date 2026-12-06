//! Train the tiny decoder LM (`ferrum_examples::lm`) on a text file with a
//! character tokenizer, on the CPU.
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
//! `--stop-at N` ends the run after step N (checkpoint written), and
//! `--resume` continues from `checkpoint.ckpt` in `--out`, appending to
//! `metrics.jsonl`. `--steps` is the schedule length and must be the same.
//! The thread count comes from `RAYON_NUM_THREADS`.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use ferrum::data::text::{split_by_position, CharTokenizer, Tokenizer};
use ferrum_examples::lm::{sample, LmConfig, Trainer};

const VAL_SEED: u64 = 1234;
const TRAIN_EVAL_SEED: u64 = 4321;
const SAMPLE_SEED: u64 = 2024;

struct Args {
    data: PathBuf,
    out: PathBuf,
    steps: usize,
    warmup: usize,
    batch: usize,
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
}

fn parse_args() -> Args {
    let mut a = Args {
        data: PathBuf::new(),
        out: PathBuf::from("run"),
        steps: 2000,
        warmup: 100,
        batch: 16,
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
            other => panic!("unknown flag {other}"),
        }
    }
    assert!(!a.data.as_os_str().is_empty(), "--data is required");
    a
}

fn main() -> ferrum::core::Result<()> {
    let a = parse_args();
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
    let mut trainer = if a.resume { Trainer::resume(cfg.clone(), train, &tok, &ckpt)? } else { Trainer::new(cfg.clone(), train)? };
    let mut log = OpenOptions::new()
        .create(true)
        .write(true)
        .append(a.resume)
        .truncate(!a.resume)
        .open(a.out.join("metrics.jsonl"))
        .expect("open metrics.jsonl");

    eprintln!(
        "{} chars, vocab {}, train {} / val {} tokens; {} parameters; {cfg:?}; threads {}; start at step {}",
        text.chars().count(),
        tok.vocab_size(),
        train.len(),
        val.len(),
        trainer.model.num_params(),
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".into()),
        trainer.step
    );

    let log_eval = |t: &Trainer, log: &mut std::fs::File| -> ferrum::core::Result<f64> {
        let v = t.evaluate(val, a.eval_batches, VAL_SEED)?;
        let tr = t.evaluate(train, a.eval_batches, TRAIN_EVAL_SEED)?;
        writeln!(log, r#"{{"step":{},"val_loss":{v:.6},"train_eval_loss":{tr:.6}}}"#, t.step).unwrap();
        eprintln!("step {:5}  val {v:.4}  train(eval) {tr:.4}", t.step);
        Ok(v)
    };

    if trainer.step == 0 {
        log_eval(&trainer, &mut log)?;
    }
    let start = Instant::now();
    let end = a.stop_at.unwrap_or(a.steps).min(a.steps);
    while trainer.step < end {
        let s = trainer.train_step()?;
        writeln!(
            log,
            r#"{{"step":{},"loss":{:.6},"lr":{:.6e},"grad_norm":{:.4},"tokens_per_sec":{:.1},"elapsed_s":{:.2}}}"#,
            s.step,
            s.loss,
            s.lr,
            s.grad_norm,
            s.tokens_per_sec,
            start.elapsed().as_secs_f64()
        )
        .unwrap();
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

    if trainer.step == a.steps {
        let text = sample(&trainer.model, &tok, cfg.seq_len, "\n", a.sample_len, 0.8, SAMPLE_SEED)?;
        std::fs::write(a.out.join("sample.txt"), &text).expect("write sample.txt");
        eprintln!("--- sample ---\n{text}");
    }
    Ok(())
}
