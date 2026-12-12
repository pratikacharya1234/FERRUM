//! Gradient accumulation: N micro-batches per step give the step of one batch
//! N times as large.

use ferrum::data::text::{CharTokenizer, Tokenizer};
use ferrum::serialize::{load_checkpoint, save_checkpoint};
use ferrum_examples::lm::{LmConfig, Trainer};

const TEXT: &str = "It was the best of times, it was the worst of times, it was the age of wisdom, \
it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity.\n";

fn config(vocab: usize, batch: usize, grad_accum: usize) -> LmConfig {
    LmConfig {
        vocab,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        hidden: 24,
        seq_len: 12,
        batch,
        grad_accum,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 2,
        total_steps: 8,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        grad_clip: 1.0,
        init_seed: 11,
        data_seed: 5,
    }
}

fn setup() -> (CharTokenizer, Vec<u32>) {
    let text = TEXT.repeat(4);
    let tok = CharTokenizer::from_text(&text);
    let ids = tok.encode(&text).unwrap();
    (tok, ids)
}

/// The sampler draws the same windows either way, so loss and gradient norm
/// agree to f32 rounding. (Not bit for bit: the sums run in another order.)
#[test]
fn accumulated_micro_batches_match_one_large_batch() {
    let (tok, ids) = setup();
    let mut large = Trainer::new(config(tok.vocab_size(), 8, 1), &ids).unwrap();
    let mut small = Trainer::new(config(tok.vocab_size(), 2, 4), &ids).unwrap();
    for _ in 0..4 {
        let (a, b) = (large.train_step().unwrap(), small.train_step().unwrap());
        assert!((a.loss - b.loss).abs() < 1e-4, "step {}: loss {} vs {}", a.step, a.loss, b.loss);
        assert!((a.grad_norm - b.grad_norm).abs() < 1e-3 * a.grad_norm, "norm {} vs {}", a.grad_norm, b.grad_norm);
    }
}

/// Resuming needs the same `grad_accum`, and a checkpoint from before the
/// setting existed counts as 1.
#[test]
fn checkpoint_records_grad_accum() {
    let (tok, ids) = setup();
    let dir = std::env::temp_dir().join(format!("ferrum-accum-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.ckpt");
    let with = |n| config(tok.vocab_size(), 2, n);

    let mut t = Trainer::new(with(2), &ids).unwrap();
    t.train_step().unwrap();
    t.save(&path, &tok).unwrap();
    assert!(Trainer::resume(with(1), &ids, &tok, &path).is_err());
    let mut resumed = Trainer::resume(with(2), &ids, &tok, &path).unwrap();
    assert_eq!(resumed.train_step().unwrap().loss.to_bits(), t.train_step().unwrap().loss.to_bits());

    Trainer::new(with(1), &ids).unwrap().save(&path, &tok).unwrap();
    let mut old = load_checkpoint(&path).unwrap();
    assert_eq!(old.scalars.remove("cfg.grad_accum"), Some(1));
    save_checkpoint(&old, &path).unwrap();
    assert!(Trainer::resume(with(1), &ids, &tok, &path).is_ok());
    assert!(Trainer::resume(with(2), &ids, &tok, &path).is_err());
    assert!(Trainer::new(with(0), &ids).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
