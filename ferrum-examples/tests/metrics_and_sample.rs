//! The `metrics.jsonl` lines `train_shakespeare` writes are single-line JSON
//! objects with exactly the documented fields, and `sample` gives the same
//! text for the same model and seed.

use std::collections::BTreeSet;

use ferrum::data::text::{CharTokenizer, Tokenizer};
use ferrum_examples::lm::{metrics_eval_line, metrics_step_line, sample, LmConfig, StepStats, Trainer};
use serde_json::{Map, Value};

const TEXT: &str = "To be, or not to be, that is the question:\n\
Whether 'tis nobler in the mind to suffer\n\
The slings and arrows of outrageous fortune,\n";

fn config(vocab: usize) -> LmConfig {
    LmConfig {
        vocab,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        hidden: 24,
        seq_len: 12,
        batch: 4,
        grad_accum: 1,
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

/// Parse `line` as one JSON object and check its keys are exactly `keys`.
fn object(line: &str, keys: &[&str]) -> Map<String, Value> {
    assert!(!line.contains('\n'), "metrics line spans lines: {line:?}");
    let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("not JSON ({e}): {line}"));
    let obj = v.as_object().unwrap_or_else(|| panic!("not a JSON object: {line}")).clone();
    let got: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    assert_eq!(got, keys.iter().copied().collect::<BTreeSet<_>>(), "fields of {line}");
    obj
}

fn num(obj: &Map<String, Value>, key: &str) -> f64 {
    obj[key].as_f64().unwrap_or_else(|| panic!("{key} is not a number: {}", obj[key]))
}

#[test]
fn step_lines_from_real_training_are_json_with_the_documented_fields() {
    let (tok, ids) = setup();
    let mut t = Trainer::new(config(tok.vocab_size()), &ids).unwrap();
    for elapsed in [0.25, 1.5, 2.75] {
        let s = t.train_step().unwrap();
        let line = metrics_step_line(&s, elapsed);
        let o = object(&line, &["step", "loss", "lr", "grad_norm", "tokens_per_sec", "elapsed_s"]);
        assert_eq!(o["step"].as_u64(), Some(s.step as u64), "{line}");
        // Each value is the stats value at the printed precision.
        assert!((num(&o, "loss") - s.loss).abs() <= 5e-7, "{line}");
        assert!((num(&o, "lr") - s.lr).abs() <= 5e-7 * s.lr, "{line}");
        assert!((num(&o, "grad_norm") - s.grad_norm).abs() <= 5e-5, "{line}");
        assert!((num(&o, "tokens_per_sec") - s.tokens_per_sec).abs() <= 0.05, "{line}");
        assert!((num(&o, "elapsed_s") - elapsed).abs() <= 5e-3, "{line}");
        assert!(num(&o, "loss") > 0.0 && num(&o, "tokens_per_sec") > 0.0, "{line}");
    }
}

#[test]
fn eval_lines_are_json_with_the_documented_fields() {
    let (tok, ids) = setup();
    let t = Trainer::new(config(tok.vocab_size()), &ids).unwrap();
    let (v, tr) = (t.evaluate(&ids, 2, 1234).unwrap(), t.evaluate(&ids, 2, 4321).unwrap());
    let line = metrics_eval_line(t.step, v, tr);
    let o = object(&line, &["step", "val_loss", "train_eval_loss"]);
    assert_eq!(o["step"].as_u64(), Some(0));
    assert!((num(&o, "val_loss") - v).abs() <= 5e-7, "{line}");
    assert!((num(&o, "train_eval_loss") - tr).abs() <= 5e-7, "{line}");
}

/// A diverged run still writes valid JSON: non-finite values become `null`.
#[test]
fn non_finite_values_are_written_as_null() {
    let s = StepStats { step: 7, loss: f64::NAN, lr: 1e-3, grad_norm: f64::INFINITY, tokens_per_sec: 10.0 };
    let o = object(
        &metrics_step_line(&s, f64::NEG_INFINITY),
        &["step", "loss", "lr", "grad_norm", "tokens_per_sec", "elapsed_s"],
    );
    assert!(o["loss"].is_null() && o["grad_norm"].is_null() && o["elapsed_s"].is_null());
    assert_eq!(num(&o, "lr"), 1e-3);
    let o = object(&metrics_eval_line(3, f64::NAN, 2.5), &["step", "val_loss", "train_eval_loss"]);
    assert!(o["val_loss"].is_null());
    assert_eq!(num(&o, "train_eval_loss"), 2.5);
}

#[test]
fn sample_is_deterministic_for_a_fixed_seed() {
    let (tok, ids) = setup();
    let cfg = config(tok.vocab_size());
    let mut t = Trainer::new(cfg.clone(), &ids).unwrap();
    for _ in 0..3 {
        t.train_step().unwrap();
    }
    let a = sample(&t.model, &tok, cfg.seq_len, "\n", 64, 0.8, 2024).unwrap();
    let b = sample(&t.model, &tok, cfg.seq_len, "\n", 64, 0.8, 2024).unwrap();
    assert_eq!(a, b, "same model and seed");
    assert_eq!(a.chars().count(), 64);
    assert!(a.chars().all(|c| TEXT.contains(c)), "sampled a character outside the vocabulary: {a:?}");

    // A second trainer built and trained the same way gives the same text.
    let mut u = Trainer::new(cfg.clone(), &ids).unwrap();
    for _ in 0..3 {
        u.train_step().unwrap();
    }
    assert_eq!(sample(&u.model, &tok, cfg.seq_len, "\n", 64, 0.8, 2024).unwrap(), a, "rebuilt model");

    // The seed matters.
    let c = sample(&t.model, &tok, cfg.seq_len, "\n", 64, 0.8, 2025).unwrap();
    assert_ne!(a, c, "different seeds gave the same 64 characters");
}
