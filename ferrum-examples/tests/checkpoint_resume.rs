//! A run stopped after step 4, saved, and resumed into a freshly built trainer
//! (different init seed in memory, so nothing carries over except the file)
//! gives exactly the same losses and final weights as a run of 8 steps
//! without a stop.

use ferrum::data::text::{split_by_position, CharTokenizer, Tokenizer};
use ferrum_examples::lm::{LmConfig, Trainer};

const TEXT: &str = "It was the best of times, it was the worst of times, it was the age of wisdom, \
it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity.\n";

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

fn weights(t: &Trainer) -> Vec<u32> {
    t.model.parameters().iter().flat_map(|p| p.to_vec::<f32>().unwrap()).map(f32::to_bits).collect()
}

#[test]
fn stopped_and_resumed_run_matches_uninterrupted_run() {
    let text = TEXT.repeat(4);
    let tok = CharTokenizer::from_text(&text);
    let ids = tok.encode(&text).unwrap();
    let (train, val) = split_by_position(&ids, 0.9);
    let cfg = config(tok.vocab_size());

    let mut straight = Trainer::new(cfg.clone(), train).unwrap();
    let full: Vec<f64> = (0..8).map(|_| straight.train_step().unwrap().loss).collect();

    let dir = std::env::temp_dir().join(format!("ferrum-resume-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("step4.ckpt");
    let mut first = Trainer::new(cfg.clone(), train).unwrap();
    let mut resumed_losses: Vec<f64> = (0..4).map(|_| first.train_step().unwrap().loss).collect();
    first.save(&path, &tok).unwrap();
    drop(first);

    let mut second = Trainer::resume(cfg.clone(), train, &tok, &path).unwrap();
    assert_eq!(second.step, 4);
    resumed_losses.extend((0..4).map(|_| second.train_step().unwrap().loss));

    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&resumed_losses), bits(&full), "losses\nresumed {resumed_losses:?}\nstraight {full:?}");
    assert_eq!(weights(&second), weights(&straight), "final weights differ");
    assert_eq!(
        second.evaluate(val, 2, 99).unwrap().to_bits(),
        straight.evaluate(val, 2, 99).unwrap().to_bits()
    );
    assert!(full[7] < full[0], "loss should fall over 8 steps: {full:?}");

    // A checkpoint is refused by a run whose config differs.
    let mut other = cfg.clone();
    other.data_seed += 1;
    assert!(Trainer::resume(other, train, &tok, &path).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
