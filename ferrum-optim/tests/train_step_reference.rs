//! AdamW (decoupled weight decay), `clip_grad_norm_` and `WarmupCosineLR`
//! against PyTorch float32 over several steps
//! (`tests/fixtures/gen_train_step_reference.py`).
//!
//! Model: `loss = mean((X @ W + b - Y)^2)` with fixed X, Y and initial W, b.
//! Every value is compared with tolerance `TOL * max(1, |want|)`.

use std::collections::BTreeMap;

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};
use ferrum_optim::{clip_grad_norm_, AdamConfig, AdamW, LRScheduler, Optimizer, WarmupCosineLR};

const REFERENCE: &str = include_str!("fixtures/train_step_reference.txt");

// Must match the generator.
const LR: f64 = 0.05;
const BETAS: (f64, f64) = (0.9, 0.95);
const EPS: f64 = 1e-8;
const WD: f64 = 0.1;
const WARMUP: usize = 4;
const TOTAL: usize = 12;
const MIN_LR: f64 = 1e-3;
const TOL: f64 = 1e-5;

fn parse() -> BTreeMap<String, Vec<f64>> {
    REFERENCE
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut parts = l.split_whitespace();
            let key = parts.next().unwrap().to_string();
            (key, parts.map(|v| v.parse().unwrap()).collect())
        })
        .collect()
}

fn t(v: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_slice(&v, shape.to_vec(), Device::Cpu).unwrap()
}

/// (X, Y, W, b), W and b trainable leaves.
fn data() -> (Tensor, Tensor, Tensor, Tensor) {
    let x = (0..6).flat_map(|i| (0..5).map(move |j| ((0.37 * i as f64 + 0.91 * j as f64).sin() * 2.0) as f32)).collect();
    let y = (0..6).flat_map(|i| (0..3).map(move |j| (0.53 * i as f64 - 0.29 * j as f64).cos() as f32)).collect();
    let w = (0..5).flat_map(|i| (0..3).map(move |j| ((1.3 * i as f64 + 0.7 * j as f64 + 0.2).sin() * 0.5) as f32)).collect();
    (
        t(x, &[6, 5]),
        t(y, &[6, 3]),
        t(w, &[5, 3]).with_requires_grad(true),
        t(vec![0.1, -0.2, 0.05], &[3]).with_requires_grad(true),
    )
}

/// Forward + backward; returns the loss.
fn loss_and_grad(x: &Tensor, y: &Tensor, w: &Tensor, b: &Tensor) -> f64 {
    GradientTape::with_tape(|_| -> Result<f64> {
        let d = x.matmul(w)?.add(b)?.sub(y)?;
        let l = d.mul(&d)?.mean()?;
        l.backward()?;
        l.item()
    })
    .unwrap()
}

fn check(got: &[f64], want: &[f64], what: &str, failures: &mut Vec<String>) {
    if got.len() != want.len() {
        failures.push(format!("{what}: {} values, want {}", got.len(), want.len()));
        return;
    }
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| if g.is_finite() { (g - w).abs() / w.abs().max(1.0) } else { f64::INFINITY })
        .fold(0.0, f64::max);
    println!("{what:<14} max rel err {worst:.2e}");
    if !(worst <= TOL) {
        failures.push(format!("{what}: max rel err {worst:.3e} > {TOL:e}"));
    }
}

fn values(t: &Tensor) -> Vec<f64> {
    t.to_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn adamw(w: &Tensor, b: &Tensor) -> AdamW {
    AdamW::new(vec![w.clone(), b.clone()], AdamConfig::new(LR).with_betas(BETAS.0, BETAS.1).with_eps(EPS).with_weight_decay(WD))
}

#[test]
fn adamw_matches_pytorch_over_8_steps() {
    let fx = parse();
    let (x, y, w, b) = data();
    let mut opt = adamw(&w, &b);
    let (mut losses, mut ws, mut bs) = (vec![], vec![], vec![]);
    for _ in 0..8 {
        opt.zero_grad();
        losses.push(loss_and_grad(&x, &y, &w, &b));
        opt.step().unwrap();
        ws.extend(values(&w));
        bs.extend(values(&b));
    }
    let mut failures = vec![];
    check(&losses, &fx["adamw_loss"], "adamw loss", &mut failures);
    check(&ws, &fx["adamw_w"], "adamw W", &mut failures);
    check(&bs, &fx["adamw_b"], "adamw b", &mut failures);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn clip_grad_norm_matches_pytorch() {
    let fx = parse();
    let mut failures = vec![];
    for (name, max_norm) in [("clip_small", 0.5), ("clip_large", 100.0)] {
        let (x, y, w, b) = data();
        loss_and_grad(&x, &y, &w, &b);
        let norm = clip_grad_norm_(&[w.clone(), b.clone()], max_norm).unwrap();
        check(&[norm], &fx[&format!("{name}_norm")], &format!("{name} norm"), &mut failures);
        check(&values(&w.grad().unwrap()), &fx[&format!("{name}_gw")], &format!("{name} dW"), &mut failures);
        check(&values(&b.grad().unwrap()), &fx[&format!("{name}_gb")], &format!("{name} db"), &mut failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn warmup_cosine_matches_pytorch_sequential_lr() {
    let fx = parse();
    let mut sched = WarmupCosineLR::new(LR, WARMUP, TOTAL, MIN_LR);
    let lrs: Vec<f64> = (0..TOTAL)
        .map(|_| {
            let lr = sched.get_lr();
            sched.step();
            lr
        })
        .collect();
    let mut failures = vec![];
    check(&lrs, &fx["sched_lr"], "schedule lr", &mut failures);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // Past the end it stays at the minimum.
    assert_eq!(sched.get_lr(), MIN_LR);
    assert_eq!(sched.lr_at(10 * TOTAL), MIN_LR);
}

#[test]
fn adamw_clip_and_schedule_together_match_pytorch_over_12_steps() {
    let fx = parse();
    let (x, y, w, b) = data();
    let mut opt = adamw(&w, &b);
    let mut sched = WarmupCosineLR::new(LR, WARMUP, TOTAL, MIN_LR);
    let (mut losses, mut norms, mut lrs, mut ws, mut bs) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..TOTAL {
        opt.zero_grad();
        losses.push(loss_and_grad(&x, &y, &w, &b));
        norms.push(clip_grad_norm_(opt.params(), 0.5).unwrap());
        let lr = sched.get_lr();
        opt.set_learning_rate(lr);
        lrs.push(lr);
        opt.step().unwrap();
        sched.step();
        ws.extend(values(&w));
        bs.extend(values(&b));
    }
    let mut failures = vec![];
    check(&losses, &fx["all_loss"], "all loss", &mut failures);
    check(&norms, &fx["all_norm"], "all norm", &mut failures);
    check(&lrs, &fx["all_lr"], "all lr", &mut failures);
    check(&ws, &fx["all_w"], "all W", &mut failures);
    check(&bs, &fx["all_b"], "all b", &mut failures);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Saving the state and loading it into a fresh optimizer continues the run
/// exactly (bit for bit) as if it had not been interrupted.
#[test]
fn adam_state_round_trip_continues_identically() {
    let run = |split: Option<usize>| -> Vec<f32> {
        let (x, y, w, b) = data();
        let mut opt = adamw(&w, &b);
        for s in 0..6 {
            if Some(s) == split {
                let state = opt.state();
                opt = adamw(&w, &b);
                opt.load_state(state).unwrap();
            }
            opt.zero_grad();
            loss_and_grad(&x, &y, &w, &b);
            opt.step().unwrap();
        }
        let mut v = w.to_vec::<f32>().unwrap();
        v.extend(b.to_vec::<f32>().unwrap());
        v
    };
    let straight = run(None);
    assert_eq!(run(Some(3)), straight);
    // A fresh optimizer without the state does not.
    let (x, y, w, b) = data();
    let mut opt = adamw(&w, &b);
    for s in 0..6 {
        if s == 3 {
            opt = adamw(&w, &b);
        }
        opt.zero_grad();
        loss_and_grad(&x, &y, &w, &b);
        opt.step().unwrap();
    }
    let mut v = w.to_vec::<f32>().unwrap();
    v.extend(b.to_vec::<f32>().unwrap());
    assert_ne!(v, straight);
    // Mismatched state is rejected.
    let mut bad = opt.state();
    bad.m.pop();
    assert!(adamw(&w, &b).load_state(bad).is_err());
}
