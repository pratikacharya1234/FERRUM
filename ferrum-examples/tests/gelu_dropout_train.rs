//! A small MLP with GELU and dropout trains end to end with autograd:
//! 4 -> 16 (GELU) -> Dropout(0.2) -> 1, MSE loss, SGD, on a fixed regression
//! target. Fails unless the loss falls, both the noisy training loss (dropout
//! on) and the eval loss (dropout off), and unless the first layer, which is
//! only reachable through GELU and dropout, actually moves.
//!
//! Weights and data come from a fixed-seed generator; dropout masks are random,
//! so the thresholds leave a wide margin.

use ferrum::prelude::*;
use ferrum_autograd::tape::GradientTape;
use ferrum_nn::{gelu, Dropout, Module};
use ferrum_optim::{Optimizer, SGDConfig, SGD};

/// Fixed-seed uniform values in [-scale, scale).
fn uniform(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (*seed >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn forward(x: &Tensor, p: &[Tensor], drop: &Dropout) -> Result<Tensor> {
    let h = gelu(&x.matmul(&p[0])?.add(&p[1])?)?;
    drop.forward(&h)?.matmul(&p[2])?.add(&p[3])
}

#[test]
fn mlp_with_gelu_and_dropout_loss_falls() -> Result<()> {
    const N: usize = 32;
    let mut seed = 7u64;
    let x_data = uniform(N * 4, &mut seed, 1.0);
    // Target: a smooth nonlinear function of the inputs.
    let y_data: Vec<f32> = x_data
        .chunks(4)
        .map(|r| (r[0] * 1.5 - r[1]).sin() + 0.5 * r[2] * r[3])
        .collect();
    let x = Tensor::from_slice(&x_data, [N, 4], Device::Cpu)?;
    let y = Tensor::from_slice(&y_data, [N, 1], Device::Cpu)?;

    let w1_init = uniform(4 * 16, &mut seed, 0.5);
    let mut params = vec![
        Tensor::from_slice(&w1_init, [4, 16], Device::Cpu)?.with_requires_grad(true),
        Tensor::zeros([16], DType::F32, Device::Cpu).with_requires_grad(true),
        Tensor::from_slice(&uniform(16, &mut seed, 0.5), [16, 1], Device::Cpu)?
            .with_requires_grad(true),
        Tensor::zeros([1], DType::F32, Device::Cpu).with_requires_grad(true),
    ];
    let mut optimizer = SGD::new(params.clone(), SGDConfig::new(0.1));
    let mut drop = Dropout::new(0.2);

    drop.eval();
    let eval_before = forward(&x, &params, &drop)?.sub(&y)?.pow(2.0)?.mean()?.item()?;
    drop.train();

    let mut losses = Vec::new();
    for _ in 0..400 {
        let mut loss_val = 0.0;
        GradientTape::with_tape(|_| -> Result<()> {
            optimizer.zero_grad();
            let loss = forward(&x, &params, &drop)?.sub(&y)?.pow(2.0)?.mean()?;
            loss_val = loss.item()?;
            loss.backward()
        })?;
        losses.push(loss_val);
        optimizer.step()?;
        params = optimizer.param_groups()[0].clone();
    }

    let avg = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    let first = avg(&losses[..20]);
    let last = avg(&losses[losses.len() - 20..]);
    drop.eval();
    let eval_after = forward(&x, &params, &drop)?.sub(&y)?.pow(2.0)?.mean()?.item()?;

    eprintln!("train loss {first:.4} -> {last:.4}, eval loss {eval_before:.4} -> {eval_after:.4}");
    assert!(last < first * 0.5, "training loss did not fall: {first:.4} -> {last:.4}");
    assert!(
        eval_after < eval_before * 0.5,
        "eval loss did not fall: {eval_before:.4} -> {eval_after:.4}"
    );
    let w1 = params[0].to_vec::<f32>()?;
    let moved = w1.iter().zip(&w1_init).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(moved > 1e-2, "first layer did not train (max change {moved})");
    Ok(())
}
