//! XOR trained end to end with autograd (same model as the `train_xor_autograd`
//! example: 2 -> 4 (tanh) -> 1 (sigmoid), MSE loss, SGD). Fails if training does
//! not converge or any of the four inputs is misclassified.
//!
//! Weights come from a fixed-seed generator, not `Tensor::randn`, so the run is
//! deterministic in CI.

use ferrum::prelude::*;
use ferrum_autograd::tape::GradientTape;
use ferrum_optim::{Optimizer, SGDConfig, SGD};

/// Fixed-seed uniform init in [-scale, scale).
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

#[test]
fn xor_converges_with_autograd() -> Result<()> {
    let x_data = [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let y_data = [0.0f32, 1.0, 1.0, 0.0];
    let x = Tensor::from_slice(&x_data, [4, 2], Device::Cpu)?;
    let y = Tensor::from_slice(&y_data, [4, 1], Device::Cpu)?;

    let mut seed = 42u64;
    let mut w1 = Tensor::from_slice(&uniform(8, &mut seed, 1.0), [2, 4], Device::Cpu)?
        .with_requires_grad(true);
    let mut b1 = Tensor::zeros([4], DType::F32, Device::Cpu).with_requires_grad(true);
    let mut w2 = Tensor::from_slice(&uniform(4, &mut seed, 1.0), [4, 1], Device::Cpu)?
        .with_requires_grad(true);
    let mut b2 = Tensor::zeros([1], DType::F32, Device::Cpu).with_requires_grad(true);

    let mut optimizer = SGD::new(
        vec![w1.clone(), b1.clone(), w2.clone(), b2.clone()],
        SGDConfig::new(0.5),
    );

    let mut first_loss = None;
    let mut last_loss = f64::INFINITY;
    for _ in 0..1000 {
        let mut loss_val = 0.0f64;
        GradientTape::with_tape(|_| -> Result<()> {
            optimizer.zero_grad();
            let z1 = x.matmul(&w1)?.add(&b1)?;
            let a1 = z1.tanh()?;
            let z2 = a1.matmul(&w2)?.add(&b2)?;
            let a2 = z2.sigmoid()?;
            let loss = a2.sub(&y)?.pow(2.0)?.mean()?;
            loss_val = loss.item()?;
            loss.backward()
        })?;
        first_loss.get_or_insert(loss_val);
        last_loss = loss_val;

        optimizer.step()?;
        let params = optimizer.param_groups()[0].clone();
        w1 = params[0].clone();
        b1 = params[1].clone();
        w2 = params[2].clone();
        b2 = params[3].clone();
    }

    let z1 = x.matmul(&w1)?.add(&b1)?;
    let a2 = z1.tanh()?.matmul(&w2)?.add(&b2)?.sigmoid()?;
    let preds = a2.to_vec::<f32>()?;
    let first = first_loss.expect("trained at least one epoch");

    assert!(
        last_loss < 0.01 && last_loss < first / 10.0,
        "XOR did not converge: loss {first} -> {last_loss}"
    );
    for (i, &target) in y_data.iter().enumerate() {
        let predicted_class = if preds[i] > 0.5 { 1.0 } else { 0.0 };
        assert_eq!(
            predicted_class, target,
            "XOR input {i}: prediction {:.4}, target {target}",
            preds[i]
        );
    }
    Ok(())
}
