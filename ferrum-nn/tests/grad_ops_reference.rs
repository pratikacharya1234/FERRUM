//! Backward of batched / broadcast `matmul` (including 1-D operands) and of
//! `Embedding` (repeated indices, with and without `padding_idx`), against
//! PyTorch float32 (`tests/fixtures/gen_grad_ops_reference.py`). Each case
//! compares the output and the gradient of `sum(y * w)` w.r.t. every float input.

use std::collections::BTreeMap;

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};
use ferrum_nn::embedding::Embedding;
use ferrum_nn::Module;

const REFERENCE: &str = include_str!("fixtures/grad_ops_reference.txt");

const MATMUL: [&str; 6] = ["mm_3d_2d", "mm_bcast", "mm_batched", "mm_vec_batched", "mm_batched_vec", "mm_vec_vec"];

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

fn shape(fx: &BTreeMap<String, Vec<f64>>, key: &str) -> Vec<usize> {
    fx[key].iter().map(|&v| v as usize).collect()
}

fn input(fx: &BTreeMap<String, Vec<f64>>, name: &str, i: usize) -> Tensor {
    let values: Vec<f32> = fx[&format!("in_{name}_{i}")].iter().map(|&v| v as f32).collect();
    Tensor::from_slice(&values, shape(fx, &format!("shape_{name}_{i}")), Device::Cpu).unwrap()
}

fn close_all(got: &[f32], want: &[f64], what: &str) -> std::result::Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: length {} want {}", got.len(), want.len()));
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let g = *g as f64;
        if !g.is_finite() || (g - w).abs() > 1e-5 * w.abs().max(1.0) {
            return Err(format!("{what}[{i}]: got {g}, want {w}"));
        }
    }
    Ok(())
}

/// Runs `f` on the case's inputs (leaves where `grads[i]`), backprops
/// `sum(y * w)` and compares output shape, values and gradients.
fn check(
    fx: &BTreeMap<String, Vec<f64>>,
    name: &str,
    grads: &[bool],
    f: impl Fn(&[Tensor]) -> Result<Tensor>,
) -> std::result::Result<(), String> {
    let out_shape = shape(fx, &format!("shape_{name}_out"));
    let (y_shape, y, dx) = GradientTape::with_tape(|_| -> Result<_> {
        let inputs: Vec<Tensor> = grads
            .iter()
            .enumerate()
            .map(|(i, &g)| input(fx, name, i).with_requires_grad(g))
            .collect();
        let y = f(&inputs)?;
        let w: Vec<f32> = fx[&format!("w_{name}")].iter().map(|&v| v as f32).collect();
        let w = Tensor::from_slice(&w, y.shape().to_vec(), Device::Cpu)?;
        y.mul(&w)?.sum()?.backward()?;
        let dx: Vec<Option<Vec<f32>>> = inputs
            .iter()
            .zip(grads)
            .map(|(x, &g)| if g { x.grad().map(|g| g.to_vec::<f32>().unwrap()) } else { None })
            .collect();
        Ok((y.shape().to_vec(), y.to_vec::<f32>()?, dx))
    })
    .map_err(|e| format!("{name}: {e}"))?;
    if y_shape != out_shape {
        return Err(format!("{name}: output shape {y_shape:?}, want {out_shape:?}"));
    }
    close_all(&y, &fx[&format!("out_{name}")], &format!("{name} out"))?;
    for (i, (d, &g)) in dx.iter().zip(grads).enumerate() {
        if !g {
            continue;
        }
        let d = d.as_ref().ok_or_else(|| format!("{name}: input {i} got no gradient"))?;
        close_all(d, &fx[&format!("d_{name}_{i}")], &format!("{name} d{i}"))?;
    }
    Ok(())
}

#[test]
fn matmul_backward_matches_pytorch() {
    let fx = parse();
    let failures: Vec<String> = MATMUL
        .iter()
        .filter_map(|name| check(&fx, name, &[true, true], |x| x[0].matmul(&x[1])).err())
        .collect();
    assert!(failures.is_empty(), "{} failing cases:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn embedding_backward_matches_pytorch() {
    let fx = parse();
    for (name, padding) in [("embedding", None), ("embedding_pad", Some(1))] {
        check(&fx, name, &[true, false], |x| {
            let indices: Vec<i64> = x[1].to_vec::<f32>()?.iter().map(|&v| v as i64).collect();
            let indices = Tensor::from_slice(&indices, x[1].shape().to_vec(), Device::Cpu)?;
            // Build the layer around the leaf itself so its gradient lands on `x[0]`.
            let mut emb = Embedding::from_pretrained(x[0].clone(), false)?;
            emb.padding_idx = padding;
            emb.forward(&indices)
        })
        .unwrap();
    }
}

/// Batch dimensions that do not broadcast are an error, not a wrong answer.
#[test]
fn matmul_rejects_incompatible_batches() {
    let a = Tensor::zeros([2, 3, 4], ferrum_core::DType::F32, Device::Cpu);
    let b = Tensor::zeros([3, 4, 5], ferrum_core::DType::F32, Device::Cpu);
    assert!(a.matmul(&b).is_err());
    let c = Tensor::zeros([2, 5, 6], ferrum_core::DType::F32, Device::Cpu);
    assert!(a.matmul(&c).is_err(), "inner dimensions 4 and 5 differ");
}
