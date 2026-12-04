//! Backward of GELU (exact erf), softmax (last dim and dim 0), log_softmax,
//! dropout and the L1 losses, against PyTorch float32
//! (`tests/fixtures/gen_backward_reference.py`). Each op's forward output is
//! compared element by element, then the gradient of a scalar loss w.r.t. the
//! leaf, with the op's input as a leaf, an intermediate, and reused.

use std::collections::BTreeMap;

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};
use ferrum_nn::norm::{dropout_with_mask, Dropout};
use ferrum_nn::{activation, loss, Module};

const REFERENCE: &str = include_str!("fixtures/backward_reference.txt");

// Constants: must match the Python generator exactly.
const W23: [f32; 6] = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5];
const T23: [f32; 6] = [0.5, 1.1, -0.5, 0.5, 0.4, -1.3];
const M23: [bool; 6] = [true, false, true, true, false, true];
const P_DROP: f64 = 0.4;

const OPS: [&str; 7] =
    ["gelu", "softmax_last", "softmax_dim0", "log_softmax", "dropout", "l1", "smooth_l1"];
const VARIANTS: [&str; 3] = ["leaf", "intermediate", "reused"];

fn cpu(v: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(v, shape.to_vec(), Device::Cpu).unwrap()
}

fn op(name: &str, x: &Tensor) -> Result<Tensor> {
    match name {
        "gelu" => activation::gelu(x),
        "softmax_last" => activation::softmax(x, -1),
        "softmax_dim0" => loss::softmax(x, 0),
        "log_softmax" => activation::log_softmax(x, -1),
        "dropout" => dropout_with_mask(x, &M23, P_DROP),
        other => panic!("no elementwise op `{other}`"),
    }
}

/// (op output, scalar loss) for case `op_name` / `variant` from leaf `x`.
fn case(op_name: &str, variant: &str, x: &Tensor) -> Result<(Tensor, Tensor)> {
    let w = cpu(&W23, &[2, 3]);
    let t = cpu(&T23, &[2, 3]);
    let mid = |x: &Tensor| x.mul_scalar(0.5)?.add_scalar(0.1);
    let loss_fn: Option<fn(&Tensor, &Tensor) -> Result<Tensor>> = match op_name {
        "l1" => Some(loss::l1_loss),
        "smooth_l1" => Some(loss::smooth_l1_loss),
        _ => None,
    };
    if let Some(f) = loss_fn {
        let l = match variant {
            "leaf" => f(x, &t)?,
            "intermediate" => f(&x.mul_scalar(0.5)?, &t)?,
            "reused" => f(x, &x.mul_scalar(0.5)?)?,
            v => panic!("variant {v}"),
        };
        return Ok((l.clone(), l));
    }
    Ok(match variant {
        "leaf" => {
            let y = op(op_name, x)?;
            (y.clone(), y.mul(&w)?.sum()?)
        }
        "intermediate" => {
            let y = op(op_name, &mid(x)?)?;
            (y.clone(), y.mul(&w)?.sum()?)
        }
        "reused" => {
            let y = op(op_name, x)?;
            (y.clone(), y.mul(x)?.mul(&w)?.sum()?)
        }
        v => panic!("variant {v}"),
    })
}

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

fn close_all(got: &[f32], want: &[f64], what: &str) -> std::result::Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: length {} want {}", got.len(), want.len()));
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let g = *g as f64;
        if (g - w).abs() > 1e-5 * w.abs().max(1.0) {
            return Err(format!("{what}[{i}]: got {g}, want {w}"));
        }
    }
    Ok(())
}

fn check(fx: &BTreeMap<String, Vec<f64>>, op_name: &str, variant: &str) -> std::result::Result<(), String> {
    let name = format!("{op_name}_{variant}");
    let input: Vec<f32> = fx[&format!("in_{name}")].iter().map(|&v| v as f32).collect();
    let shape: Vec<usize> = fx[&format!("shape_{name}")].iter().map(|&d| d as usize).collect();
    let (out, l, dx) = GradientTape::with_tape(|_| -> Result<(Vec<f32>, f32, Vec<f32>)> {
        let leaf = cpu(&input, &shape).with_requires_grad(true);
        let (out, l) = case(op_name, variant, &leaf)?;
        l.backward()?;
        let dx = leaf.grad().map(|g| g.to_vec::<f32>()).transpose()?.unwrap_or_default();
        Ok((out.to_vec::<f32>()?, l.item()? as f32, dx))
    })
    .map_err(|e| format!("{name}: {e}"))?;
    close_all(&out, &fx[&format!("out_{name}")], &format!("{name} out"))?;
    close_all(&[l], &fx[&format!("loss_{name}")], &format!("{name} loss"))?;
    close_all(&dx, &fx[&format!("dx_{name}")], &format!("{name} dx"))
}

#[test]
fn backward_matches_pytorch() {
    let fx = parse();
    let mut failures = Vec::new();
    let mut checked = 0;
    for op_name in OPS {
        for variant in VARIANTS {
            checked += 1;
            if let Err(e) = check(&fx, op_name, variant) {
                failures.push(e);
            }
        }
    }
    assert_eq!(checked * 5, fx.len(), "fixture and test cover different cases");
    assert!(failures.is_empty(), "{} failing cases:\n{}", failures.len(), failures.join("\n"));
}

/// Off the tape the ops give the same values and record nothing.
#[test]
fn forward_off_tape_matches_pytorch() {
    let fx = parse();
    for op_name in ["gelu", "softmax_last", "softmax_dim0", "log_softmax", "dropout"] {
        let x = cpu(&fx[&format!("in_{op_name}_leaf")].iter().map(|&v| v as f32).collect::<Vec<_>>(), &[2, 3]);
        let y = op(op_name, &x).unwrap();
        assert!(!y.requires_grad(), "{op_name}: off-tape output must not require grad");
        close_all(&y.to_vec::<f32>().unwrap(), &fx[&format!("out_{op_name}_leaf")], op_name).unwrap();
    }
}

/// The `Dropout` layer's backward uses the mask its forward drew: the gradient
/// of `sum(w * dropout(x))` is `w / (1 - p)` exactly where the output is kept.
#[test]
fn dropout_layer_backward_reuses_forward_mask() {
    let p = 0.5;
    let n = 4096;
    let x_vals: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32).collect(); // all nonzero
    let w_vals: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32).collect();
    let (y, dx) = GradientTape::with_tape(|_| -> Result<(Vec<f32>, Vec<f32>)> {
        let x = cpu(&x_vals, &[64, 64]).with_requires_grad(true);
        let mut layer = Dropout::new(p);
        layer.train();
        let y = layer.forward(&x)?;
        y.mul(&cpu(&w_vals, &[64, 64]))?.sum()?.backward()?;
        Ok((y.to_vec::<f32>()?, x.grad().expect("dx").to_vec::<f32>()?))
    })
    .unwrap();
    let kept = y.iter().filter(|&&v| v != 0.0).count();
    assert!(kept > n / 4 && kept < 3 * n / 4, "dropout kept {kept} of {n} at p = {p}");
    let scale = (1.0 / (1.0 - p)) as f32;
    for i in 0..n {
        let want = if y[i] != 0.0 { w_vals[i] * scale } else { 0.0 };
        assert_eq!(dx[i], want, "element {i}: y = {}, dx = {}", y[i], dx[i]);
        if y[i] != 0.0 {
            assert_eq!(y[i], x_vals[i] * scale, "element {i}: kept value not scaled");
        }
    }
}

/// Two dropout calls draw different masks (the old clock-only seed could repeat).
#[test]
fn dropout_masks_differ_between_calls() {
    let a = ferrum_nn::norm::dropout_mask(256, 0.5);
    let b = ferrum_nn::norm::dropout_mask(256, 0.5);
    assert_ne!(a, b);
}
