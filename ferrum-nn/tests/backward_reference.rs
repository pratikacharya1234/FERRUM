//! Backward of GELU (exact erf), SiLU, softmax (last dim and dim 0), log_softmax,
//! dropout and the L1 losses, against PyTorch float32
//! (`tests/fixtures/gen_backward_reference.py`). For each op the forward output
//! is compared element by element, then the gradient of a scalar loss w.r.t. the
//! leaf, with the op's input as a leaf, an intermediate, and reused.

use std::collections::BTreeMap;

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};
use ferrum_nn::norm::{dropout_mask, dropout_with_mask, Dropout};
use ferrum_nn::{activation, loss, Module};

const REFERENCE: &str = include_str!("fixtures/backward_reference.txt");

// Constants: must match the Python generator exactly.
const X23: [f32; 6] = [0.5, -1.2, 2.0, 1.5, 0.3, -0.7];
const W23: [f32; 6] = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5];
const T23: [f32; 6] = [0.5, 1.1, -0.5, 0.5, 0.4, -1.3];
const M23: [bool; 6] = [true, false, true, true, false, true];
const P_DROP: f64 = 0.4;

const ELEMENTWISE: [&str; 6] = ["gelu", "silu", "softmax_last", "softmax_dim0", "log_softmax", "dropout"];
const LOSSES: [&str; 2] = ["l1", "smooth_l1"];
const VARIANTS: [&str; 3] = ["leaf", "intermediate", "reused"];

fn t23(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, vec![2, 3], Device::Cpu).unwrap()
}

fn elementwise(name: &str, x: &Tensor) -> Result<Tensor> {
    match name {
        "gelu" => activation::gelu(x),
        "silu" => activation::silu(x),
        "softmax_last" => activation::softmax(x, -1),
        "softmax_dim0" => loss::softmax(x, 0),
        "log_softmax" => activation::log_softmax(x, -1),
        "dropout" => dropout_with_mask(x, &M23, P_DROP),
        other => panic!("no elementwise op `{other}`"),
    }
}

/// (op output, scalar loss) for one case, built from leaf `x`; mirrors the generator.
fn case(op_name: &str, variant: &str, x: &Tensor) -> Result<(Tensor, Tensor)> {
    if LOSSES.contains(&op_name) {
        let f = if op_name == "l1" { loss::l1_loss } else { loss::smooth_l1_loss };
        let l = match variant {
            "leaf" => f(x, &t23(&T23))?,
            "intermediate" => f(&x.mul_scalar(0.5)?, &t23(&T23))?,
            _ => f(x, &x.mul_scalar(0.5)?)?,
        };
        return Ok((l.clone(), l));
    }
    let input = if variant == "intermediate" { x.mul_scalar(0.5)?.add_scalar(0.1)? } else { x.clone() };
    let y = elementwise(op_name, &input)?;
    let weighted = if variant == "reused" { y.mul(x)? } else { y.clone() };
    let l = weighted.mul(&t23(&W23))?.sum()?;
    Ok((y, l))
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
    let (out, l, dx) = GradientTape::with_tape(|_| -> Result<(Vec<f32>, f32, Vec<f32>)> {
        let leaf = t23(&X23).with_requires_grad(true);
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
    let names: Vec<&str> = ELEMENTWISE.iter().chain(&LOSSES).copied().collect();
    assert_eq!(names.len() * VARIANTS.len() * 3, fx.len(), "fixture and test cover different cases");
    let failures: Vec<String> = names
        .iter()
        .flat_map(|op| VARIANTS.iter().map(move |v| (*op, *v)))
        .filter_map(|(op, v)| check(&fx, op, v).err())
        .collect();
    assert!(failures.is_empty(), "{} failing cases:\n{}", failures.len(), failures.join("\n"));
}

/// Off the tape the ops give the same values and record nothing.
#[test]
fn forward_off_tape_matches_pytorch() {
    let fx = parse();
    for name in ELEMENTWISE {
        let y = elementwise(name, &t23(&X23)).unwrap();
        assert!(!y.requires_grad(), "{name}: off-tape output must not require grad");
        close_all(&y.to_vec::<f32>().unwrap(), &fx[&format!("out_{name}_leaf")], name).unwrap();
    }
}

#[test]
fn softmax_rejects_out_of_range_dim() {
    assert!(activation::softmax(&t23(&X23), 2).is_err());
    assert!(activation::softmax(&t23(&X23), -3).is_err());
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
        let x = Tensor::from_slice(&x_vals, vec![64, 64], Device::Cpu)?.with_requires_grad(true);
        let w = Tensor::from_slice(&w_vals, vec![64, 64], Device::Cpu)?;
        let y = Dropout::new(p).forward(&x)?;
        y.mul(&w)?.sum()?.backward()?;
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

/// Two dropout calls draw different masks, even back to back.
#[test]
fn dropout_masks_differ_between_calls() {
    assert_ne!(dropout_mask(256, 0.5), dropout_mask(256, 0.5));
}
