//! Softmax, log_softmax and the cross-entropy losses on logits with large gaps
//! (rows spanning ±100 and ±1000), against PyTorch float32
//! (`tests/fixtures/gen_stability_reference.py`).
//!
//! Before 0.4.0 `log_softmax` was `log(softmax(x))`: here the softmax of most
//! entries underflows to 0, so the output held `-inf` and the gradient NaN.

use std::collections::BTreeMap;

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};
use ferrum_nn::{activation, loss};

const REFERENCE: &str = include_str!("fixtures/stability_reference.txt");

// Constants: must match the Python generator exactly.
const XL: [f32; 8] = [0.0, 100.0, -100.0, 50.0, 1000.0, -1000.0, 0.0, 999.5];
const W24: [f32; 8] = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5, 2.0, -0.75];
const LABELS: [usize; 2] = [2, 1];

fn t24(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, vec![2, 4], Device::Cpu).unwrap()
}

fn onehot() -> Tensor {
    let mut v = [0.0f32; 8];
    for (row, &c) in LABELS.iter().enumerate() {
        v[row * 4 + c] = 1.0;
    }
    t24(&v)
}

/// (output, scalar loss) for one case; mirrors the generator's CASES.
fn case(name: &str, x: &Tensor) -> Result<(Tensor, Tensor)> {
    let weighted = |y: Tensor| -> Result<(Tensor, Tensor)> {
        let l = y.mul(&t24(&W24))?.sum()?;
        Ok((y, l))
    };
    match name {
        "log_softmax_last" => weighted(activation::log_softmax(x, -1)?),
        "log_softmax_dim0" => weighted(loss::log_softmax(x, 0)?),
        "softmax_last" => weighted(activation::softmax(x, -1)?),
        "cross_entropy" => {
            let l = loss::cross_entropy_loss(&activation::log_softmax(x, -1)?, &onehot())?;
            Ok((l.clone(), l))
        }
        other => panic!("no case `{other}`"),
    }
}

const CASES: [&str; 4] = ["log_softmax_last", "log_softmax_dim0", "softmax_last", "cross_entropy"];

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
        if !g.is_finite() || (g - w).abs() > 1e-5 * w.abs().max(1.0) {
            return Err(format!("{what}[{i}]: got {g}, want {w}"));
        }
    }
    Ok(())
}

#[test]
fn large_logit_gaps_match_pytorch() {
    let fx = parse();
    assert_eq!(CASES.len() * 2 + 1, fx.len(), "fixture and test cover different cases");
    let failures: Vec<String> = CASES
        .iter()
        .filter_map(|&name| {
            let r = GradientTape::with_tape(|_| -> Result<(Vec<f32>, Vec<f32>)> {
                let x = t24(&XL).with_requires_grad(true);
                let (out, l) = case(name, &x)?;
                l.backward()?;
                Ok((out.to_vec::<f32>()?, x.grad().unwrap().to_vec::<f32>()?))
            });
            let (out, dx) = match r {
                Ok(v) => v,
                Err(e) => return Some(format!("{name}: {e}")),
            };
            close_all(&out, &fx[&format!("out_{name}")], &format!("{name} out"))
                .and_then(|_| close_all(&dx, &fx[&format!("dx_{name}")], &format!("{name} dx")))
                .err()
        })
        .collect();
    assert!(failures.is_empty(), "{} failing cases:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn nll_of_log_softmax_is_finite() {
    let fx = parse();
    let x = t24(&XL);
    let labels = Tensor::from_slice(&[LABELS[0] as i64, LABELS[1] as i64], vec![2], Device::Cpu).unwrap();
    let l = loss::nll_loss(&activation::log_softmax(&x, -1).unwrap(), &labels).unwrap();
    close_all(&l.to_vec::<f32>().unwrap(), &fx["out_nll"], "nll").unwrap();
}
