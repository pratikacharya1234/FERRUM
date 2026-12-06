//! A tiny decoder-only transformer (RMSNorm, RoPE, causal multi-head attention
//! with batch > 1, SwiGLU) against PyTorch float32, from identical weights and
//! tokens (`tests/fixtures/gen_tiny_transformer_reference.py`).
//!
//! Compared: logits, the cross-entropy loss, the gradient of every parameter,
//! and every parameter after one AdamW step. Each comparison uses
//! `|got - want| <= tol * max(1, |want|)`; the tolerances are the constants
//! below, and the test prints the largest error seen for each quantity.

use std::collections::BTreeMap;

use ferrum_autograd::tape::GradientTape;
use ferrum::prelude::{AutogradTensor, Device, Result, Tensor};
use ferrum_nn::embedding::Embedding;
use ferrum_nn::norm::RMSNorm;
use ferrum_nn::transformer::{CausalSelfAttention, SwiGLU};
use ferrum_nn::{activation, loss, Linear, Module};
use ferrum_optim::{Adam, AdamConfig, Optimizer};

const REFERENCE: &str = include_str!("fixtures/tiny_transformer_reference.txt");

// Must match the generator.
const VOCAB: usize = 11;
const HEADS: usize = 2;
const N_LAYERS: usize = 2;
const BATCH: usize = 3;
const SEQ: usize = 5;
const EPS: f64 = 1e-5;
const LR: f64 = 1e-2;
const WEIGHT_DECAY: f64 = 0.1;

/// Tolerances (relative, with an absolute floor of the same size below 1).
const TOL_LOGITS: f64 = 1e-5;
const TOL_LOSS: f64 = 1e-6;
const TOL_GRAD: f64 = 1e-5;
const TOL_STEP: f64 = 1e-6;

fn param_order() -> Vec<String> {
    let mut names = vec!["emb".to_string()];
    for l in 0..N_LAYERS {
        names.push(format!("l{l}_norm1"));
        for w in ["wq", "wk", "wv", "wo"] {
            names.push(format!("l{l}_{w}"));
        }
        names.push(format!("l{l}_norm2"));
        for w in ["w_gate", "w_up", "w_down"] {
            names.push(format!("l{l}_{w}"));
        }
    }
    names.push("norm_f".into());
    names.push("head".into());
    names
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

struct Block {
    norm1: RMSNorm,
    attn: CausalSelfAttention,
    norm2: RMSNorm,
    mlp: SwiGLU,
}

struct TinyLm {
    emb: Embedding,
    blocks: Vec<Block>,
    norm_f: RMSNorm,
    head: Linear,
}

impl TinyLm {
    /// Wires the given parameter tensors (shared, not copied) into the model.
    fn new(p: &BTreeMap<String, Tensor>) -> Result<Self> {
        let lin = |name: &str| Linear::from_weights(p[name].clone(), None);
        let blocks = (0..N_LAYERS)
            .map(|l| -> Result<Block> {
                let n = |w: &str| format!("l{l}_{w}");
                Ok(Block {
                    norm1: RMSNorm::from_weight(p[&n("norm1")].clone(), EPS),
                    attn: CausalSelfAttention::from_linears(
                        lin(&n("wq"))?,
                        lin(&n("wk"))?,
                        lin(&n("wv"))?,
                        lin(&n("wo"))?,
                        HEADS,
                    )?,
                    norm2: RMSNorm::from_weight(p[&n("norm2")].clone(), EPS),
                    mlp: SwiGLU { w_gate: lin(&n("w_gate"))?, w_up: lin(&n("w_up"))?, w_down: lin(&n("w_down"))? },
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            emb: Embedding::from_pretrained(p["emb"].clone(), false)?,
            blocks,
            norm_f: RMSNorm::from_weight(p["norm_f"].clone(), EPS),
            head: lin("head")?,
        })
    }

    /// tokens `[batch, seq]` -> logits `[batch, seq, vocab]`.
    fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        let mut x = self.emb.forward(tokens)?;
        for b in &self.blocks {
            x = x.add(&b.attn.forward(&b.norm1.forward(&x)?)?)?;
            x = x.add(&b.mlp.forward(&b.norm2.forward(&x)?)?)?;
        }
        self.head.forward(&self.norm_f.forward(&x)?)
    }
}

/// Largest `|got - want| / max(1, |want|)`; NaN or inf count as infinite.
fn max_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(&g, &w)| {
            let g = g as f64;
            if g.is_finite() { (g - w).abs() / w.abs().max(1.0) } else { f64::INFINITY }
        })
        .fold(0.0, f64::max)
}

#[test]
fn tiny_transformer_matches_pytorch() {
    let fx = parse();
    let names = param_order();
    let params: BTreeMap<String, Tensor> = names
        .iter()
        .map(|n| {
            let shape: Vec<usize> = fx[&format!("shape_{n}")].iter().map(|&v| v as usize).collect();
            let v: Vec<f32> = fx[&format!("init_{n}")].iter().map(|&v| v as f32).collect();
            (n.clone(), Tensor::from_slice(&v, shape, Device::Cpu).unwrap().with_requires_grad(true))
        })
        .collect();
    let model = TinyLm::new(&params).unwrap();

    let ids = |key: &str| -> Vec<i64> { fx[key].iter().map(|&v| v as i64).collect() };
    let tokens = Tensor::from_slice(&ids("tokens"), vec![BATCH, SEQ], Device::Cpu).unwrap();
    let mut onehot = vec![0.0f32; BATCH * SEQ * VOCAB];
    for (row, &t) in ids("targets").iter().enumerate() {
        onehot[row * VOCAB + t as usize] = 1.0;
    }
    let onehot = Tensor::from_slice(&onehot, vec![BATCH * SEQ, VOCAB], Device::Cpu).unwrap();

    let (logits, loss_value) = GradientTape::with_tape(|_| -> Result<(Tensor, f32)> {
        let logits = model.forward(&tokens)?;
        let flat = logits.reshape(vec![BATCH * SEQ, VOCAB])?;
        let l = loss::cross_entropy_loss(&activation::log_softmax(&flat, -1)?, &onehot)?;
        l.backward()?;
        Ok((logits, l.item()? as f32))
    })
    .unwrap();

    let mut report = Vec::new();
    let mut failures = Vec::new();
    let mut check = |what: &str, err: f64, tol: f64| {
        report.push(format!("{what:<18} max rel err {err:.2e} (tol {tol:.0e})"));
        if !(err <= tol) {
            failures.push(format!("{what}: {err:.3e} > {tol:.0e}"));
        }
    };

    let want_shape: Vec<usize> = fx["shape_logits"].iter().map(|&v| v as usize).collect();
    assert_eq!(logits.shape(), want_shape.as_slice());
    check("logits", max_err(&logits.to_vec::<f32>().unwrap(), &fx["logits"]), TOL_LOGITS);
    check("loss", max_err(&[loss_value], &fx["loss"]), TOL_LOSS);

    let mut worst_grad = (0.0, String::new());
    for n in &names {
        let g = params[n].grad().unwrap_or_else(|| panic!("{n}: no gradient"));
        let e = max_err(&g.to_vec::<f32>().unwrap(), &fx[&format!("grad_{n}")]);
        if e > worst_grad.0 || worst_grad.1.is_empty() {
            worst_grad = (e, n.clone());
        }
        check(&format!("grad {n}"), e, TOL_GRAD);
    }

    // One AdamW step (FERRUM's Adam with weight decay is decoupled, as AdamW).
    let mut opt = Adam::new(
        names.iter().map(|n| params[n].clone()).collect(),
        AdamConfig::new(LR).with_betas(0.9, 0.999).with_weight_decay(WEIGHT_DECAY),
    );
    opt.step().unwrap();
    for n in &names {
        let e = max_err(&params[n].to_vec::<f32>().unwrap(), &fx[&format!("after_{n}")]);
        check(&format!("step {n}"), e, TOL_STEP);
    }

    println!("{}", report.join("\n"));
    println!("worst gradient: {} ({:.2e})", worst_grad.1, worst_grad.0);
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
}
