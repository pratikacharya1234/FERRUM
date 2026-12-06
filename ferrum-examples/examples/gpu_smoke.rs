//! GPU dispatch correctness smoke test.
//!
//! Runs ops on both CPU and GPU with identical inputs and compares the
//! results: every op the CUDA dispatch path implements, then the layers a
//! small decoder uses (batched matmul, softmax, log_softmax, SiLU,
//! embedding, RMSNorm, RoPE) with their gradients, then one training step
//! of a tiny transformer. Run this on a GPU machine BEFORE trusting GPU
//! training output:
//!
//! ```sh
//! cargo run --release --example gpu_smoke
//! ```
//!
//! Every check runs: an error or a panic fails that check and the run goes
//! on. The run ends with `<passed> passed, <failed> failed` and the names
//! of the failed checks, and exits 1 if any failed. Without a CUDA device it
//! prints `SKIPPED` and exits 0, or exits 2 when `FERRUM_REQUIRE_GPU=1`.

use std::panic::{catch_unwind, AssertUnwindSafe};

use ferrum::prelude::*;
use ferrum_autograd::tape::GradientTape;
use ferrum_nn::Module;

const TOL: f32 = 1e-3;

struct Harness {
    passes: usize,
    failed: Vec<String>,
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

impl Harness {
    fn fail(&mut self, name: &str, why: &str) {
        println!("FAIL {name}: {why}");
        self.failed.push(name.to_string());
    }

    /// Max of |cpu - gpu| / max(|cpu|, 1) must be within `tol`, and the GPU
    /// must be non-finite exactly where the CPU is.
    fn compare_tol(&mut self, name: &str, cpu: &Tensor, gpu: &Tensor, tol: f32) {
        let c = match cpu.to_vec::<f32>() {
            Ok(c) => c,
            Err(e) => return self.fail(name, &format!("CPU read failed: {e}")),
        };
        let g = match gpu.to_vec::<f32>() {
            Ok(g) => g,
            Err(e) => return self.fail(name, &format!("GPU read failed: {e}")),
        };
        if c.len() != g.len() {
            return self.fail(name, &format!("length {} vs {}", c.len(), g.len()));
        }
        // f32::max ignores NaN, so non-finite values are checked on their own.
        let bad_finite = c.iter().zip(&g).filter(|(a, b)| a.is_finite() != b.is_finite()).count();
        let max_err = c
            .iter()
            .zip(&g)
            .filter(|(a, b)| a.is_finite() && b.is_finite())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        if bad_finite > 0 || max_err > tol {
            self.fail(
                name,
                &format!("max relative error {max_err:.3e} (tol {tol:.0e}), finite mismatches {bad_finite}"),
            );
            println!("  cpu: {:?}", &c[..c.len().min(8)]);
            println!("  gpu: {:?}", &g[..g.len().min(8)]);
        } else {
            println!("ok   {name} (max err {max_err:.2e})");
            self.passes += 1;
        }
    }

    /// One check: `f` returns (CPU result, GPU result).
    fn check(&mut self, name: &str, f: impl FnOnce() -> Result<(Tensor, Tensor)>) {
        self.check_tol(name, TOL, f)
    }

    fn check_tol(&mut self, name: &str, tol: f32, f: impl FnOnce() -> Result<(Tensor, Tensor)>) {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok((c, g))) => self.compare_tol(name, &c, &g, tol),
            Ok(Err(e)) => self.fail(name, &format!("error: {e}")),
            Err(p) => self.fail(name, &format!("panic: {}", panic_message(&*p))),
        }
    }

    /// Several checks from one computation: `f` returns one (CPU, GPU) pair
    /// per name. If it errors or panics, every name fails.
    fn group(&mut self, names: &[&str], f: impl FnOnce() -> Result<Vec<(Tensor, Tensor)>>) {
        let why = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(pairs)) if pairs.len() == names.len() => {
                for (name, (c, g)) in names.iter().zip(&pairs) {
                    self.compare_tol(name, c, g, TOL);
                }
                return;
            }
            Ok(Ok(pairs)) => format!("{} results for {} checks", pairs.len(), names.len()),
            Ok(Err(e)) => format!("error: {e}"),
            Err(p) => format!("panic: {}", panic_message(&*p)),
        };
        for name in names {
            self.fail(name, &why);
        }
    }
}

/// Deterministic values in [-1, 1].
fn det(n: usize, seed: u32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.731 + seed as f32 * 1.37).sin()).collect()
}

fn leaf(data: &[f32], shape: &[usize], dev: Device) -> Result<Tensor> {
    Ok(Tensor::from_slice(data, shape.to_vec(), dev)?.with_requires_grad(true))
}

/// `sum(out * w)` with fixed weights, so each output element gets a
/// different upstream gradient.
fn weighted_sum(out: &Tensor) -> Result<Tensor> {
    let w = Tensor::from_slice(&det(out.numel(), 99), out.shape().to_vec(), out.device())?;
    out.mul(&w)?.sum()
}

/// Run `f` (returning the forward output) on the tape and backpropagate
/// `weighted_sum` of it. Returns the output.
fn forward_backward(f: impl FnOnce() -> Result<Tensor>) -> Result<Tensor> {
    let mut out = None;
    GradientTape::with_tape(|_t| -> Result<()> {
        let y = f()?;
        weighted_sum(&y)?.backward()?;
        out = Some(y.detach());
        Ok(())
    })?;
    Ok(out.expect("forward ran"))
}

fn grad(t: &Tensor, what: &str) -> Result<Tensor> {
    t.grad().ok_or_else(|| FerrumError::InternalError {
        message: format!("no gradient for {what}"),
    })
}

/// `f` on the CPU and on the GPU, paired up for [`Harness::group`].
fn both(gpu: Device, f: impl Fn(Device) -> Result<Vec<Tensor>>) -> Result<Vec<(Tensor, Tensor)>> {
    let c = f(Device::Cpu)?;
    let g = f(gpu)?;
    if c.len() != g.len() {
        return Err(FerrumError::InternalError {
            message: format!("{} CPU results, {} GPU results", c.len(), g.len()),
        });
    }
    Ok(c.into_iter().zip(g).collect())
}

/// One training step of a tiny decoder (embedding, RMSNorm, causal
/// self-attention with RoPE, RMSNorm, SwiGLU, output projection,
/// log_softmax cross-entropy). Returns the loss and the gradient of every
/// parameter, in `TRANSFORMER_CHECKS` order.
fn tiny_transformer_step(dev: Device) -> Result<Vec<Tensor>> {
    const V: usize = 11;
    const D: usize = 8;
    const HEADS: usize = 2;
    const F: usize = 16;
    const B: usize = 2;
    const T: usize = 5;
    let scaled = |n: usize, seed: u32, s: f32| det(n, seed).iter().map(|x| x * s).collect::<Vec<_>>();
    let ones_ish = |seed: u32| det(D, seed).iter().map(|x| 1.0 + 0.1 * x).collect::<Vec<_>>();

    let emb_w = leaf(&scaled(V * D, 10, 0.5), &[V, D], dev)?;
    let n1 = leaf(&ones_ish(11), &[D], dev)?;
    let n2 = leaf(&ones_ish(12), &[D], dev)?;
    let wq = leaf(&scaled(D * D, 13, 0.3), &[D, D], dev)?;
    let wk = leaf(&scaled(D * D, 14, 0.3), &[D, D], dev)?;
    let wv = leaf(&scaled(D * D, 15, 0.3), &[D, D], dev)?;
    let wo = leaf(&scaled(D * D, 16, 0.3), &[D, D], dev)?;
    let wg = leaf(&scaled(D * F, 17, 0.3), &[D, F], dev)?;
    let wu = leaf(&scaled(D * F, 18, 0.3), &[D, F], dev)?;
    let wd = leaf(&scaled(F * D, 19, 0.3), &[F, D], dev)?;
    let head = leaf(&scaled(D * V, 20, 0.3), &[D, V], dev)?;

    let emb = ferrum_nn::Embedding::from_pretrained(emb_w.clone(), false)?;
    let norm1 = ferrum_nn::RMSNorm::from_weight(n1.clone(), 1e-5);
    let norm2 = ferrum_nn::RMSNorm::from_weight(n2.clone(), 1e-5);
    let lin = |w: &Tensor| ferrum_nn::Linear::from_weights(w.clone(), None);
    let attn = ferrum_nn::CausalSelfAttention::from_linears(lin(&wq)?, lin(&wk)?, lin(&wv)?, lin(&wo)?, HEADS)?;
    let ffn = ferrum_nn::SwiGLU { w_gate: lin(&wg)?, w_up: lin(&wu)?, w_down: lin(&wd)? };
    let out_proj = lin(&head)?;

    let tokens: Vec<i64> = (0..B * T).map(|i| ((i * 7 + 3) % V) as i64).collect();
    let targets: Vec<usize> = (0..B * T).map(|i| (i * 5 + 1) % V).collect();
    let mut onehot = vec![0.0f32; B * T * V];
    for (i, &t) in targets.iter().enumerate() {
        onehot[i * V + t] = 1.0;
    }
    let idx = Tensor::from_slice(&tokens, [B, T], dev)?;
    let onehot = Tensor::from_slice(&onehot, [B, T, V], dev)?;

    let mut loss_out = None;
    GradientTape::with_tape(|_t| -> Result<()> {
        let x = emb.forward(&idx)?;
        let h = x.add(&attn.forward(&norm1.forward(&x)?)?)?;
        let h = h.add(&ffn.forward(&norm2.forward(&h)?)?)?;
        let logp = ferrum_nn::log_softmax(&out_proj.forward(&h)?, -1)?;
        let loss = logp.mul(&onehot)?.sum()?.mul_scalar(-1.0 / (B * T) as f64)?;
        loss.backward()?;
        loss_out = Some(loss.detach());
        Ok(())
    })?;
    let mut out = vec![loss_out.expect("forward ran")];
    for (t, name) in [
        (&emb_w, "embedding"),
        (&n1, "norm1"),
        (&wq, "wq"),
        (&wk, "wk"),
        (&wv, "wv"),
        (&wo, "wo"),
        (&n2, "norm2"),
        (&wg, "w_gate"),
        (&wu, "w_up"),
        (&wd, "w_down"),
        (&head, "head"),
    ] {
        out.push(grad(t, name)?);
    }
    Ok(out)
}

const TRANSFORMER_CHECKS: [&str; 12] = [
    "transformer step: loss",
    "transformer step: grad embedding",
    "transformer step: grad norm1",
    "transformer step: grad wq",
    "transformer step: grad wk",
    "transformer step: grad wv",
    "transformer step: grad wo",
    "transformer step: grad norm2",
    "transformer step: grad w_gate",
    "transformer step: grad w_up",
    "transformer step: grad w_down",
    "transformer step: grad head",
];

fn main() -> Result<()> {
    // FERRUM_SMOKE_SELFTEST=1 runs every check CPU against CPU, to test this
    // program itself on a machine without a GPU. It says nothing about the GPU.
    let selftest = std::env::var("FERRUM_SMOKE_SELFTEST").as_deref() == Ok("1");
    let gpu = if selftest {
        println!("SELF-TEST: CPU vs CPU. This is not a GPU result.");
        Device::Cpu
    } else {
        if let Err(e) = ferrum_cuda::CudaDevice::new(0) {
            println!("No CUDA device found ({e}). Run this on a GPU machine.");
            if std::env::var("FERRUM_REQUIRE_GPU").as_deref() == Ok("1") {
                eprintln!("FAILED: FERRUM_REQUIRE_GPU=1 and no CUDA device");
                std::process::exit(2);
            }
            println!("SKIPPED: 0 checks run");
            return Ok(());
        }
        ferrum_cuda::backend::register_gpu_backend();
        println!(
            "FP32 matmul: {}",
            if ferrum_cuda::allow_tf32() { "TF32 allowed (FERRUM_ALLOW_TF32=1)" } else { "full FP32 (default)" }
        );
        Device::Cuda(0)
    };
    let mut h = Harness { passes: 0, failed: Vec::new() };

    // Fixed inputs on CPU (deterministic values, no RNG dependency). If the
    // upload itself fails nothing below can run, so that is fatal.
    let a_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.37 - 2.0).collect();
    let b_data: Vec<f32> = (0..12).map(|i| (i as f32) * -0.21 + 1.5).collect();
    let a = Tensor::from_slice(&a_data, [4, 3], Device::Cpu)?;
    let b = Tensor::from_slice(&b_data, [4, 3], Device::Cpu)?;
    let ag = a.to_device(gpu)?;
    let bg = b.to_device(gpu)?;

    // ── Original 41 checks ──────────────────────────────────────────
    // Round-trip: upload + download only.
    h.compare_tol("to_device round-trip", &a, &ag, TOL);

    // Binary ops, same shape.
    h.check("add", || Ok((a.add(&b)?, ag.add(&bg)?)));
    h.check("sub", || Ok((a.sub(&b)?, ag.sub(&bg)?)));
    h.check("mul", || Ok((a.mul(&b)?, ag.mul(&bg)?)));
    h.check("div", || Ok((a.div(&b)?, ag.div(&bg)?)));

    // Broadcast: [4,3] + [3] and [4,3] - [4,1].
    h.check("add broadcast [3]", || {
        let bias = Tensor::from_slice(&[0.5f32, -1.0, 2.0], [3], Device::Cpu)?;
        Ok((a.add(&bias)?, ag.add(&bias.to_device(gpu)?)?))
    });
    h.check("sub broadcast [4,1]", || {
        let col = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4, 1], Device::Cpu)?;
        Ok((a.sub(&col)?, ag.sub(&col.to_device(gpu)?)?))
    });

    // Unary ops (shift input for log/sqrt domains).
    let pos = || -> Result<(Tensor, Tensor)> { Ok((a.mul(&a)?.add_scalar(0.1)?, ag.mul(&ag)?.add_scalar(0.1)?)) };
    h.check("relu", || Ok((a.relu()?, ag.relu()?)));
    h.check("exp", || Ok((a.exp()?, ag.exp()?)));
    h.check("log", || {
        let (p, pg) = pos()?;
        Ok((p.log()?, pg.log()?))
    });
    h.check("sqrt", || {
        let (p, pg) = pos()?;
        Ok((p.sqrt()?, pg.sqrt()?))
    });
    h.check("sigmoid", || Ok((a.sigmoid()?, ag.sigmoid()?)));
    h.check("tanh", || Ok((a.tanh()?, ag.tanh()?)));
    h.check("neg", || Ok((a.neg()?, ag.neg()?)));

    // Scalar ops.
    h.check("add_scalar", || Ok((a.add_scalar(3.5)?, ag.add_scalar(3.5)?)));
    h.check("mul_scalar", || Ok((a.mul_scalar(-0.7)?, ag.mul_scalar(-0.7)?)));
    h.check("pow", || {
        let (p, pg) = pos()?;
        Ok((p.pow(1.7)?, pg.pow(1.7)?))
    });
    // pow(2.0) on NEGATIVE values — the Adam grad² path. Fast-math powf
    // is NaN for negative bases; this guards against that regressing.
    h.check("pow(2.0) mixed-sign", || Ok((a.pow(2.0)?, ag.pow(2.0)?)));
    // Full Adam-style denominator on mixed-sign "gradients":
    // sqrt(g^2 * c) + eps, then divide.
    let adam = |t: &Tensor| -> Result<Tensor> { t.pow(2.0)?.mul_scalar(0.999)?.sqrt()?.add_scalar(1e-8) };
    h.check("adam denom mixed-sign", || Ok((adam(&a)?, adam(&ag)?)));
    h.check("adam update", || Ok((a.div(&adam(&a)?)?, ag.div(&adam(&ag)?)?)));

    // Reductions.
    h.check("sum", || Ok((a.sum()?, ag.sum()?)));
    h.check("mean", || Ok((a.mean()?, ag.mean()?)));
    h.check("sum_dim keepdim", || Ok((a.sum_dim(1, true)?, ag.sum_dim(1, true)?)));
    h.check("sum_dim squeeze", || Ok((a.sum_dim(0, false)?, ag.sum_dim(0, false)?)));

    // Matmul, plain and through transposed views (the backward path).
    let w_data: Vec<f32> = (0..6).map(|i| (i as f32) * 0.11 - 0.3).collect();
    let w = Tensor::from_slice(&w_data, [3, 2], Device::Cpu)?;
    let wg = w.to_device(gpu)?;
    h.check("matmul", || Ok((a.matmul(&w)?, ag.matmul(&wg)?)));
    h.check("matmul via a.t()", || Ok((a.t()?.matmul(&a)?, ag.t()?.matmul(&ag)?)));
    h.check("matmul via w.t()", || Ok((w.matmul(&w.t()?)?, wg.matmul(&wg.t()?)?)));

    // contiguous() on a transposed view.
    h.check("contiguous of t()", || Ok((a.t()?.contiguous()?, ag.t()?.contiguous()?)));

    // expand (stride-0 view) consumed by an op.
    h.check("expand + mul", || {
        let s = Tensor::from_slice(&[2.5f32], [1], Device::Cpu)?;
        let sg = s.to_device(gpu)?;
        Ok((s.expand([4usize, 3])?.mul(&a)?, sg.expand([4usize, 3])?.mul(&ag)?))
    });

    // In-place update (optimizer path).
    h.check("sub_inplace", || {
        let p = Tensor::from_slice(&a_data, [4, 3], Device::Cpu)?;
        let pg = p.to_device(gpu)?;
        p.sub_inplace(&b)?;
        pg.sub_inplace(&bg)?;
        Ok((p, pg))
    });

    // End-to-end: one autograd step must produce identical gradients.
    h.check("autograd gradient", || {
        let step = |dev: Device| -> Result<Tensor> {
            let x = Tensor::from_slice(&a_data, [4, 3], dev)?;
            let wt = Tensor::from_slice(&w_data, [3, 2], dev)?.with_requires_grad(true);
            GradientTape::with_tape(|_t| -> Result<()> {
                x.matmul(&wt)?.relu()?.pow(2.0)?.mean()?.backward()
            })?;
            grad(&wt, "weight")
        };
        Ok((step(Device::Cpu)?, step(gpu)?))
    });

    // ── CIFAR-sized section ─────────────────────────────────────────
    // The checks above use tiny shapes. Training runs [128,3072] matmuls
    // and the full cross-entropy chain; replicate both here and compare
    // every intermediate so a divergence names the exact op.
    let big_k = 3072usize;
    let big_n = 64usize;
    let batch = 128usize;
    let xb: Vec<f32> = (0..batch * big_k).map(|i| ((i % 977) as f32) * 0.001 - 0.45).collect();
    let wb: Vec<f32> = (0..big_k * big_n).map(|i| ((i % 641) as f32) * 0.0007 - 0.21).collect();
    // Loose tolerance: with FERRUM_ALLOW_TF32=1 this runs on TF32.
    h.check_tol(&format!("matmul [128,{big_k}]@[{big_k},{big_n}]"), 5e-2, || {
        let xc = Tensor::from_slice(&xb, [batch, big_k], Device::Cpu)?;
        let wc = Tensor::from_slice(&wb, [big_k, big_n], Device::Cpu)?;
        Ok((xc.matmul(&wc)?, xc.to_device(gpu)?.matmul(&wc.to_device(gpu)?)?))
    });

    // Exact cross-entropy chain at [batch, 10], step by step.
    let classes = 10usize;
    let logits_data: Vec<f32> = (0..batch * classes).map(|i| ((i % 37) as f32) * 0.11 - 2.0).collect();
    let labels: Vec<u8> = (0..batch).map(|i| (i % classes) as u8).collect();
    let mut row_max = Vec::with_capacity(batch);
    for row in logits_data.chunks_exact(classes) {
        row_max.push(row.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
    }
    let mut onehot_v = vec![0.0f32; batch * classes];
    for (i, &l) in labels.iter().enumerate() {
        onehot_v[i * classes + l as usize] = 1.0;
    }
    h.group(
        &[
            "ce: shifted (sub [B,1])",
            "ce: exp",
            "ce: sum_dim keepdim [B,1]",
            "ce: log",
            "ce: logp (sub [B,1])",
            "ce: per-sample sum_dim",
            "ce: loss (mean+neg)",
        ],
        || {
            both(gpu, |dev| {
                let logits = Tensor::from_slice(&logits_data, [batch, classes], dev)?;
                let shift = Tensor::from_slice(&row_max, [batch, 1], dev)?;
                let onehot = Tensor::from_slice(&onehot_v, [batch, classes], dev)?;
                let shifted = logits.sub(&shift)?;
                let e = shifted.exp()?;
                let denom = e.sum_dim(1, true)?;
                let log_denom = denom.log()?;
                let logp = shifted.sub(&log_denom)?;
                let per_sample = logp.mul(&onehot)?.sum_dim(1, false)?;
                let loss = per_sample.mean()?.neg()?;
                Ok(vec![shifted, e, denom, log_denom, logp, per_sample, loss])
            })
        },
    );

    // Full training step at real scale: x[128,3072] @ w[3072,10] -> CE
    // -> backward. Compares loss and the weight gradient CPU vs GPU.
    h.group(&["training step: loss", "training step: weight grad"], || {
        let wt_data: Vec<f32> = (0..big_k * classes).map(|i| ((i % 383) as f32) * 0.0009 - 0.17).collect();
        let pairs = both(gpu, |dev| {
            let x = Tensor::from_slice(&xb, [batch, big_k], dev)?;
            let w = Tensor::from_slice(&wt_data, [big_k, classes], dev)?.with_requires_grad(true);
            let onehot = Tensor::from_slice(&onehot_v, [batch, classes], dev)?;
            let mut loss_out = None;
            GradientTape::with_tape(|_t| -> Result<()> {
                let logits = x.matmul(&w)?;
                // Row max on host, like the real example does.
                let ld = logits.to_vec::<f32>()?;
                let mut rm = Vec::with_capacity(batch);
                for row in ld.chunks_exact(classes) {
                    rm.push(row.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
                }
                let shift = Tensor::from_slice(&rm, [batch, 1], dev)?;
                let shifted = logits.sub(&shift)?;
                let log_denom = shifted.exp()?.sum_dim(1, true)?.log()?;
                let logp = shifted.sub(&log_denom)?;
                let loss = logp.mul(&onehot)?.sum_dim(1, false)?.mean()?.neg()?;
                loss.backward()?;
                loss_out = Some(loss);
                Ok(())
            })?;
            Ok(vec![loss_out.expect("forward ran"), grad(&w, "weight")?])
        })?;
        println!(
            "training-step loss: cpu {:.6} vs gpu {:.6}",
            pairs[0].0.item()?,
            pairs[0].1.item()?
        );
        Ok(pairs)
    });

    // ── Decoder layers, forward and backward ────────────────────────
    h.group(
        &[
            "batched matmul [2,3,4,5]@[2,3,5,6]",
            "batched matmul [2,3,4,5]@[2,3,5,6]: grad a",
            "batched matmul [2,3,4,5]@[2,3,5,6]: grad b",
        ],
        || {
            both(gpu, |d| {
                let a = leaf(&det(120, 1), &[2, 3, 4, 5], d)?;
                let b = leaf(&det(180, 2), &[2, 3, 5, 6], d)?;
                let y = forward_backward(|| a.matmul(&b))?;
                Ok(vec![y, grad(&a, "a")?, grad(&b, "b")?])
            })
        },
    );
    h.group(
        &["batched matmul [2,3,4,5]@[5,6] (2-D rhs)", "batched matmul [2,3,4,5]@[5,6]: grad rhs"],
        || {
            both(gpu, |d| {
                let a = Tensor::from_slice(&det(120, 3), [2, 3, 4, 5], d)?;
                let b = leaf(&det(30, 4), &[5, 6], d)?;
                let y = forward_backward(|| a.matmul(&b))?;
                Ok(vec![y, grad(&b, "rhs")?])
            })
        },
    );
    h.group(&["batched matmul [2,1,4,5]@[3,5,6] (broadcast batch)"], || {
        both(gpu, |d| {
            let a = Tensor::from_slice(&det(40, 5), [2, 1, 4, 5], d)?;
            let b = Tensor::from_slice(&det(90, 6), [3, 5, 6], d)?;
            Ok(vec![a.matmul(&b)?])
        })
    });
    h.group(&["batched matmul q@k^T (transposed view) [2,2,5,4]"], || {
        both(gpu, |d| {
            let q = Tensor::from_slice(&det(80, 7), [2, 2, 5, 4], d)?;
            let k = Tensor::from_slice(&det(80, 8), [2, 2, 5, 4], d)?;
            Ok(vec![q.matmul(&k.transpose(-1, -2)?)?])
        })
    });
    h.group(&["softmax(-1) [2,3,5]", "softmax(-1): grad"], || {
        both(gpu, |d| {
            let x = leaf(&det(30, 9).iter().map(|v| v * 3.0).collect::<Vec<_>>(), &[2, 3, 5], d)?;
            let y = forward_backward(|| ferrum_nn::softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["log_softmax(-1) [2,3,5]", "log_softmax(-1): grad"], || {
        both(gpu, |d| {
            let x = leaf(&det(30, 10).iter().map(|v| v * 3.0).collect::<Vec<_>>(), &[2, 3, 5], d)?;
            let y = forward_backward(|| ferrum_nn::log_softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["silu", "silu: grad"], || {
        both(gpu, |d| {
            let x = leaf(&det(24, 11).iter().map(|v| v * 4.0).collect::<Vec<_>>(), &[4, 6], d)?;
            let y = forward_backward(|| ferrum_nn::silu(&x))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["embedding", "embedding: weight grad"], || {
        both(gpu, |d| {
            let w = leaf(&det(7 * 4, 12), &[7, 4], d)?;
            let emb = ferrum_nn::Embedding::from_pretrained(w.clone(), false)?;
            // Repeated indices: their gradients must add up.
            let idx = Tensor::from_slice(&[1i64, 5, 1, 0, 6, 5], [2, 3], d)?;
            let y = forward_backward(|| emb.forward(&idx))?;
            Ok(vec![y, grad(&w, "weight")?])
        })
    });
    h.group(&["rmsnorm", "rmsnorm: input grad", "rmsnorm: weight grad"], || {
        both(gpu, |d| {
            let x = leaf(&det(24, 13).iter().map(|v| v * 2.0).collect::<Vec<_>>(), &[2, 3, 4], d)?;
            let w = leaf(&det(4, 14).iter().map(|v| 1.0 + 0.2 * v).collect::<Vec<_>>(), &[4], d)?;
            let norm = ferrum_nn::RMSNorm::from_weight(w.clone(), 1e-5);
            let y = forward_backward(|| norm.forward(&x))?;
            Ok(vec![y, grad(&x, "x")?, grad(&w, "weight")?])
        })
    });
    h.group(&["rope [2,2,5,4]", "rope: grad"], || {
        both(gpu, |d| {
            let rope = ferrum_nn::RotaryEmbedding::new(4, 10000.0)?;
            let x = leaf(&det(80, 15), &[2, 2, 5, 4], d)?;
            let y = forward_backward(|| rope.apply(&x))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["cat dim 1", "cat dim 1: grad"], || {
        both(gpu, |d| {
            let x = leaf(&det(6, 16), &[2, 3], d)?;
            let y2 = leaf(&det(4, 17), &[2, 2], d)?;
            let out = forward_backward(|| Tensor::cat(&[&x, &y2], 1))?;
            Ok(vec![out, grad(&x, "x")?])
        })
    });
    h.group(&["argmax(-1)"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(30, 18), [5, 6], d)?;
            // I64 indices, compared as f32 (to_dtype has no I64 -> F32).
            let idx: Vec<f32> = x.argmax(-1, false)?.to_vec::<i64>()?.iter().map(|&v| v as f32).collect();
            Ok(vec![Tensor::from_slice(&idx, [5], Device::Cpu)?])
        })
    });

    // ── Tiny transformer: one training step ─────────────────────────
    h.group(&TRANSFORMER_CHECKS, || both(gpu, tiny_transformer_step));

    println!();
    println!("{} passed, {} failed", h.passes, h.failed.len());
    if !h.failed.is_empty() {
        println!("failed checks:");
        for name in &h.failed {
            println!("  {name}");
        }
        std::process::exit(1);
    }
    Ok(())
}
