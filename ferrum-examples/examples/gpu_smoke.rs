//! GPU dispatch correctness smoke test.
//!
//! Runs ops on both CPU and GPU with identical inputs and compares the
//! results: every op the CUDA dispatch path implements, then the layers a
//! small decoder uses (batched matmul, softmax, log_softmax, SiLU,
//! embedding, RMSNorm, RoPE) with their gradients, then one training step
//! of a tiny transformer, then `Module::to_device` for the nn layers, AdamW
//! with gradient clipping and a checkpoint resume on GPU parameters, and 20
//! steps of the `train_shakespeare` trainer on GPU against CPU.
//!
//! The device kernels for softmax, log_softmax, GELU, SiLU, the embedding
//! lookup and gradient, and the ReLU backward mask are also checked to make
//! no host round trip: their forward and backward on the GPU may not read
//! anything back to the host (`ferrum_core::gpu::device_to_host_transfers`),
//! except the one 4-byte bounds flag of an embedding lookup whose indices
//! are already on the GPU.
//!
//! Run this on a GPU machine BEFORE trusting GPU training output:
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
use ferrum_nn::RotaryEmbedding;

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

    /// Bit-for-bit comparison (any NaN matches any NaN; the sign of zero
    /// and of infinity counts), for ops IEEE 754 rounds the same way on
    /// both devices.
    fn compare_exact(&mut self, name: &str, cpu: &Tensor, gpu: &Tensor) {
        let (c, g) = match (cpu.to_vec::<f32>(), gpu.to_vec::<f32>()) {
            (Ok(c), Ok(g)) => (c, g),
            (Err(e), _) => return self.fail(name, &format!("CPU read failed: {e}")),
            (_, Err(e)) => return self.fail(name, &format!("GPU read failed: {e}")),
        };
        if c.len() != g.len() {
            return self.fail(name, &format!("length {} vs {}", c.len(), g.len()));
        }
        let same = |a: f32, b: f32| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits();
        let bad: Vec<usize> = (0..c.len()).filter(|&i| !same(c[i], g[i])).collect();
        if bad.is_empty() {
            println!("ok   {name} (exact, {} elements)", c.len());
            self.passes += 1;
        } else {
            self.fail(name, &format!("{} of {} elements differ (want bit-exact)", bad.len(), c.len()));
            for &i in bad.iter().take(4) {
                println!("  [{i}] cpu {:e} gpu {:e}", c[i], g[i]);
            }
        }
    }

    fn check_exact(&mut self, name: &str, f: impl FnOnce() -> Result<(Tensor, Tensor)>) {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok((c, g))) => self.compare_exact(name, &c, &g),
            Ok(Err(e)) => self.fail(name, &format!("error: {e}")),
            Err(p) => self.fail(name, &format!("panic: {}", panic_message(&*p))),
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

    /// A check with no tensors to compare: passes when `f` returns `Ok`.
    fn check_ok(&mut self, name: &str, f: impl FnOnce() -> Result<String>) {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(note)) => {
                println!("ok   {name} ({note})");
                self.passes += 1;
            }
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

/// The four element-wise binary ops of the flat (contiguous same-shape)
/// kernel, by name.
const FLAT_OPS: [&str; 4] = ["add", "sub", "mul", "div"];

fn binary(op: &str, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    match op {
        "add" => x.add(y),
        "sub" => x.sub(y),
        "mul" => x.mul(y),
        "div" => x.div(y),
        _ => unreachable!("binary op {op}"),
    }
}

/// `data` as a 1-D tensor on `dev` that starts one element into a larger
/// buffer: on the GPU its address is 4 mod 16, so the flat kernel cannot
/// use float4 for it.
fn offset_by_one(data: &[f32], dev: Device) -> Result<Tensor> {
    let v = padded(data);
    Tensor::from_slice(&v, [v.len()], dev)?.narrow(0, 1, data.len())
}

/// `data` behind one leading 0.0: the buffer [`offset_by_one`] views.
fn padded(data: &[f32]) -> Vec<f32> {
    std::iter::once(0.0f32).chain(data.iter().copied()).collect()
}

/// Run `f` with op attribution on; returns the kernel launches it made as
/// `(op, flags, calls)`.
fn launches_of<T>(f: impl FnOnce() -> Result<T>) -> Result<Vec<(String, String, u64)>> {
    use ferrum::core::gpu;
    gpu::reset_op_stats();
    gpu::set_op_attribution(true);
    let r = f();
    gpu::set_op_attribution(false);
    r?;
    Ok(gpu::launch_stats()
        .into_iter()
        .filter(|(k, _)| k.event == gpu::GpuEvent::Launch)
        .map(|(k, c)| (k.op.to_string(), k.flags, c.count))
        .collect())
}

/// `x OP y` in Rust f32 arithmetic (one IEEE operation, as on the GPU).
fn scalar_op(op: &str, x: f32, y: f32) -> f32 {
    match op {
        "add" => x + y,
        "sub" => x - y,
        "mul" => x * y,
        "div" => x / y,
        _ => unreachable!("binary op {op}"),
    }
}

/// Reference for a broadcasting binary op, computed from plain values
/// (each operand row-major over its own shape), never from a tensor view:
/// NumPy broadcasting, `a OP b`. Returns the values and the output shape.
fn bcast_ref(op: &str, a: &[f32], ash: &[usize], b: &[f32], bsh: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let rank = ash.len().max(bsh.len());
    let pad = |s: &[usize]| -> Vec<usize> { std::iter::repeat(1).take(rank - s.len()).chain(s.iter().copied()).collect() };
    let (ap, bp) = (pad(ash), pad(bsh));
    let out: Vec<usize> = ap.iter().zip(&bp).map(|(&x, &y)| x.max(y)).collect();
    let strides = |s: &[usize]| -> Vec<usize> {
        let mut st = vec![0; rank];
        let mut acc = 1;
        for i in (0..rank).rev() {
            st[i] = if s[i] == 1 { 0 } else { acc };
            acc *= s[i];
        }
        st
    };
    let (sa, sb) = (strides(&ap), strides(&bp));
    let n: usize = out.iter().product();
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let (mut rem, mut ia, mut ib) = (i, 0, 0);
        for d in (0..rank).rev() {
            let c = rem % out[d];
            rem /= out[d];
            ia += c * sa[d];
            ib += c * sb[d];
        }
        v.push(scalar_op(op, a[ia], b[ib]));
    }
    (v, out)
}

/// Logical values of a `[d0,d1,d2,d3]` tensor stored as `raw` in the order
/// of the axes `perm` (the tensor is the stored one with axes permuted):
/// `logical[i0,i1,i2,i3] = raw at the stored position of (i0,i1,i2,i3)`.
fn permuted_values(raw: &[f32], dims: [usize; 4], perm: [usize; 4]) -> Vec<f32> {
    // Stored shape: stored axis k is logical axis perm[k].
    let stored: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let mut out = Vec::with_capacity(raw.len());
    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                for i3 in 0..dims[3] {
                    let idx = [i0, i1, i2, i3];
                    let mut off = 0;
                    for k in 0..4 {
                        off = off * stored[k] + idx[perm[k]];
                    }
                    out.push(raw[off]);
                }
            }
        }
    }
    out
}

/// Logical values of the tensor stored row-major as `stored` (`raw`) with
/// every axis reversed (`transpose(0,R-1)`, `transpose(1,R-2)`, ...): the
/// element at logical index `(i0..iR-1)` is the stored one at `(iR-1..i0)`.
fn reversed_values(raw: &[f32], stored: &[usize]) -> Vec<f32> {
    let r = stored.len();
    let logical: Vec<usize> = stored.iter().rev().copied().collect();
    let mut st = vec![1usize; r];
    for k in (0..r.saturating_sub(1)).rev() {
        st[k] = st[k + 1] * stored[k + 1];
    }
    (0..raw.len())
        .map(|i| {
            let (mut rem, mut off) = (i, 0);
            for k in (0..r).rev() {
                off += (rem % logical[k]) * st[r - 1 - k];
                rem /= logical[k];
            }
            raw[off]
        })
        .collect()
}

/// Reverse every axis of `t` with transposes (a view; no copy).
fn reverse_axes(t: &Tensor) -> Result<Tensor> {
    let r = t.ndim();
    let mut v = t.clone();
    for k in 0..r / 2 {
        v = v.transpose(k as i64, (r - 1 - k) as i64)?;
    }
    Ok(v)
}

/// Forces the `_u64` broadcast kernels while alive (test hook), and turns
/// that off again when dropped, error or panic included.
struct ForceU64;
impl ForceU64 {
    fn on() -> Self {
        ferrum_cuda::kernel_launch::set_bcast_force_u64(true);
        ForceU64
    }
}
impl Drop for ForceU64 {
    fn drop(&mut self) {
        ferrum_cuda::kernel_launch::set_bcast_force_u64(false);
    }
}

/// A matmul operand of `nb` (0: a plain 2-D tensor) `rows×cols` matrices on
/// `dev`, laid out as asked, with its logical values (matrix after matrix,
/// row-major) taken from the raw buffer. `trans`: stored as `cols×rows` and
/// viewed through `transpose(-1, -2)`. `pad > 0`: `pad` extra stored
/// columns and the view starts at column 1 (leading dimension above the
/// column count). `row_off`: stored rows skipped before the view, so the
/// view starts at a nonzero offset.
#[allow(clippy::too_many_arguments)]
fn gemm_operand(
    nb: usize,
    rows: usize,
    cols: usize,
    trans: bool,
    pad: usize,
    row_off: usize,
    seed: u32,
    dev: Device,
) -> Result<(Tensor, Vec<f32>)> {
    let (r, c) = if trans { (cols, rows) } else { (rows, cols) };
    let (sr, sc) = (r + row_off, c + pad);
    let co = usize::from(pad > 0);
    let nbs = nb.max(1);
    let raw = det(nbs * sr * sc, seed);
    let mut v = if nb == 0 {
        Tensor::from_slice(&raw, [sr, sc], dev)?
    } else {
        Tensor::from_slice(&raw, [nb, sr, sc], dev)?
    };
    let d0 = usize::from(nb > 0);
    if row_off > 0 || pad > 0 {
        v = v.narrow(d0, row_off, r)?.narrow(d0 + 1, co, c)?;
    }
    if trans {
        v = v.transpose(-1, -2)?;
    }
    let mut logical = Vec::with_capacity(nbs * rows * cols);
    for t in 0..nbs {
        for i in 0..rows {
            for j in 0..cols {
                let (si, sj) = if trans { (j, i) } else { (i, j) };
                logical.push(raw[t * sr * sc + (row_off + si) * sc + co + sj]);
            }
        }
    }
    Ok((v, logical))
}

/// f64 products `a[m,k] @ b[k,n]` and, per element, `sum_p |a_ip b_pj|`.
fn gemm_ref(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut r, mut mag) = (vec![0f64; m * n], vec![0f64; m * n]);
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                let t = a[i * k + p] as f64 * b[p * n + j] as f64;
                r[i * n + j] += t;
                mag[i * n + j] += t.abs();
            }
        }
    }
    (r, mag)
}

/// Unit roundoff of f32.
const F32_U: f64 = 1.0 / (1u64 << 24) as f64;

/// Compare `got` with an f64 reference. `bound[i]` is the allowed absolute
/// error of element `i`. Reports max abs error, max relative error (over
/// elements with |ref| >= 1e-3 max|ref|) and the worst err/bound.
fn tol_compare(got: &Tensor, reference: &[f64], bound: &[f64]) -> Result<String> {
    let g = got.to_vec::<f32>()?;
    if g.len() != reference.len() {
        return Err(FerrumError::InternalError { message: format!("{} values, reference has {}", g.len(), reference.len()) });
    }
    let scale = reference.iter().fold(0f64, |m, r| m.max(r.abs()));
    let (mut max_abs, mut max_rel, mut worst, mut bad) = (0f64, 0f64, 0f64, 0usize);
    for i in 0..g.len() {
        let err = (g[i] as f64 - reference[i]).abs();
        if !err.is_finite() || err > bound[i] {
            bad += 1;
        }
        max_abs = max_abs.max(err);
        if reference[i].abs() >= 1e-3 * scale && scale > 0.0 {
            max_rel = max_rel.max(err / reference[i].abs());
        }
        if bound[i] > 0.0 {
            worst = worst.max(err / bound[i]);
        }
    }
    let msg = format!("{} values, max abs err {max_abs:.2e}, max rel err {max_rel:.2e}, worst err/bound {worst:.3}", g.len());
    if bad > 0 {
        return Err(FerrumError::InternalError { message: format!("{bad} values over the bound; {msg}") });
    }
    Ok(msg)
}

/// GEMM tolerance: |err| <= 2 k u sum_p |a_ip b_pj| (twice the standard
/// dot-product bound, valid for any summation order).
fn gemm_bound(mag: &[f64], k: usize) -> Vec<f64> {
    mag.iter().map(|m| 2.0 * k.max(1) as f64 * F32_U * m).collect()
}

/// Every launch and cuBLAS call `f` makes: (event, op, flags, count).
fn gpu_events_of<T>(f: impl FnOnce() -> Result<T>) -> Result<Vec<(String, String, String, u64)>> {
    use ferrum::core::gpu;
    gpu::reset_op_stats();
    gpu::set_op_attribution(true);
    let r = f();
    gpu::set_op_attribution(false);
    r?;
    Ok(gpu::launch_stats()
        .into_iter()
        .filter(|(k, _)| matches!(k.event, gpu::GpuEvent::Launch | gpu::GpuEvent::Cublas))
        .map(|(k, c)| (format!("{:?}", k.event), k.op.to_string(), k.flags, c.count))
        .collect())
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

/// Run `f` and fail if it read more than `allowed` copies back from CUDA
/// memory to the host.
fn on_device<T>(what: &str, allowed: u64, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let (c0, b0) = ferrum::core::gpu::device_to_host_transfers();
    let out = f()?;
    let (c1, b1) = ferrum::core::gpu::device_to_host_transfers();
    if c1 - c0 > allowed {
        return Err(FerrumError::InternalError {
            message: format!(
                "{what}: {} device-to-host copies ({} bytes), {allowed} allowed: the op left the GPU",
                c1 - c0,
                b1 - b0
            ),
        });
    }
    Ok(out)
}

/// Run `f` and require exactly `n` device-to-host copies when `dev` is a GPU
/// (0 on the CPU). For ops that copy through the host on purpose: the count
/// shows the data moves with `cuMemcpyDtoH`, not by reading device memory.
fn copies_exactly<T>(what: &str, dev: Device, n: u64, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let want = if dev.is_cuda() { n } else { 0 };
    let (c0, _) = ferrum::core::gpu::device_to_host_transfers();
    let out = f()?;
    let (c1, _) = ferrum::core::gpu::device_to_host_transfers();
    if c1 - c0 != want {
        return Err(FerrumError::InternalError {
            message: format!("{what}: {} device-to-host copies, expected {want}", c1 - c0),
        });
    }
    Ok(out)
}

/// I64 indices as an F32 CPU tensor, for comparison (read after counting).
fn indices_f32(t: &Tensor) -> Result<Tensor> {
    let v: Vec<f32> = t.to_vec::<i64>()?.iter().map(|&i| i as f32).collect();
    Tensor::from_slice(&v, t.shape().to_vec(), Device::Cpu)
}

/// [`both`], with the GPU run allowed at most `allowed` device-to-host
/// copies (results are read for comparison only after it returns).
fn both_on_device(
    gpu: Device,
    allowed: u64,
    f: impl Fn(Device) -> Result<Vec<Tensor>>,
) -> Result<Vec<(Tensor, Tensor)>> {
    let c = f(Device::Cpu)?;
    let g = on_device("GPU forward + backward", allowed, || f(gpu))?;
    if c.len() != g.len() {
        return Err(FerrumError::InternalError {
            message: format!("{} CPU results, {} GPU results", c.len(), g.len()),
        });
    }
    Ok(c.into_iter().zip(g).collect())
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

/// Layers for the `to_device` checks, each with an input on the CPU.
fn to_device_cases() -> Result<Vec<(&'static str, Box<dyn Module>, Tensor)>> {
    let x = |shape: &[usize], seed: u32| Tensor::from_slice(&det(shape.iter().product(), seed), shape.to_vec(), Device::Cpu);
    let mut bn = ferrum_nn::BatchNorm1d::new(4);
    bn.eval();
    Ok(vec![
        ("Linear", Box::new(Linear::new(5, 4)), x(&[3, 5], 30)?),
        (
            "Sequential",
            Box::new(Sequential::new().add(Linear::new(5, 6)).add(ReLU::new()).add(Linear::new(6, 2))),
            x(&[3, 5], 31)?,
        ),
        (
            "Embedding",
            Box::new(ferrum_nn::Embedding::new(9, 4, Device::Cpu)),
            Tensor::from_slice(&[1i64, 8, 0, 3], [2, 2], Device::Cpu)?,
        ),
        ("RMSNorm", Box::new(ferrum_nn::RMSNorm::new(4, 1e-5)), x(&[3, 4], 32)?),
        ("LayerNorm", Box::new(ferrum_nn::LayerNorm::new(vec![4], 1e-5)), x(&[3, 4], 33)?),
        ("BatchNorm1d (eval)", Box::new(bn), x(&[3, 4], 34)?),
        ("MLP", Box::new(ferrum_nn::MLP::new(&[4, 6, 3])), x(&[2, 4], 35)?),
        ("Conv2d", Box::new(ferrum_nn::Conv2d::new(2, 3, 3)), x(&[1, 2, 5, 5], 36)?),
        ("CausalSelfAttention", Box::new(ferrum_nn::CausalSelfAttention::new(8, 2)?), x(&[2, 5, 8], 37)?),
        ("SwiGLU", Box::new(ferrum_nn::SwiGLU::new(8, 16)), x(&[2, 5, 8], 38)?),
        ("TransformerEncoderLayer", Box::new(ferrum_nn::TransformerEncoderLayer::new(8, 2, 16)), x(&[2, 5, 8], 39)?),
    ])
}

/// Forward on the CPU, `to_device(gpu)`, check `device()`, forward again.
fn moved_forward(mut m: Box<dyn Module>, x: &Tensor, gpu: Device) -> Result<(Tensor, Tensor)> {
    let cpu = no_grad(|| m.forward(x))?;
    m.to_device(gpu)?;
    let dev = m.device()?;
    if dev != Some(gpu) {
        return Err(FerrumError::InternalError { message: format!("after to_device({gpu:?}) device() is {dev:?}") });
    }
    let g = no_grad(|| m.forward(&x.to_device(gpu)?))?;
    Ok((cpu, g))
}

/// `steps` AdamW steps (weight decay, `clip_grad_norm_`) of a linear least
/// squares fit on `dev`. With `resume = Some((k, path))` the run stops after
/// step `k`, saves params, moments and step count to `path`, and continues
/// from a fresh model and optimizer loaded with `load_checkpoint_to(dev)`.
/// Returns the final weight, bias, and the per-step gradient norms.
fn adamw_run(dev: Device, steps: usize, resume: Option<(usize, std::path::PathBuf)>) -> Result<Vec<Tensor>> {
    use ferrum::optim::{clip_grad_norm_, AdamConfig, AdamState, AdamW, Optimizer};
    use ferrum::serialize::{load_checkpoint_to, save_checkpoint, Checkpoint};

    let x = Tensor::from_slice(&det(8 * 5, 40), [8, 5], dev)?;
    let t = Tensor::from_slice(&det(8 * 3, 41), [8, 3], dev)?;
    let fresh = |w: Tensor, b: Tensor| -> Result<(Linear, AdamW)> {
        let lin = Linear::from_weights(w, Some(b))?;
        let cfg = AdamConfig::new(0.05).with_betas(0.9, 0.95).with_weight_decay(0.1);
        let opt = AdamW::new(lin.parameters(), cfg);
        Ok((lin, opt))
    };
    let (mut lin, mut opt) = fresh(leaf(&det(15, 42), &[5, 3], dev)?, leaf(&det(3, 43), &[3], dev)?)?;
    let mut norms = Vec::new();
    for step in 1..=steps {
        opt.zero_grad();
        GradientTape::with_tape(|_| -> Result<()> {
            let diff = lin.forward(&x)?.sub(&t)?;
            diff.mul(&diff)?.mean()?.backward()
        })?;
        norms.push(clip_grad_norm_(opt.params(), 0.5)? as f32);
        opt.step()?;
        if let Some((k, path)) = &resume {
            if step == *k {
                let p = lin.parameters();
                let st = opt.state();
                let mut ck = Checkpoint::new();
                for (i, name) in ["w", "b"].iter().enumerate() {
                    ck.tensors.insert(format!("param.{name}"), p[i].clone());
                    ck.tensors.insert(format!("m.{name}"), st.m[i].clone().expect("moment after a step"));
                    ck.tensors.insert(format!("v.{name}"), st.v[i].clone().expect("moment after a step"));
                }
                ck.scalars.insert("adam_step".into(), st.step);
                save_checkpoint(&ck, path)?;
                drop((lin, opt));
                let ck = load_checkpoint_to(path, dev)?;
                for (n, t) in &ck.tensors {
                    if t.device() != dev {
                        return Err(FerrumError::InternalError { message: format!("{n} loaded on {:?}", t.device()) });
                    }
                }
                let param = |n: &str| -> Result<Tensor> { Ok(ck.tensor(n)?.clone().with_requires_grad(true)) };
                (lin, opt) = fresh(param("param.w")?, param("param.b")?)?;
                let moment = |n: &str| ck.tensors.get(n).cloned();
                opt.load_state(AdamState {
                    step: ck.scalar("adam_step")?,
                    m: vec![moment("m.w"), moment("m.b")],
                    v: vec![moment("v.w"), moment("v.b")],
                })?;
            }
        }
    }
    let p = lin.parameters();
    Ok(vec![p[0].detach(), p[1].detach(), Tensor::from_slice(&norms, [norms.len()], Device::Cpu)?])
}

/// Deterministic text for the training check: lines of words from a fixed
/// list, chosen by SplitMix64.
fn smoke_text() -> String {
    let words = ["the", "king", "and", "queen", "of", "fair", "verona", "speak", "not", "so", "my", "lord", "hath"];
    let mut rng = ferrum::data::text::SplitMix64::new(7);
    let mut out = String::new();
    for _ in 0..600 {
        for j in 0..8 {
            if j > 0 {
                out.push(' ');
            }
            out.push_str(words[(rng.next_f64() * words.len() as f64) as usize % words.len()]);
        }
        out.push('\n');
    }
    out
}

/// Step-1 loss tolerance, relative (`|cpu - gpu| / max(|cpu|, 1)`): the
/// first loss is a forward pass on identical weights and batch, so only f32
/// summation order differs (cuBLAS, f32 softmax sums on the GPU vs f64 on
/// the CPU).
const SHAKESPEARE_STEP1_TOL: f32 = 1e-4;
/// Tolerance, same measure, for every one of the 20 losses. Calibrated on
/// the CPU: perturbing the initial weights by 1e-5 relative (far more than
/// one op's f32 rounding) moved these 20 losses by at most 1.8e-6, so this
/// model does not amplify rounding over 20 steps; 1e-3 leaves ~1000x room
/// for the per-op differences between devices.
const SHAKESPEARE_TOL: f32 = 1e-3;

/// 20 steps of `ferrum_examples::lm::Trainer` (the `train_shakespeare`
/// model, optimizer, clipping and schedule) on the GPU and on the CPU from
/// the same weights and batches; the 20 losses are compared.
fn shakespeare_steps(h: &mut Harness, gpu: Device) {
    use ferrum::data::text::{split_by_position, CharTokenizer, Tokenizer};
    use ferrum_examples::lm::{LmConfig, Trainer};
    let losses = |dev: Device| -> Result<Tensor> {
        let text = smoke_text();
        let tok = CharTokenizer::from_text(&text);
        let ids = tok.encode(&text)?;
        let (train, _) = split_by_position(&ids, 0.9);
        let cfg = LmConfig {
            vocab: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 2,
            hidden: 64,
            seq_len: 32,
            batch: 4,
            grad_accum: 1,
            lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 5,
            total_steps: 20,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            grad_clip: 1.0,
            init_seed: 1,
            data_seed: 2,
        };
        let mut t = Trainer::new_on(cfg, train, dev)?;
        let got = t.device()?;
        if got != dev {
            return Err(FerrumError::InternalError { message: format!("trainer on {got:?}, asked for {dev:?}") });
        }
        let mut l = Vec::new();
        for _ in 0..20 {
            l.push(t.train_step()?.loss as f32);
        }
        Tensor::from_slice(&l, [20], Device::Cpu)
    };
    let pair = catch_unwind(AssertUnwindSafe(|| -> Result<(Tensor, Tensor)> { Ok((losses(Device::Cpu)?, losses(gpu)?)) }));
    let (c, g) = match pair {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            h.fail("train_shakespeare 20 steps: step 1 loss", &format!("error: {e}"));
            return h.fail("train_shakespeare 20 steps: losses", &format!("error: {e}"));
        }
        Err(p) => {
            let why = format!("panic: {}", panic_message(&*p));
            h.fail("train_shakespeare 20 steps: step 1 loss", &why);
            return h.fail("train_shakespeare 20 steps: losses", &why);
        }
    };
    if let (Ok(cv), Ok(gv)) = (c.to_vec::<f32>(), g.to_vec::<f32>()) {
        println!("train_shakespeare 20 steps (cpu / gpu / rel diff):");
        for (i, (a, b)) in cv.iter().zip(&gv).enumerate() {
            println!("  step {:2}  {a:.6}  {b:.6}  {:.2e}", i + 1, (a - b).abs() / a.abs().max(1.0));
        }
    }
    let first = |t: &Tensor| t.narrow(0, 0, 1).and_then(|t| t.contiguous());
    match (first(&c), first(&g)) {
        (Ok(c1), Ok(g1)) => h.compare_tol("train_shakespeare 20 steps: step 1 loss", &c1, &g1, SHAKESPEARE_STEP1_TOL),
        _ => h.fail("train_shakespeare 20 steps: step 1 loss", "narrow failed"),
    }
    h.compare_tol("train_shakespeare 20 steps: losses", &c, &g, SHAKESPEARE_TOL);
}

/// The LM's gradients on the GPU when backward frees the graph as it goes and
/// when it retains it: the same bits. Then a second backward through the
/// retained graph doubles them. `emb` is left out of the comparison: its
/// gradient is summed with atomics, in an order that varies between runs.
fn retained_graph(h: &mut Harness, gpu: Device) {
    use ferrum_examples::lm::{init_params, lm_loss, LmConfig, TinyLm};
    // Diagnostic: with the fixed-order embedding backward, `emb` is compared too.
    let ordered = std::env::var("FERRUM_DETERMINISTIC_EMBEDDING").as_deref() == Ok("1");
    h.check_ok("retained graph: LM gradients = freed graph's, bitwise; twice = 2x", || {
        let cfg = LmConfig {
            vocab: 17,
            d_model: 64,
            n_layers: 3,
            n_heads: 4,
            hidden: 160,
            seq_len: 48,
            batch: 4,
            grad_accum: 1,
            lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 5,
            total_steps: 20,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            grad_clip: 1.0,
            init_seed: 1,
            data_seed: 2,
        };
        let ids = |k: usize| (0..4 * 48).map(|i| ((i * 7 + i / 5 + k) % 17) as i64).collect::<Vec<_>>();
        let x = Tensor::from_slice(&ids(0), [4, 48], Device::Cpu)?;
        let y = Tensor::from_slice(&ids(3), [4, 48], Device::Cpu)?;
        let grads = |retained: usize, last: bool| -> Result<Vec<(String, Vec<f32>)>> {
            let params = init_params(&cfg)?
                .into_iter()
                .map(|(n, t)| Ok((n, ferrum::nn::module::move_tensor(&t, gpu)?)))
                .collect::<Result<_>>()?;
            let model = TinyLm::from_params(&cfg, &params)?;
            GradientTape::with_tape(|tape| {
                let loss = lm_loss(&model.forward(&x)?, &y)?;
                for _ in 0..retained {
                    tape.backward_retain_graph(&loss)?;
                }
                if last {
                    loss.backward()?;
                }
                let named = model.named_parameters().iter().filter(|(n, _)| ordered || n != "emb");
                named.map(|(n, t)| Ok((n.clone(), grad(t, n)?.to_vec::<f32>()?))).collect()
            })
        };
        let (freed, kept, twice) = (grads(0, true)?, grads(1, false)?, grads(1, true)?);
        let mut n = 0;
        for (((name, f), (_, k)), (_, t)) in freed.iter().zip(&kept).zip(&twice) {
            let differ = |a: &[f32], b: &[f32], m: f32| a.iter().zip(b).filter(|(a, b)| (*a * m).to_bits() != b.to_bits()).count();
            let (dk, dt) = (differ(f, k, 1.0), differ(f, t, 2.0));
            if dk + dt > 0 || f.iter().all(|v| *v == 0.0) {
                return Err(FerrumError::InternalError {
                    message: format!("{name}: {dk} retained, {dt} doubled of {} differ, or all zero", f.len()),
                });
            }
            n += f.len();
        }
        let emb = freed.iter().find(|(n, _)| n == "emb").map_or(0, |(_, v)| v.iter().filter(|x| **x != 0.0).count());
        Ok(format!("{n} elements in {} tensors, emb compared: {ordered} ({emb} nonzero)", freed.len()))
    });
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

// ── Fused RMSNorm (perf-b8): f64 references and error bounds ─────────

/// eps of the RMSNorm checks, as the kernels see it (rounded to f32).
const RMS_EPS: f64 = 1e-5;

/// f64 reference of RMSNorm over rows of `len`, its gradients for the
/// upstream gradient `g`, and the allowed absolute error of each value.
/// Built from the raw f32 values. With n = len, N = rows, u = 2^-24:
///
/// - y = x r w, r = 1 / sqrt(sum(x^2) / n + eps):
///   |err| <= (n + 10) u |x r w|.
/// - dx = r w g - x c, c = r^3 sum(g w x) / n:
///   |err| <= (5 n + 36) u (|r w g| + |x| r^3 sum|g w x| / n).
/// - dw = sum over rows of g x r: |err| <= (n + 2 N + 10) u sum|g x r|.
///
/// Each is twice a first-order bound for f32 evaluation in any summation
/// order: sum(x^2) has relative error <= n u; r adds the rounding of 1/n,
/// the multiply, the eps add, sqrt and the division, so r is within
/// (n/2 + 3) u; y two more products; dx: the dot product (n + 2) u of
/// sum|g w x|, r^3 three times r's error, and four roundings; dw: each term
/// (n/2 + 5) u, the sum over rows N u of sum|g x r|.
///
/// Non-finite references (NaN or inf in x) are compared by class in
/// `rms_compare`: NaN must give NaN and inf the same inf.
struct RmsRef {
    y: Vec<f64>,
    dx: Vec<f64>,
    dw: Vec<f64>,
    by: Vec<f64>,
    bdx: Vec<f64>,
    bdw: Vec<f64>,
}

fn rms_ref(x: &[f32], w: &[f32], g: &[f32], len: usize) -> RmsRef {
    let (rows, n, u) = (x.len() / len, len as f64, F32_U);
    let eps = RMS_EPS as f32 as f64;
    let mut out = RmsRef {
        y: vec![0.0; x.len()],
        dx: vec![0.0; x.len()],
        dw: vec![0.0; len],
        by: vec![0.0; x.len()],
        bdx: vec![0.0; x.len()],
        bdw: vec![0.0; len],
    };
    let mut dw_mag = vec![0.0f64; len];
    for row in 0..rows {
        let o = row * len;
        let xv = |j: usize| x[o + j] as f64;
        let gv = |j: usize| g[o + j] as f64;
        let wv = |j: usize| w[j] as f64;
        let ss: f64 = (0..len).map(|j| xv(j) * xv(j)).sum();
        let r = 1.0 / (ss / n + eps).sqrt();
        let dot: f64 = (0..len).map(|j| gv(j) * wv(j) * xv(j)).sum();
        let dot_mag: f64 = (0..len).map(|j| (gv(j) * wv(j) * xv(j)).abs()).sum();
        let r3 = r * r * r;
        let c = r3 * dot / n;
        for j in 0..len {
            out.y[o + j] = xv(j) * r * wv(j);
            out.by[o + j] = (n + 10.0) * u * (xv(j) * r * wv(j)).abs();
            out.dx[o + j] = r * wv(j) * gv(j) - xv(j) * c;
            out.bdx[o + j] = (5.0 * n + 36.0) * u * ((r * wv(j) * gv(j)).abs() + xv(j).abs() * r3 * dot_mag / n);
            let t = gv(j) * xv(j) * r;
            out.dw[j] += t;
            dw_mag[j] += t.abs();
        }
    }
    for j in 0..len {
        out.bdw[j] = (n + 2.0 * rows as f64 + 10.0) * u * dw_mag[j];
    }
    out
}

/// [`tol_compare`] that also accepts non-finite references: a NaN
/// reference needs NaN, an infinite one the same infinity; every other
/// value must be finite and within its bound.
/// `formula` is the stated bound (see [`rms_ref`]) with n and N filled in;
/// the message repeats it with the largest finite bound value.
fn rms_compare(got: &Tensor, reference: &[f64], bound: &[f64], formula: &str) -> Result<String> {
    let g = got.to_vec::<f32>()?;
    if g.len() != reference.len() {
        return Err(FerrumError::InternalError { message: format!("{} values, reference has {}", g.len(), reference.len()) });
    }
    let scale = reference.iter().filter(|r| r.is_finite()).fold(0f64, |m, r| m.max(r.abs()));
    let (mut max_abs, mut max_rel, mut worst, mut bad, mut nonfinite) = (0f64, 0f64, 0f64, 0usize, 0usize);
    for i in 0..g.len() {
        let (a, r) = (g[i] as f64, reference[i]);
        if !r.is_finite() {
            if (r.is_nan() && a.is_nan()) || a == r {
                nonfinite += 1;
            } else {
                bad += 1;
            }
            continue;
        }
        let err = (a - r).abs();
        if !err.is_finite() || err > bound[i] {
            bad += 1;
        }
        if err.is_finite() {
            max_abs = max_abs.max(err);
            if r.abs() >= 1e-3 * scale && scale > 0.0 {
                max_rel = max_rel.max(err / r.abs());
            }
            if bound[i] > 0.0 {
                worst = worst.max(err / bound[i]);
            }
        }
    }
    let nf = if nonfinite > 0 { format!(", {nonfinite} non-finite as the reference") } else { String::new() };
    let max_bound = bound.iter().filter(|b| b.is_finite()).fold(0f64, |m, b| m.max(*b));
    let msg = format!(
        "{} values, bound {formula} (largest {max_bound:.2e}), max abs err {max_abs:.2e}, max rel err {max_rel:.2e}, worst err/bound {worst:.3}{nf}",
        g.len()
    );
    if bad > 0 {
        return Err(FerrumError::InternalError { message: format!("{bad} values wrong; {msg}") });
    }
    Ok(msg)
}

/// How the RMSNorm input reaches the layer.
#[derive(Clone, Copy, PartialEq)]
enum RmsInput {
    /// A contiguous leaf (16-byte aligned on the GPU).
    Plain,
    /// A contiguous view one element into a larger leaf: 4 mod 16 on the
    /// GPU, so the fused kernel cannot use float4.
    Misaligned,
    /// The transpose of a leaf stored `[len, rows]`: not contiguous, so the
    /// layer composes the norm from primitive ops.
    Transposed,
}

/// RMSNorm (eps `RMS_EPS`) of `x` (`[rows, len]` values, row-major) with
/// weight `w` on `dev`, forward and backward of `weighted_sum`, nothing read
/// back to the host on the way. Returns (y, dx, dw), dx in `[rows, len]`
/// order.
fn rms_run(x: &[f32], w: &[f32], rows: usize, input: RmsInput, dev: Device) -> Result<(Tensor, Tensor, Tensor)> {
    let len = w.len();
    let wt = leaf(w, &[len], dev)?;
    let norm = ferrum_nn::RMSNorm::from_weight(wt.clone(), RMS_EPS);
    let (base, y) = match input {
        RmsInput::Plain => {
            let base = leaf(x, &[rows, len], dev)?;
            let y = on_device("rmsnorm", 0, || forward_backward(|| norm.forward(&base)))?;
            (base, y)
        }
        RmsInput::Misaligned => {
            // The view itself is the leaf (narrow has no backward).
            let p = padded(x);
            let base = Tensor::from_slice(&p, [p.len()], dev)?.narrow(0, 1, x.len())?.reshape([rows, len])?.with_requires_grad(true);
            let y = on_device("rmsnorm", 0, || forward_backward(|| norm.forward(&base)))?;
            (base, y)
        }
        RmsInput::Transposed => {
            let stored: Vec<f32> = (0..len * rows).map(|i| x[(i % rows) * len + i / rows]).collect();
            let base = leaf(&stored, &[len, rows], dev)?;
            let y = on_device("rmsnorm", 0, || forward_backward(|| norm.forward(&base.transpose(0, 1)?)))?;
            (base, y)
        }
    };
    let dx = grad(&base, "x")?;
    let dx = match input {
        RmsInput::Plain | RmsInput::Misaligned => dx,
        RmsInput::Transposed => dx.transpose(0, 1)?.contiguous()?,
    };
    Ok((y, dx, grad(&wt, "weight")?))
}

/// Three checks (y, dx, dw) of one RMSNorm case against the f64 reference.
fn rms_f64_case(h: &mut Harness, label: &str, x: &[f32], w: &[f32], rows: usize, input: RmsInput, gpu: Device) {
    rms_f64_case_dx_rows(h, label, x, w, rows, input, gpu, rows, "");
}

/// As [`rms_f64_case`], but dx is compared only on rows `0..dx_rows`; `note`
/// says why the other rows are left out and is added to the check's message.
#[allow(clippy::too_many_arguments)]
fn rms_f64_case_dx_rows(
    h: &mut Harness,
    label: &str,
    x: &[f32],
    w: &[f32],
    rows: usize,
    input: RmsInput,
    gpu: Device,
    dx_rows: usize,
    note: &str,
) {
    let run = match catch_unwind(AssertUnwindSafe(|| rms_run(x, w, rows, input, gpu))) {
        Ok(Ok(t)) => Ok(t),
        Ok(Err(e)) => Err(format!("error: {e}")),
        Err(p) => Err(format!("panic: {}", panic_message(&*p))),
    };
    let r = rms_ref(x, w, &det(x.len(), 99), w.len());
    let n = w.len();
    let fy = format!("(n + 10) u |x r w| = {} u |x r w|", n + 10);
    let fdx = format!("(5 n + 36) u (|r w g| + |x| r^3 sum|g w x| / n) = {} u (...)", 5 * n + 36);
    let fdw = format!("(n + 2 N + 10) u sum|g x r| = {} u sum|g x r|", n + 2 * rows + 10);
    for (k, what) in ["y", "dx", "dw"].iter().enumerate() {
        h.check_ok(&format!("{label}: {what} vs f64"), || {
            let t = run.as_ref().map_err(|e| FerrumError::InternalError { message: e.clone() })?;
            match k {
                0 => rms_compare(&t.0, &r.y, &r.by, &fy),
                1 if dx_rows < rows => {
                    let m = dx_rows * n;
                    let part = t.1.flatten()?.narrow(0, 0, m)?;
                    Ok(format!("{}; {note}", rms_compare(&part, &r.dx[..m], &r.bdx[..m], &fdx)?))
                }
                1 => rms_compare(&t.1, &r.dx, &r.bdx, &fdx),
                _ => rms_compare(&t.2, &r.dw, &r.bdw, &fdw),
            }
        });
    }
}

/// The composed RMSNorm of `ferrum_nn::RMSNorm::forward` (its fallback),
/// written out so it runs on any input, contiguous or not.
fn composed_rms_norm(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let len = w.shape()[0];
    let mean_sq = x.pow(2.0)?.sum_dim(-1, true)?.mul_scalar(1.0 / len as f64)?;
    let inv_rms = mean_sq.add_scalar(RMS_EPS)?.pow(-0.5)?;
    x.mul(&inv_rms)?.mul(w)
}

// ── Multi-tensor AdamW and clip helpers ─────────────────────────────

/// Parameter sizes for the optimizer checks: below, at and across a warp
/// and a 4096-element chunk, and a 1M-element tensor (256 chunks).
const OPT_SIZES: [usize; 6] = [1, 3, 127, 128, 4097, 1 << 20];

/// Uniform values in [-1, 1) from SplitMix64 (`seed` picks the stream).
fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    (0..n)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The gradient of parameter `i` at step `s`.
fn opt_grad(s: usize, i: usize) -> Vec<f32> {
    rnd(OPT_SIZES[i], 7000 + 100 * s as u64 + i as u64)
}

/// Final parameters and moments of an optimizer run, the norms returned
/// by each clip, and the number of multi_adamw launches it made.
struct OptRun {
    p: Vec<Vec<f32>>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    norms: Vec<f64>,
    multi_launches: u64,
}

/// `steps` AdamW steps (lr 3e-3, betas 0.9/0.95, eps 1e-8, weight decay
/// `wd`) on parameters of OPT_SIZES with gradients `grads(step, i)`, with
/// the multi-tensor kernels allowed or not, and `clip` (max norm) through
/// `Adam::clip_grad_norm_` before each step when given.
fn opt_run(
    dev: Device,
    multi: bool,
    wd: f64,
    steps: usize,
    clip: Option<f64>,
    grads: &dyn Fn(usize, usize) -> Vec<f32>,
) -> Result<OptRun> {
    use ferrum::core::gpu as g;
    use ferrum::optim::{AdamConfig, AdamW, Optimizer};
    let params = OPT_SIZES
        .iter()
        .enumerate()
        .map(|(i, &n)| leaf(&rnd(n, 1000 + i as u64), &[n], dev))
        .collect::<Result<Vec<_>>>()?;
    let mut opt = AdamW::new(params.clone(), AdamConfig::new(3e-3).with_betas(0.9, 0.95).with_eps(1e-8).with_weight_decay(wd));
    opt.set_multi_tensor(multi);
    g::reset_op_stats();
    g::set_op_attribution(dev.is_cuda());
    let mut norms = Vec::new();
    let r = (|| -> Result<()> {
        for s in 0..steps {
            for (i, p) in params.iter().enumerate() {
                p.set_grad(Some(Tensor::from_slice(&grads(s, i), [OPT_SIZES[i]], dev)?));
            }
            if let Some(c) = clip {
                norms.push(opt.clip_grad_norm_(c)?);
            }
            opt.step()?;
        }
        Ok(())
    })();
    g::set_op_attribution(false);
    r?;
    let multi_launches =
        g::launch_stats().iter().filter(|(k, _)| k.event == g::GpuEvent::Launch && k.op == "multi_adamw").map(|(_, c)| c.count).sum();
    let st = opt.state();
    let host = |t: &Option<Tensor>| -> Result<Vec<f32>> { t.as_ref().map_or(Ok(Vec::new()), |t| t.to_vec::<f32>()) };
    Ok(OptRun {
        p: params.iter().map(|p| p.to_vec::<f32>()).collect::<Result<_>>()?,
        m: st.m.iter().map(host).collect::<Result<_>>()?,
        v: st.v.iter().map(host).collect::<Result<_>>()?,
        norms,
        multi_launches,
    })
}

/// Compare two runs' parameters and moments bit for bit. With
/// `nan_class`, two NaNs count as equal whatever their payloads (and the
/// payload differences are reported). Returns (values, differing, message).
fn opt_bits(a: &OptRun, b: &OptRun, nan_class: bool) -> (usize, usize, String) {
    let (mut total, mut differ, mut nan, mut payload) = (0usize, 0usize, 0usize, 0usize);
    for (x, y) in [(&a.p, &b.p), (&a.m, &b.m), (&a.v, &b.v)] {
        for (xs, ys) in x.iter().zip(y.iter()) {
            if xs.len() != ys.len() {
                differ += xs.len().max(ys.len());
                continue;
            }
            for (u, w) in xs.iter().zip(ys) {
                total += 1;
                if u.is_nan() && w.is_nan() {
                    nan += 1;
                    if u.to_bits() != w.to_bits() {
                        payload += 1;
                        if !nan_class {
                            differ += 1;
                        }
                    }
                } else if u.to_bits() != w.to_bits() {
                    differ += 1;
                }
            }
        }
    }
    let msg = format!("{total} values (p, m, v), {differ} differ in bits; NaN in both: {nan}, NaN payloads differing: {payload}");
    (total, differ, msg)
}

/// RMSNorm weight values for the checks: 1 + 0.2 * det, in [0.8, 1.2].
fn rms_weight(len: usize) -> Vec<f32> {
    det(len, 5).iter().map(|v| 1.0 + 0.2 * v).collect()
}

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

    // ── Contiguous same-shape binary ops: the flat kernel ───────────
    // add/sub/mul/div are single IEEE operations on both devices, so the
    // GPU must match the CPU bit for bit. Sizes around the float4 width,
    // the block size and an odd million cover the vector body, the
    // scalar tail and the grid-stride loop.
    for n in [1usize, 3, 4, 5, 255, 256, 257, 1023, 4097, 1_000_003] {
        let (x, y) = (det(n, 70), det(n, 71).iter().map(|v| v * 3.0 + 0.25).collect::<Vec<_>>());
        for op in FLAT_OPS {
            h.check_exact(&format!("flat {op} n={n}"), || {
                let (xc, yc) = (Tensor::from_slice(&x, [n], Device::Cpu)?, Tensor::from_slice(&y, [n], Device::Cpu)?);
                Ok((binary(op, &xc, &yc)?, binary(op, &xc.to_device(gpu)?, &yc.to_device(gpu)?)?))
            });
        }
    }
    // Misaligned data: one input or both start one element into a buffer.
    for op in FLAT_OPS {
        let n = 1027usize;
        let (x, y) = (det(n, 72), det(n, 73).iter().map(|v| v * 2.0 - 0.5).collect::<Vec<_>>());
        // The CPU reference is built from the raw values (`src[1..]` of
        // the padded buffer), not from the CPU view, so it does not depend
        // on the CPU's handling of view offsets; the GPU runs on the view.
        let (xs, ys) = (padded(&x), padded(&y));
        let plain = |src: &[f32]| Tensor::from_vec(src[1..].to_vec(), [n], Device::Cpu);
        h.check_exact(&format!("flat {op} misaligned a"), || {
            let (xc, yc) = (plain(&xs)?, Tensor::from_slice(&y, [n], Device::Cpu)?);
            let xg = Tensor::from_slice(&xs, [n + 1], gpu)?.narrow(0, 1, n)?;
            Ok((binary(op, &xc, &yc)?, binary(op, &xg, &yc.to_device(gpu)?)?))
        });
        h.check_exact(&format!("flat {op} misaligned a and b"), || {
            let (xg, yg) = (Tensor::from_slice(&xs, [n + 1], gpu)?.narrow(0, 1, n)?, Tensor::from_slice(&ys, [n + 1], gpu)?.narrow(0, 1, n)?);
            Ok((binary(op, &plain(&xs)?, &plain(&ys)?)?, binary(op, &xg, &yg)?))
        });
    }
    // NaN, infinities, signed zeros and zero divisors, each op over every
    // pair (13 x 13 = 169 elements: float4 body and a scalar tail).
    let special = [
        f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0, -1.0,
        3.5, -2.25, f32::MAX, f32::MIN_POSITIVE, 1e-40, -7.0,
    ];
    let sx: Vec<f32> = special.iter().flat_map(|&v| std::iter::repeat(v).take(special.len())).collect();
    let sy: Vec<f32> = (0..special.len()).flat_map(|_| special.iter().copied()).collect();
    for op in FLAT_OPS {
        h.check_exact(&format!("flat {op} NaN/inf/zero"), || {
            let (xc, yc) = (Tensor::from_slice(&sx, [13, 13], Device::Cpu)?, Tensor::from_slice(&sy, [13, 13], Device::Cpu)?);
            Ok((binary(op, &xc, &yc)?, binary(op, &xc.to_device(gpu)?, &yc.to_device(gpu)?)?))
        });
    }
    // In place (the optimizer path): aligned, misaligned, and x op= x.
    {
        let n = 4097usize;
        let (x, y) = (det(n, 74), det(n, 75));
        type Inplace = fn(&Tensor, &Tensor) -> Result<()>;
        let ops: [(&str, Inplace); 2] = [("add_inplace", |p, o| p.add_inplace(o)), ("sub_inplace", |p, o| p.sub_inplace(o))];
        for (name, f) in ops {
            h.check_exact(&format!("flat {name} n={n}"), || {
                let (p, o) = (Tensor::from_slice(&x, [n], Device::Cpu)?, Tensor::from_slice(&y, [n], Device::Cpu)?);
                let (pg, og) = (p.to_device(gpu)?, o.to_device(gpu)?);
                f(&p, &o)?;
                f(&pg, &og)?;
                Ok((p, pg))
            });
            h.check_exact(&format!("flat {name} misaligned"), || {
                let (p, o) = (offset_by_one(&x, Device::Cpu)?, Tensor::from_slice(&y, [n], Device::Cpu)?);
                let (pg, og) = (offset_by_one(&x, gpu)?, o.to_device(gpu)?);
                f(&p, &o)?;
                f(&pg, &og)?;
                Ok((p, pg))
            });
            h.check_exact(&format!("flat {name} aliased (x op= x)"), || {
                let (p, pg) = (Tensor::from_slice(&x, [n], Device::Cpu)?, Tensor::from_slice(&x, [n], gpu)?);
                f(&p, &p)?;
                f(&pg, &pg)?;
                Ok((p, pg))
            });
        }
        h.check_exact("flat mul aliased inputs (x * x)", || {
            let xc = Tensor::from_slice(&x, [n], Device::Cpu)?;
            let xg = xc.to_device(gpu)?;
            Ok((xc.mul(&xc)?, xg.mul(&xg)?))
        });
    }
    // Gradients through autograd (the backward runs other ops too, so the
    // usual tolerance).
    for op in FLAT_OPS {
        let (out, gx, gy) = (format!("flat {op}: autograd output"), format!("flat {op}: grad x"), format!("flat {op}: grad y"));
        h.group(&[out.as_str(), gx.as_str(), gy.as_str()], || {
            both(gpu, |d| {
                let x = leaf(&det(37 * 29, 76), &[37, 29], d)?;
                let y = leaf(&det(37 * 29, 77).iter().map(|v| v * 2.0 + 2.5).collect::<Vec<_>>(), &[37, 29], d)?;
                let z = forward_backward(|| binary(op, &x, &y))?;
                Ok(vec![z, grad(&x, "x")?, grad(&y, "y")?])
            })
        });
    }
    // Dispatch: same-shape contiguous inputs launch `<op>_flat` (float4
    // when aligned, scalar when not); a broadcast keeps the strided kernel.
    h.check_ok("flat kernel launched for contiguous same-shape ops", || {
        if !gpu.is_cuda() {
            return Ok("self-test: no GPU launches to count".into());
        }
        let x = Tensor::from_slice(&det(1000, 78), [10, 100], gpu)?;
        let y = Tensor::from_slice(&det(1000, 79), [10, 100], gpu)?;
        let mut seen = Vec::new();
        for op in FLAT_OPS {
            let l = launches_of(|| binary(op, &x, &y))?;
            let want = format!("{op}_flat");
            match l.as_slice() {
                [(name, flags, 1)] if *name == want && flags.ends_with("vec4") => seen.push(format!("{name} {flags}")),
                _ => return Err(FerrumError::InternalError { message: format!("{op}: launches {l:?}, want one {want} with vec4") }),
            }
        }
        let l = launches_of(|| x.sub_inplace(&y))?;
        match l.as_slice() {
            [(name, _, 1)] if name == "sub_flat" => seen.push("sub_inplace -> sub_flat".into()),
            _ => return Err(FerrumError::InternalError { message: format!("sub_inplace: launches {l:?}, want one sub_flat") }),
        }
        let xm = offset_by_one(&det(1000, 80), gpu)?;
        let ym = Tensor::from_slice(&det(1000, 81), [1000], gpu)?;
        let l = launches_of(|| xm.add(&ym))?;
        match l.as_slice() {
            [(name, flags, 1)] if name == "add_flat" && flags.ends_with("scalar") => seen.push(format!("misaligned: {name} {flags}")),
            _ => return Err(FerrumError::InternalError { message: format!("misaligned add: launches {l:?}, want one add_flat with scalar") }),
        }
        Ok(seen.join("; "))
    });
    h.check_ok("broadcast and transposed ops stay off the flat kernel", || {
        if !gpu.is_cuda() {
            return Ok("self-test: no GPU launches to count".into());
        }
        let x = Tensor::from_slice(&det(12, 82), [4, 3], gpu)?;
        let bias = Tensor::from_slice(&det(3, 83), [3], gpu)?;
        let sq = Tensor::from_slice(&det(16, 84), [4, 4], gpu)?;
        let sq2 = Tensor::from_slice(&det(16, 85), [4, 4], gpu)?;
        let cases: [(&str, Box<dyn Fn() -> Result<Tensor>>, &str); 3] = [
            ("[4,3] mul [3]", Box::new(|| x.mul(&bias)), "mul_row"),
            ("[3,4] t() sub [3,4]", Box::new(|| x.t()?.sub(&x.t()?.contiguous()?)), "sub_nd"),
            ("[4,4] add_inplace [4,4] t()", Box::new(|| sq.add_inplace(&sq2.t()?).map(|_| sq.clone())), "add_nd"),
        ];
        let mut seen = Vec::new();
        for (what, f, want) in cases {
            let l = launches_of(&*f)?;
            let path = l.iter().filter(|(n, _, _)| n == want).map(|c| c.2).sum::<u64>();
            let flat = l.iter().filter(|(n, _, _)| n.ends_with("_flat")).map(|c| c.2).sum::<u64>();
            if path != 1 || flat != 0 {
                return Err(FerrumError::InternalError { message: format!("{what}: launches {l:?}, want one {want} and no _flat") });
            }
            seen.push(format!("{what} -> {want}"));
        }
        Ok(seen.join("; "))
    });

    // ── Broadcast and strided binary ops (row, column, general kernels) ──
    // Every reference comes from the raw values (`bcast_ref`), not from a
    // CPU tensor or view. Each check compares `a OP b` and `b OP a` (the
    // broadcast operand on either side), bit for bit.
    {
        let up = |v: &[f32], sh: &[usize]| Tensor::from_slice(v, sh.to_vec(), gpu);
        // Both orders of `x OP y`, concatenated: [x OP y, y OP x].
        let pair = |op: &str, x: &Tensor, xv: &[f32], xs: &[usize], y: &Tensor, yv: &[f32], ys: &[usize]| -> Result<(Tensor, Tensor)> {
            let (mut r1, s1) = bcast_ref(op, xv, xs, yv, ys);
            let (r2, _) = bcast_ref(op, yv, ys, xv, xs);
            r1.extend(r2);
            let n = r1.len();
            let g = Tensor::cat(&[&binary(op, x, y)?.reshape([n / 2])?, &binary(op, y, x)?.reshape([n / 2])?], 0)?;
            let _ = s1;
            Ok((Tensor::from_vec(r1, [n], Device::Cpu)?, g))
        };
        let n_rows = 37usize;
        for d in [1usize, 3, 5, 33, 127, 128] {
            let full = det(n_rows * d, 100).iter().map(|v| v * 3.0).collect::<Vec<_>>();
            let row = det(d, 101).iter().map(|v| v * 2.0 + 0.5).collect::<Vec<_>>();
            let col = det(n_rows, 102).iter().map(|v| v * 2.0 - 0.25).collect::<Vec<_>>();
            for op in FLAT_OPS {
                h.check_exact(&format!("bcast [N,D] {op} [D] D={d} (both orders)"), || {
                    pair(op, &up(&full, &[n_rows, d])?, &full, &[n_rows, d], &up(&row, &[d])?, &row, &[d])
                });
                h.check_exact(&format!("bcast [N,D] {op} [N,1] D={d} (both orders)"), || {
                    pair(op, &up(&full, &[n_rows, d])?, &full, &[n_rows, d], &up(&col, &[n_rows, 1])?, &col, &[n_rows, 1])
                });
            }
        }
        // Outer: [N,1] op [1,D] (both operands broadcast).
        for d in [5usize, 32] {
            let col = det(11, 103);
            let row = det(d, 104).iter().map(|v| v + 1.5).collect::<Vec<_>>();
            for op in FLAT_OPS {
                h.check_exact(&format!("bcast [N,1] {op} [1,D] D={d} (both orders)"), || {
                    pair(op, &up(&col, &[11, 1])?, &col, &[11, 1], &up(&row, &[1, d])?, &row, &[1, d])
                });
            }
        }
        // Attention mask: [B,H,T,T] + [1,1,T,T].
        for (t, op) in [(16usize, "add"), (33, "add"), (16, "sub")] {
            let (b, hh) = (3usize, 2usize);
            let x = det(b * hh * t * t, 105).iter().map(|v| v * 4.0).collect::<Vec<_>>();
            let mut m = vec![0.0f32; t * t];
            for i in 0..t {
                for j in i + 1..t {
                    m[i * t + j] = f32::NEG_INFINITY;
                }
            }
            h.check_exact(&format!("bcast mask [3,2,{t},{t}] {op} [1,1,{t},{t}] (both orders)"), || {
                pair(op, &up(&x, &[b, hh, t, t])?, &x, &[b, hh, t, t], &up(&m, &[1, 1, t, t])?, &m, &[1, 1, t, t])
            });
        }
        // [B,H,T,Dh] * [1,1,T,Dh] with a contiguous, transposed (stored
        // [B,H,Dh,T]) and heads/time swapped (stored [B,T,H,Dh]); and both
        // operands strided.
        {
            let (b, hh, t, dh) = (3usize, 2usize, 16usize, 8usize);
            let dims = [b, hh, t, dh];
            let raw = det(b * hh * t * dh, 106);
            let rope = det(t * dh, 107);
            let ropev = |d: Device| Tensor::from_slice(&rope, [1, 1, t, dh], d);
            h.check_exact("bcast [B,H,T,Dh] * [1,1,T,Dh], a contiguous (both orders)", || {
                pair("mul", &up(&raw, &dims)?, &raw, &dims, &ropev(gpu)?, &rope, &[1, 1, t, dh])
            });
            let tr = permuted_values(&raw, dims, [0, 1, 3, 2]);
            h.check_exact("bcast [B,H,T,Dh] * [1,1,T,Dh], a transposed (both orders)", || {
                let a = up(&raw, &[b, hh, dh, t])?.transpose(2, 3)?;
                pair("mul", &a, &tr, &dims, &ropev(gpu)?, &rope, &[1, 1, t, dh])
            });
            let sw = permuted_values(&raw, dims, [0, 2, 1, 3]);
            h.check_exact("bcast [B,H,T,Dh] * [1,1,T,Dh], a heads/time swapped (both orders)", || {
                let a = up(&raw, &[b, t, hh, dh])?.transpose(1, 2)?;
                pair("mul", &a, &sw, &dims, &ropev(gpu)?, &rope, &[1, 1, t, dh])
            });
            h.check_exact("strided x strided [B,H,T,Dh] mul and div (both orders)", || {
                let a = up(&raw, &[b, hh, dh, t])?.transpose(2, 3)?;
                let c = up(&raw, &[b, t, hh, dh])?.transpose(1, 2)?.add_scalar(2.0)?;
                let cv = sw.iter().map(|v| v + 2.0).collect::<Vec<_>>();
                let (m, mg) = pair("mul", &a, &tr, &dims, &c, &cv, &dims)?;
                let (q, qg) = pair("div", &a, &tr, &dims, &c, &cv, &dims)?;
                Ok((Tensor::cat(&[&m, &q], 0)?, Tensor::cat(&[&mg, &qg], 0)?))
            });
        }
        // A size-1 dimension in the middle.
        {
            let x = det(6 * 7, 108);
            let r = det(7, 109).iter().map(|v| v + 2.0).collect::<Vec<_>>();
            let c = det(6, 110).iter().map(|v| v - 2.0).collect::<Vec<_>>();
            h.check_exact("bcast [6,1,7] sub [1,1,7] (both orders)", || {
                pair("sub", &up(&x, &[6, 1, 7])?, &x, &[6, 1, 7], &up(&r, &[1, 1, 7])?, &r, &[1, 1, 7])
            });
            h.check_exact("bcast [6,1,7] div [6,1,1] (both orders)", || {
                pair("div", &up(&x, &[6, 1, 7])?, &x, &[6, 1, 7], &up(&c, &[6, 1, 1])?, &c, &[6, 1, 1])
            });
        }
        // Misaligned base pointers (views one element into a buffer).
        {
            let (nr, d) = (9usize, 32usize);
            let x = det(nr * d, 111);
            let r = det(d, 112).iter().map(|v| v + 1.25).collect::<Vec<_>>();
            let c = det(nr, 113).iter().map(|v| v - 1.25).collect::<Vec<_>>();
            let shifted = |v: &[f32], sh: &[usize]| -> Result<Tensor> { offset_by_one(v, gpu)?.reshape(sh.to_vec()) };
            h.check_exact("bcast misaligned [N,D] sub [D] (both orders)", || {
                pair("sub", &shifted(&x, &[nr, d])?, &x, &[nr, d], &up(&r, &[d])?, &r, &[d])
            });
            h.check_exact("bcast [N,D] div misaligned [D] (both orders)", || {
                pair("div", &up(&x, &[nr, d])?, &x, &[nr, d], &shifted(&r, &[d])?, &r, &[d])
            });
            h.check_exact("bcast misaligned [N,D] sub [N,1] (both orders)", || {
                pair("sub", &shifted(&x, &[nr, d])?, &x, &[nr, d], &up(&c, &[nr, 1])?, &c, &[nr, 1])
            });
        }
        // NaN, infinities, signed zeros and zero divisors through a row
        // broadcast: [13,13] op [13].
        {
            let sp = [
                f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0, -1.0,
                3.5, -2.25, f32::MAX, f32::MIN_POSITIVE, 1e-40, -7.0,
            ];
            let full: Vec<f32> = sp.iter().flat_map(|&v| std::iter::repeat(v).take(13)).collect();
            for op in FLAT_OPS {
                h.check_exact(&format!("bcast {op} NaN/inf/zero [13,13] with [13] (both orders)"), || {
                    pair(op, &up(&full, &[13, 13])?, &full, &[13, 13], &up(&sp, &[13])?, &sp, &[13])
                });
            }
        }
        // Gradients through a broadcast (the backward reduces over rows).
        for op in FLAT_OPS {
            let (o, gx, gv) = (format!("bcast {op}: autograd output"), format!("bcast {op}: grad x [9,12]"), format!("bcast {op}: grad v [12]"));
            h.group(&[o.as_str(), gx.as_str(), gv.as_str()], || {
                both(gpu, |d| {
                    let x = leaf(&det(9 * 12, 114), &[9, 12], d)?;
                    let v = leaf(&det(12, 115).iter().map(|v| v * 2.0 + 2.5).collect::<Vec<_>>(), &[12], d)?;
                    let z = forward_backward(|| binary(op, &x, &v))?;
                    Ok(vec![z, grad(&x, "x")?, grad(&v, "v")?])
                })
            });
        }
        // Which kernel ran: names (and flags) from the launch attribution.
        h.check_ok("broadcast kernels: launch names prove the path", || {
            if !gpu.is_cuda() {
                return Ok("self-test: no GPU launches to count".into());
            }
            let one = |what: &str, f: &dyn Fn() -> Result<Tensor>, want: &str, flags: &[&str]| -> Result<String> {
                let l = launches_of(f)?;
                match l.as_slice() {
                    [(name, fl, 1)] if name == want && flags.iter().all(|x| fl.contains(x)) => Ok(format!("{what} -> {name} [{fl}]")),
                    _ => Err(FerrumError::InternalError { message: format!("{what}: launches {l:?}, want one {want} with {flags:?}") }),
                }
            };
            let x128 = up(&det(37 * 128, 120), &[37, 128])?;
            let r128 = up(&det(128, 121), &[128])?;
            let c37 = up(&det(37, 122), &[37, 1])?;
            let x5 = up(&det(37 * 5, 123), &[37, 5])?;
            let r5 = up(&det(5, 124), &[5])?;
            let mask = up(&det(16 * 16, 125), &[1, 1, 16, 16])?;
            let s4 = up(&det(3 * 2 * 16 * 16, 126), &[3, 2, 16, 16])?;
            let rope = up(&det(16 * 8, 127), &[1, 1, 16, 8])?;
            let tr = up(&det(3 * 2 * 16 * 8, 128), &[3, 2, 8, 16])?.transpose(2, 3)?;
            let sw = up(&det(3 * 2 * 16 * 8, 129), &[3, 16, 2, 8])?.transpose(1, 2)?;
            let colv = up(&det(11, 130), &[11, 1])?;
            let rowv = up(&det(5, 131), &[1, 5])?;
            let mut seen = Vec::new();
            seen.push(one("[37,128] + [128]", &|| x128.add(&r128), "add_row", &["row,vec4", "u32"])?);
            seen.push(one("[5] - [37,5]", &|| r5.sub(&x5), "sub_row", &["row,scalar"])?);
            seen.push(one("[37,128] * [37,1]", &|| x128.mul(&c37), "mul_col", &["col,vec4"])?);
            seen.push(one("[37,1] / [37,128]", &|| c37.div(&x128), "div_col", &["col,vec4"])?);
            seen.push(one("mask [3,2,16,16] + [1,1,16,16]", &|| s4.add(&mask), "add_row", &["row,vec4,[6,256]"])?);
            seen.push(one("transposed a * [1,1,T,Dh]", &|| tr.mul(&rope), "mul_nd", &["nd3"])?);
            seen.push(one("heads-swapped a * [1,1,T,Dh]", &|| sw.mul(&rope), "mul_nd", &["nd4"])?);
            seen.push(one("[11,1] / [1,5]", &|| colv.div(&rowv), "div_nd", &["nd2"])?);
            Ok(seen.join("; "))
        });
        h.check_ok("broadcast kernels: same-shape stays flat, nothing uses the old kernel", || {
            if !gpu.is_cuda() {
                return Ok("self-test: no GPU launches to count".into());
            }
            let x = up(&det(64, 132), &[8, 8])?;
            let l = launches_of(|| x.add(&x))?;
            if !matches!(l.as_slice(), [(n, _, 1)] if n == "add_flat") {
                return Err(FerrumError::InternalError { message: format!("same-shape add: {l:?}") });
            }
            let v = up(&det(8, 133), &[8])?;
            let all = launches_of(|| -> Result<()> {
                for op in FLAT_OPS {
                    binary(op, &x, &v)?;
                    binary(op, &v, &x)?;
                    binary(op, &x.t()?, &x)?;
                }
                Ok(())
            })?;
            let old: Vec<_> = all.iter().filter(|(n, _, _)| FLAT_OPS.contains(&n.as_str())).collect();
            if !old.is_empty() {
                return Err(FerrumError::InternalError { message: format!("old strided kernel used: {old:?}") });
            }
            Ok(format!("add_flat; {} broadcast/strided launches, none on strided_binary_kernel", all.iter().map(|c| c.2).sum::<u64>()))
        });

        // Kernels no check above reaches: the general kernel at rank 1, 5
        // and 6, and every _u64 variant (forced by the test hook on small
        // tensors). Bit-exact against raw-value references, both orders.
        {
            // Rank 1: [1000] op [1] (a scalar broadcast; no row/column form).
            let x1 = det(1000, 140).iter().map(|v| v * 3.0).collect::<Vec<_>>();
            let s1 = [1.75f32];
            // Rank 5 and 6: every axis reversed against a contiguous operand,
            // so no two dimensions merge.
            let st5 = [2usize, 3, 4, 5, 6];
            let st6 = [2usize, 3, 2, 3, 2, 3];
            let raw5 = det(st5.iter().product(), 141);
            let raw6 = det(st6.iter().product(), 142);
            let (l5, l6): (Vec<usize>, Vec<usize>) = (st5.iter().rev().copied().collect(), st6.iter().rev().copied().collect());
            let (v5, v6) = (reversed_values(&raw5, &st5), reversed_values(&raw6, &st6));
            let c5 = det(raw5.len(), 143).iter().map(|v| v + 2.5).collect::<Vec<_>>();
            let c6 = det(raw6.len(), 144).iter().map(|v| v - 2.5).collect::<Vec<_>>();
            // Rank 2 to 4 general shapes and the row/column kernels, reused
            // under the u64 hook.
            let col11 = det(11, 145);
            let row5 = det(5, 146).iter().map(|v| v + 1.5).collect::<Vec<_>>();
            let (b, hh, t, dh) = (3usize, 2usize, 16usize, 8usize);
            let d4 = [b, hh, t, dh];
            let raw4 = det(b * hh * t * dh, 147);
            let rope = det(t * dh, 148).iter().map(|v| v + 2.0).collect::<Vec<_>>();
            let tr4 = permuted_values(&raw4, d4, [0, 1, 3, 2]);
            let sw4 = permuted_values(&raw4, d4, [0, 2, 1, 3]);
            let full = det(37 * 128, 149);
            let rowv = det(128, 150).iter().map(|v| v + 1.25).collect::<Vec<_>>();
            let colv = det(37, 151).iter().map(|v| v - 1.25).collect::<Vec<_>>();

            type Case<'a> = (&'a str, &'a str, Box<dyn Fn() -> Result<(Tensor, Tensor)> + 'a>, Box<dyn Fn() -> Result<Tensor> + 'a>, &'a str);
            let cases: Vec<Case> = vec![
                ("rank 1: [1000] sub [1]", "sub_nd", Box::new(|| pair("sub", &up(&x1, &[1000])?, &x1, &[1000], &up(&s1, &[1])?, &s1, &[1])),
                    Box::new(|| up(&x1, &[1000])?.sub(&up(&s1, &[1])?)), "nd1"),
                ("rank 2: [11,1] div [1,5]", "div_nd", Box::new(|| pair("div", &up(&col11, &[11, 1])?, &col11, &[11, 1], &up(&row5, &[1, 5])?, &row5, &[1, 5])),
                    Box::new(|| up(&col11, &[11, 1])?.div(&up(&row5, &[1, 5])?)), "nd2"),
                ("rank 3: transposed [B,H,T,Dh] mul [1,1,T,Dh]", "mul_nd", Box::new(|| pair("mul", &up(&raw4, &[b, hh, dh, t])?.transpose(2, 3)?, &tr4, &d4, &up(&rope, &[1, 1, t, dh])?, &rope, &[1, 1, t, dh])),
                    Box::new(|| up(&raw4, &[b, hh, dh, t])?.transpose(2, 3)?.mul(&up(&rope, &[1, 1, t, dh])?)), "nd3"),
                ("rank 4: heads/time swapped [B,H,T,Dh] sub [1,1,T,Dh]", "sub_nd", Box::new(|| pair("sub", &up(&raw4, &[b, t, hh, dh])?.transpose(1, 2)?, &sw4, &d4, &up(&rope, &[1, 1, t, dh])?, &rope, &[1, 1, t, dh])),
                    Box::new(|| up(&raw4, &[b, t, hh, dh])?.transpose(1, 2)?.sub(&up(&rope, &[1, 1, t, dh])?)), "nd4"),
                ("rank 5: axes reversed [6,5,4,3,2] div contiguous", "div_nd", Box::new(|| pair("div", &reverse_axes(&up(&raw5, &st5)?)?, &v5, &l5, &up(&c5, &l5)?, &c5, &l5)),
                    Box::new(|| reverse_axes(&up(&raw5, &st5)?)?.div(&up(&c5, &l5)?)), "nd5"),
                ("rank 6: axes reversed [3,2,3,2,3,2] sub contiguous", "sub_nd", Box::new(|| pair("sub", &reverse_axes(&up(&raw6, &st6)?)?, &v6, &l6, &up(&c6, &l6)?, &c6, &l6)),
                    Box::new(|| reverse_axes(&up(&raw6, &st6)?)?.sub(&up(&c6, &l6)?)), "nd6"),
                ("row: [37,128] div [128]", "div_row", Box::new(|| pair("div", &up(&full, &[37, 128])?, &full, &[37, 128], &up(&rowv, &[128])?, &rowv, &[128])),
                    Box::new(|| up(&full, &[37, 128])?.div(&up(&rowv, &[128])?)), "row,vec4"),
                ("col: [37,128] sub [37,1]", "sub_col", Box::new(|| pair("sub", &up(&full, &[37, 128])?, &full, &[37, 128], &up(&colv, &[37, 1])?, &colv, &[37, 1])),
                    Box::new(|| up(&full, &[37, 128])?.sub(&up(&colv, &[37, 1])?)), "col,vec4"),
            ];
            for (what, _, f, _, tag) in &cases {
                if tag.starts_with("nd1") || tag.starts_with("nd5") || tag.starts_with("nd6") {
                    h.check_exact(&format!("bcast general kernel {what} (both orders)"), || f());
                }
            }
            for (what, _, f, _, _) in &cases {
                h.check_exact(&format!("bcast u64 kernel (forced) {what} (both orders)"), || {
                    let _u64 = ForceU64::on();
                    f()
                });
            }
            h.check_ok("bcast kernel coverage: launch names (u32 rank 1/5/6, every u64 kernel)", || {
                if !gpu.is_cuda() {
                    return Ok("self-test: no GPU launches to count".into());
                }
                let mut seen = Vec::new();
                for (wide, list) in [(false, &cases[..]), (true, &cases[..])] {
                    for (what, want, _, single, tag) in list {
                        if !wide && !(tag.starts_with("nd1") || tag.starts_with("nd5") || tag.starts_with("nd6")) {
                            continue;
                        }
                        let width = if wide { "u64" } else { "u32" };
                        let l = {
                            let _g = wide.then(ForceU64::on);
                            launches_of(|| single())?
                        };
                        match l.as_slice() {
                            [(name, fl, 1)] if name == want && fl.contains(tag) && fl.ends_with(width) => {
                                seen.push(format!("{what} -> {name} [{fl}]"))
                            }
                            _ => {
                                return Err(FerrumError::InternalError {
                                    message: format!("{what} ({width}): launches {l:?}, want one {want} with {tag} and {width}"),
                                })
                            }
                        }
                    }
                }
                Ok(seen.join("; "))
            });
        }
    }

    // ── Matmul on transposed / strided views (cuBLAS flags, no copy) ──
    // References: f64 products of the logical values taken from the raw
    // buffers (`gemm_operand`), never from a CPU view. Tolerance per
    // element: |err| <= 2 k u sum_p |a_ip b_pj| (u = 2^-24).
    {
        let tn = |t: bool| if t { "T" } else { "N" };
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            for (m, k, n) in [(1usize, 3usize, 5usize), (33, 1, 127), (5, 344, 3), (127, 33, 344)] {
                h.check_ok(&format!("matmul {}{} [{m},{k}]@[{k},{n}]", tn(ta), tn(tb)), || {
                    let (a, av) = gemm_operand(0, m, k, ta, 0, 0, 200 + m as u32, gpu)?;
                    let (b, bv) = gemm_operand(0, k, n, tb, 0, 0, 300 + n as u32, gpu)?;
                    let (r, mag) = gemm_ref(&av, &bv, m, k, n);
                    tol_compare(&a.matmul(&b)?, &r, &gemm_bound(&mag, k))
                });
            }
            let (m, k, n) = (33usize, 127usize, 5usize);
            h.check_ok(&format!("matmul {}{} [{m},{k}]@[{k},{n}], column-sliced (ld > cols), view offset", tn(ta), tn(tb)), || {
                let (a, av) = gemm_operand(0, m, k, ta, 3, 1, 210, gpu)?;
                let (b, bv) = gemm_operand(0, k, n, tb, 5, 2, 310, gpu)?;
                let (r, mag) = gemm_ref(&av, &bv, m, k, n);
                tol_compare(&a.matmul(&b)?, &r, &gemm_bound(&mag, k))
            });
        }
        // Batched: per-matrix references.
        let batched_ref = |av: &[f32], bv: &[f32], pairs: &[(usize, usize)], m: usize, k: usize, n: usize| {
            let (mut r, mut mag) = (Vec::new(), Vec::new());
            for &(ia, ib) in pairs {
                let (x, y) = gemm_ref(&av[ia * m * k..(ia + 1) * m * k], &bv[ib * k * n..(ib + 1) * k * n], m, k, n);
                r.extend(x);
                mag.extend(gemm_bound(&y, k));
            }
            (r, mag)
        };
        h.check_ok("bmm TN [3,33,5]@[3,5,127]", || {
            let (a, av) = gemm_operand(3, 33, 5, true, 0, 0, 220, gpu)?;
            let (b, bv) = gemm_operand(3, 5, 127, false, 0, 0, 320, gpu)?;
            let (r, bd) = batched_ref(&av, &bv, &[(0, 0), (1, 1), (2, 2)], 33, 5, 127);
            tol_compare(&a.matmul(&b)?, &r, &bd)
        });
        h.check_ok("bmm NT [3,5,344]@[3,344,3], column-sliced, view offset", || {
            let (a, av) = gemm_operand(3, 5, 344, false, 2, 1, 221, gpu)?;
            let (b, bv) = gemm_operand(3, 344, 3, true, 4, 3, 321, gpu)?;
            let (r, bd) = batched_ref(&av, &bv, &[(0, 0), (1, 1), (2, 2)], 5, 344, 3);
            tol_compare(&a.matmul(&b)?, &r, &bd)
        });
        h.check_ok("bmm broadcast batch [2,1,5,33]ᵀ-view @ [3,33,3] -> [2,3,5,3]", || {
            let (a, av) = gemm_operand(2, 5, 33, true, 0, 0, 222, gpu)?;
            let (b, bv) = gemm_operand(3, 33, 3, false, 0, 0, 322, gpu)?;
            let a = a.unsqueeze(1)?;
            let pairs: Vec<(usize, usize)> = (0..2).flat_map(|i| (0..3).map(move |j| (i, j))).collect();
            let (r, bd) = batched_ref(&av, &bv, &pairs, 5, 33, 3);
            tol_compare(&a.matmul(&b)?, &r, &bd)
        });
        // Attention layouts: [B,H,T,D] views of [B,T,H,D] buffers (two
        // batch dimensions that do not merge).
        let (bb, tt, hh, dd) = (2usize, 16usize, 3usize, 8usize);
        let bthd = |seed: u32| -> Result<(Tensor, Vec<f32>)> {
            let raw = det(bb * tt * hh * dd, seed);
            let v = Tensor::from_slice(&raw, [bb, tt, hh, dd], gpu)?.transpose(1, 2)?;
            // Logical [B,H,T,D] values, matrix (b,h) after matrix.
            let mut l = Vec::with_capacity(raw.len());
            for b in 0..bb {
                for hd in 0..hh {
                    for t in 0..tt {
                        for d in 0..dd {
                            l.push(raw[((b * tt + t) * hh + hd) * dd + d]);
                        }
                    }
                }
            }
            Ok((v, l))
        };
        let transpose_each = |v: &[f32], nb: usize, r: usize, c: usize| -> Vec<f32> {
            let mut o = Vec::with_capacity(v.len());
            for t in 0..nb {
                for j in 0..c {
                    for i in 0..r {
                        o.push(v[t * r * c + i * c + j]);
                    }
                }
            }
            o
        };
        let same: Vec<(usize, usize)> = (0..bb * hh).map(|i| (i, i)).collect();
        h.check_ok("bmm attention q @ kᵀ, q and k [B,H,T,D] views of [B,T,H,D]", || {
            let (q, qv) = bthd(230)?;
            let (k, kv) = bthd(231)?;
            let (r, bd) = batched_ref(&qv, &transpose_each(&kv, bb * hh, tt, dd), &same, tt, dd, tt);
            tol_compare(&q.matmul(&k.transpose(-1, -2)?)?, &r, &bd)
        });
        h.check_ok("bmm attention p @ v, v a [B,H,T,D] view of [B,T,H,D]", || {
            let pv = det(bb * hh * tt * tt, 232);
            let p = Tensor::from_slice(&pv, [bb, hh, tt, tt], gpu)?;
            let (v, vv) = bthd(233)?;
            let (r, bd) = batched_ref(&pv, &vv, &same, tt, tt, dd);
            tol_compare(&p.matmul(&v)?, &r, &bd)
        });
        h.check_ok("bmm RoPE-style [B,H,T,D] view @ [D,D]", || {
            let (x, xv) = bthd(234)?;
            let rv = det(dd * dd, 235);
            let rot = Tensor::from_slice(&rv, [dd, dd], gpu)?;
            let pairs: Vec<(usize, usize)> = (0..bb * hh).map(|i| (i, 0)).collect();
            let (r, bd) = batched_ref(&xv, &rv, &pairs, tt, dd, dd);
            tol_compare(&x.matmul(&rot)?, &r, &bd)
        });

        // Linear layer as ferrum_nn::Linear computes it: y = x @ W + b with
        // W [in, out]; backward dx = G Wᵀ (NT), dW = xᵀ G (TN), db = sum G.
        {
            let (nr, fin, fout) = (33usize, 127usize, 344usize);
            let (xv, wv, bv) = (det(nr * fin, 240), det(fin * fout, 241), det(fout, 242));
            let gv = det(nr * fout, 99); // weighted_sum's upstream gradient
            let grads = || -> Result<(Tensor, Tensor, Tensor)> {
                let x = leaf(&xv, &[nr, fin], gpu)?;
                let w = leaf(&wv, &[fin, fout], gpu)?;
                let b = leaf(&bv, &[fout], gpu)?;
                forward_backward(|| x.matmul(&w)?.add(&b))?;
                Ok((grad(&x, "x")?, grad(&w, "W")?, grad(&b, "b")?))
            };
            let wt = transpose_each(&wv, 1, fin, fout);
            let xt = transpose_each(&xv, 1, nr, fin);
            h.check_ok("linear grad dx = G Wᵀ [33,344]@[344,127]", || {
                let (r, mag) = gemm_ref(&gv, &wt, nr, fout, fin);
                tol_compare(&grads()?.0, &r, &gemm_bound(&mag, fout))
            });
            h.check_ok("linear grad dW = xᵀ G [127,33]@[33,344]", || {
                let (r, mag) = gemm_ref(&xt, &gv, fin, nr, fout);
                tol_compare(&grads()?.1, &r, &gemm_bound(&mag, nr))
            });
            h.check_ok("linear grad db = column sums of G", || {
                let ones = vec![1f32; nr];
                let (r, mag) = gemm_ref(&ones, &gv, 1, nr, fout);
                tol_compare(&grads()?.2, &r, &gemm_bound(&mag, nr))
            });
        }

        // Attention gradients: q, k, v leaves [B,T,H,D], used as [B,H,T,D]
        // views; out = softmax(s q kᵀ + causal mask) v. f64 reference by
        // hand. Tolerance (chained products and softmax): normwise,
        // max |err| <= 1e-4 max |ref| per gradient.
        {
            let sc = 1.0 / (dd as f64).sqrt();
            let raws = [det(bb * tt * hh * dd, 250), det(bb * tt * hh * dd, 251), det(bb * tt * hh * dd, 252)];
            let idx = |b: usize, t: usize, hd: usize, d: usize| ((b * tt + t) * hh + hd) * dd + d;
            // Upstream gradient: weighted_sum over out [B,H,T,D].
            let g = det(bb * hh * tt * dd, 99);
            let gi = |b: usize, hd: usize, t: usize, d: usize| ((b * hh + hd) * tt + t) * dd + d;
            let (mut dq, mut dk, mut dv) = (vec![0f64; raws[0].len()], vec![0f64; raws[0].len()], vec![0f64; raws[0].len()]);
            for b in 0..bb {
                for hd in 0..hh {
                    let q = |t: usize, d: usize| raws[0][idx(b, t, hd, d)] as f64;
                    let k = |t: usize, d: usize| raws[1][idx(b, t, hd, d)] as f64;
                    let v = |t: usize, d: usize| raws[2][idx(b, t, hd, d)] as f64;
                    let mut p = vec![0f64; tt * tt];
                    for i in 0..tt {
                        let s: Vec<f64> = (0..=i).map(|j| sc * (0..dd).map(|d| q(i, d) * k(j, d)).sum::<f64>()).collect();
                        let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let z: f64 = s.iter().map(|x| (x - mx).exp()).sum();
                        for j in 0..=i {
                            p[i * tt + j] = (s[j] - mx).exp() / z;
                        }
                    }
                    let gg = |t: usize, d: usize| g[gi(b, hd, t, d)] as f64;
                    // dV = Pᵀ G; dP = G Vᵀ; dS = P (dP - rowsum(dP P)).
                    for j in 0..tt {
                        for d in 0..dd {
                            dv[idx(b, j, hd, d)] = (0..tt).map(|i| p[i * tt + j] * gg(i, d)).sum();
                        }
                    }
                    let mut ds = vec![0f64; tt * tt];
                    for i in 0..tt {
                        let dp: Vec<f64> = (0..tt).map(|j| (0..dd).map(|d| gg(i, d) * v(j, d)).sum()).collect();
                        let rs: f64 = (0..tt).map(|j| dp[j] * p[i * tt + j]).sum();
                        for j in 0..tt {
                            ds[i * tt + j] = p[i * tt + j] * (dp[j] - rs);
                        }
                    }
                    for i in 0..tt {
                        for d in 0..dd {
                            dq[idx(b, i, hd, d)] = sc * (0..tt).map(|j| ds[i * tt + j] * k(j, d)).sum::<f64>();
                            dk[idx(b, i, hd, d)] = sc * (0..tt).map(|j| ds[j * tt + i] * q(j, d)).sum::<f64>();
                        }
                    }
                }
            }
            let mut mask = vec![0f32; tt * tt];
            for i in 0..tt {
                for j in i + 1..tt {
                    mask[i * tt + j] = f32::NEG_INFINITY;
                }
            }
            let run = || -> Result<Vec<Tensor>> {
                let l: Vec<Tensor> = raws.iter().map(|r| leaf(r, &[bb, tt, hh, dd], gpu)).collect::<Result<_>>()?;
                let m = Tensor::from_slice(&mask, [tt, tt], gpu)?;
                forward_backward(|| {
                    let (q, k, v) = (l[0].transpose(1, 2)?, l[1].transpose(1, 2)?, l[2].transpose(1, 2)?);
                    let s = q.matmul(&k.transpose(-1, -2)?)?.mul_scalar(sc)?.add(&m)?;
                    ferrum_nn::softmax(&s, -1)?.matmul(&v)
                })?;
                l.iter().zip(["q", "k", "v"]).map(|(t, n)| grad(t, n)).collect()
            };
            for (i, (name, r)) in [("dq", &dq), ("dk", &dk), ("dv", &dv)].into_iter().enumerate() {
                h.check_ok(&format!("attention grad {name} [B,T,H,D] (q, k, v used as [B,H,T,D] views)"), || {
                    let scale = r.iter().fold(0f64, |m, x| m.max(x.abs()));
                    tol_compare(&run()?[i], r, &vec![1e-4 * scale; r.len()])
                });
            }
        }

        // Which path ran: no copy_strided, and the cuBLAS flags.
        h.check_ok("matmul views: no copy_strided, cuBLAS transpose flags in the labels", || {
            if !gpu.is_cuda() {
                return Ok("self-test: no GPU launches to count".into());
            }
            let one = |what: &str, f: &dyn Fn() -> Result<Tensor>, want: &[(&str, &str, u64)]| -> Result<String> {
                let ev = gpu_events_of(f)?;
                let copies: u64 = ev.iter().filter(|e| e.1 == "copy_strided").map(|e| e.3).sum();
                let gemms: Vec<_> = ev.iter().filter(|e| e.0 == "Cublas").collect();
                let ok = copies == 0
                    && gemms.len() == want.len()
                    && want.iter().all(|(op, fl, c)| gemms.iter().any(|g| g.1 == *op && g.2.starts_with(fl) && g.3 == *c));
                if ok {
                    Ok(format!("{what} -> {}", gemms.iter().map(|g| format!("{}x{} [{}]", g.3, g.1, g.2)).collect::<Vec<_>>().join(" + ")))
                } else {
                    Err(FerrumError::InternalError { message: format!("{what}: copy_strided {copies}, events {ev:?}, want {want:?}") })
                }
            };
            let op = |nb, r, c, t, pad, ro, seed| gemm_operand(nb, r, c, t, pad, ro, seed, gpu).map(|x| x.0);
            let (a_n, a_t) = (op(0, 5, 33, false, 0, 0, 260)?, op(0, 5, 33, true, 0, 0, 261)?);
            let (b_n, b_t) = (op(0, 33, 7, false, 0, 0, 262)?, op(0, 33, 7, true, 0, 0, 263)?);
            let a_s = op(0, 5, 33, false, 3, 1, 264)?;
            let a3 = op(3, 5, 33, true, 0, 0, 265)?;
            let b3 = op(3, 33, 7, false, 2, 1, 266)?;
            let (q, _) = bthd(267)?;
            let (k, _) = bthd(268)?;
            let rot = Tensor::from_slice(&det(dd * dd, 269), [dd, dd], gpu)?;
            let mut seen = Vec::new();
            seen.push(one("NN", &|| a_n.matmul(&b_n), &[("gemm", "NN,lda=33,ldb=7", 1)])?);
            seen.push(one("NT", &|| a_n.matmul(&b_t), &[("gemm", "NT,lda=33,ldb=33", 1)])?);
            seen.push(one("TN", &|| a_t.matmul(&b_n), &[("gemm", "TN,lda=5,ldb=7", 1)])?);
            seen.push(one("TT", &|| a_t.matmul(&b_t), &[("gemm", "TT,lda=5,ldb=33", 1)])?);
            seen.push(one("column-sliced a", &|| a_s.matmul(&b_n), &[("gemm", "NN,lda=36,ldb=7", 1)])?);
            seen.push(one("bmm Tᵀ-view @ sliced", &|| a3.matmul(&b3), &[("gemm_batched", "TN,lda=5,ldb=9,bs=165/306/35", 1)])?);
            seen.push(one("attention q @ kᵀ", &|| q.matmul(&k.transpose(-1, -2)?), &[("gemm_batched", "NT,lda=24,ldb=24,bs=8/8/256", 2)])?);
            seen.push(one("RoPE-style view @ [D,D]", &|| q.matmul(&rot), &[("gemm_batched", "NN,lda=24,ldb=8,bs=8/0/128", 2)])?);
            Ok(seen.join("; "))
        });
    }

    // ── Backward computes gradients only for operands that require grad ──
    // add/sub/mul/div with b broadcast [1,5] against a [4,3,5], and a
    // batched matmul [2,4,6] @ [6,5]: the skipped side would need a
    // reduction (sum_dim) or a cuBLAS call. For each op: the gradients
    // that are computed are bit-identical to the run where both operands
    // require grad; an operand that does not require grad gets no
    // gradient; the launches of its gradient are gone.
    {
        let counting = gpu.is_cuda();
        type Events = Vec<(String, String, String, u64)>;
        let count = |ev: &Events, op: &str| -> u64 { ev.iter().filter(|e| e.1 == op).map(|e| e.3).sum() };
        let cublas = |ev: &Events| -> u64 { ev.iter().filter(|e| e.0 == "Cublas").map(|e| e.3).sum() };
        let shapes = |op: &str| -> ([usize; 3], Vec<usize>) {
            if op == "matmul" { ([2, 4, 6], vec![6, 5]) } else { ([4, 3, 5], vec![1, 5]) }
        };
        let apply = |op: &str, a: &Tensor, b: &Tensor| -> Result<Tensor> {
            if op == "matmul" { a.matmul(b) } else { binary(op, a, b) }
        };
        // (grad a, grad b, launch events of forward + backward, output requires grad)
        let run = |op: &str, ra: bool, rb: bool| -> Result<(Option<Tensor>, Option<Tensor>, Events, bool)> {
            let (ash, bsh) = shapes(op);
            let bvals: Vec<f32> = det(bsh.iter().product(), 311).iter().map(|v| if op == "div" { v + 2.0 } else { *v }).collect();
            let a = Tensor::from_slice(&det(ash.iter().product(), 310), ash.to_vec(), gpu)?.with_requires_grad(ra);
            let b = Tensor::from_slice(&bvals, bsh, gpu)?.with_requires_grad(rb);
            let mut out_rg = false;
            let ev = gpu_events_of(|| {
                forward_backward(|| {
                    let y = apply(op, &a, &b)?;
                    out_rg = y.requires_grad();
                    Ok(y)
                })
            })?;
            Ok((a.grad(), b.grad(), ev, out_rg))
        };
        let err = |m: String| FerrumError::InternalError { message: m };
        for op in ["add", "sub", "mul", "div", "matmul"] {
            let both = run(op, true, true);
            let a_only = run(op, true, false);
            let b_only = run(op, false, true);
            let neither = run(op, false, false);
            h.check_exact(&format!("{op} backward, only a requires grad: grad a bit-identical to both requiring"), || {
                let (Ok(x), Ok(y)) = (&both, &a_only) else { return Err(err("run failed".into())) };
                Ok((x.0.clone().ok_or_else(|| err("both: no grad a".into()))?, y.0.clone().ok_or_else(|| err("a only: no grad a".into()))?))
            });
            h.check_exact(&format!("{op} backward, only b requires grad: grad b bit-identical to both requiring"), || {
                let (Ok(x), Ok(y)) = (&both, &b_only) else { return Err(err("run failed".into())) };
                Ok((x.1.clone().ok_or_else(|| err("both: no grad b".into()))?, y.1.clone().ok_or_else(|| err("b only: no grad b".into()))?))
            });
            h.check_ok(&format!("{op} backward: constants get no gradient and no launch for it (a only, b only, neither)"), || {
                let (Ok(x), Ok(ya), Ok(yb), Ok(yn)) = (&both, &a_only, &b_only, &neither) else {
                    return Err(err("run failed".into()));
                };
                if ya.1.is_some() || yb.0.is_some() || yn.0.is_some() || yn.1.is_some() || yn.3 {
                    return Err(err(format!(
                        "a constant got a gradient or the output requires grad: a-only b {:?}, b-only a {:?}, neither {:?}/{:?}/{}",
                        ya.1.is_some(), yb.0.is_some(), yn.0.is_some(), yn.1.is_some(), yn.3
                    )));
                }
                if !counting {
                    return Ok("self-test: grads only; no GPU launches to count".into());
                }
                let total = |ev: &Events| ev.iter().map(|e| e.3).sum::<u64>();
                // b is the broadcast side (sum_dim to reduce its gradient);
                // for matmul each gradient is one cuBLAS call.
                let ok = if op == "matmul" {
                    cublas(&x.2) == 3 && cublas(&ya.2) == 2 && cublas(&yb.2) == 2 && cublas(&yn.2) == 1
                        && count(&ya.2, "sum_dim") == 0 && count(&yb.2, "sum_dim") > 0
                } else {
                    count(&x.2, "sum_dim") > 0 && count(&ya.2, "sum_dim") == 0 && count(&yb.2, "sum_dim") > 0
                        && (op != "div" || count(&ya.2, "pow_scalar") == 0)
                };
                let summary = format!(
                    "launches+cuBLAS both {} a-only {} b-only {} neither {}; cuBLAS {}/{}/{}/{}; sum_dim {}/{}/{}/{}",
                    total(&x.2), total(&ya.2), total(&yb.2), total(&yn.2),
                    cublas(&x.2), cublas(&ya.2), cublas(&yb.2), cublas(&yn.2),
                    count(&x.2, "sum_dim"), count(&ya.2, "sum_dim"), count(&yb.2, "sum_dim"), count(&yn.2, "sum_dim")
                );
                // Skipping b (broadcast) always saves launches. Skipping a
                // saves none for add/sub: grad a is grad_output itself.
                let fewer = total(&ya.2) < total(&x.2)
                    && if op == "add" || op == "sub" { total(&yb.2) == total(&x.2) } else { total(&yb.2) < total(&x.2) };
                if ok && fewer { Ok(summary) } else { Err(err(format!("{summary}; events a-only {:?}", ya.2))) }
            });
        }

        // A view of a requires-grad tensor: x (constant) @ wᵀ, wᵀ a
        // transpose view of the leaf w. w gets its gradient, bit-identical
        // to the run where x also requires grad; x gets none; one cuBLAS
        // call fewer.
        let view_run = |rx: bool| -> Result<(Option<Tensor>, Option<Tensor>, Events)> {
            let w = leaf(&det(30, 320), &[5, 6], gpu)?;
            let x = Tensor::from_slice(&det(48, 321), [2, 4, 6], gpu)?.with_requires_grad(rx);
            let ev = gpu_events_of(|| forward_backward(|| x.matmul(&w.transpose(0, 1)?)))?;
            Ok((w.grad(), x.grad(), ev))
        };
        let (v_both, v_w) = (view_run(true), view_run(false));
        h.check_exact("view of a requires-grad leaf (x @ wᵀ, x constant): grad w bit-identical to x requiring", || {
            let (Ok(a), Ok(b)) = (&v_both, &v_w) else { return Err(err("run failed".into())) };
            Ok((a.0.clone().ok_or_else(|| err("both: no grad w".into()))?, b.0.clone().ok_or_else(|| err("x constant: no grad w".into()))?))
        });
        h.check_ok("view of a requires-grad leaf: constant x gets no gradient, one cuBLAS call fewer", || {
            let (Ok(a), Ok(b)) = (&v_both, &v_w) else { return Err(err("run failed".into())) };
            if b.1.is_some() {
                return Err(err("constant x got a gradient".into()));
            }
            if !counting {
                return Ok("self-test: grads only".into());
            }
            if cublas(&a.2) == 3 && cublas(&b.2) == 2 {
                Ok(format!("cuBLAS {} -> {}", cublas(&a.2), cublas(&b.2)))
            } else {
                Err(err(format!("cuBLAS {} -> {}, want 3 -> 2", cublas(&a.2), cublas(&b.2))))
            }
        });

        // requires_grad changed between steps on the same two tensors
        // (a [4,3,5], b [1,5], a * b): step 1 a only, step 2 b only, step 3
        // a only again. Each step's gradients match the single-step runs
        // bit for bit, a gradient is never added while its tensor does not
        // require grad, and b's reduction runs only in step 2.
        h.check_ok("requires_grad changed between steps (a, then b, then a): grads and launches follow the flag", || {
            let mut a = Tensor::from_slice(&det(60, 310), [4, 3, 5], gpu)?.with_requires_grad(true);
            let mut b = Tensor::from_slice(&det(5, 311), [1, 5], gpu)?;
            let step = |a: &Tensor, b: &Tensor| -> Result<Events> { gpu_events_of(|| forward_backward(|| a.mul(b))) };
            let bits = |t: &Option<Tensor>| -> Result<Option<Vec<u32>>> {
                t.as_ref().map(|t| t.to_vec::<f32>().map(|v| v.iter().map(|x| x.to_bits()).collect())).transpose()
            };
            let ev1 = step(&a, &b)?;
            let (ga1, gb1) = (bits(&a.grad())?, bits(&b.grad())?);
            a.set_requires_grad(false);
            b.set_requires_grad(true);
            let ev2 = step(&a, &b)?;
            let (ga2, gb2) = (bits(&a.grad())?, bits(&b.grad())?);
            a.set_requires_grad(true);
            b.set_requires_grad(false);
            let ev3 = step(&a, &b)?;
            let (ga3, gb3) = (bits(&a.grad())?, bits(&b.grad())?);
            let (Ok(single_a), Ok(single_b)) = (run("mul", true, false), run("mul", false, true)) else {
                return Err(err("single-step run failed".into()));
            };
            let (sa, sb) = (bits(&single_a.0)?, bits(&single_b.1)?);
            // Step 3 adds a's gradient to the one kept from step 1: 2x, exact.
            let doubled: Option<Vec<u32>> = sa.as_ref().map(|v| v.iter().map(|x| (f32::from_bits(*x) * 2.0).to_bits()).collect());
            let mut why = Vec::new();
            if ga1.is_none() || ga1 != sa { why.push("step 1: grad a differs from the a-only run"); }
            if gb1.is_some() { why.push("step 1: constant b got a gradient"); }
            if ga2 != ga1 { why.push("step 2: grad a changed while a did not require grad"); }
            if gb2.is_none() || gb2 != sb { why.push("step 2: grad b differs from the b-only run"); }
            if ga3 != doubled { why.push("step 3: grad a is not step 1 + step 3"); }
            if gb3 != gb2 { why.push("step 3: grad b changed while b did not require grad"); }
            let sd = [count(&ev1, "sum_dim"), count(&ev2, "sum_dim"), count(&ev3, "sum_dim")];
            if counting && !(sd[0] == 0 && sd[1] > 0 && sd[2] == 0) {
                why.push("sum_dim (b's reduction) should run in step 2 only");
            }
            if why.is_empty() {
                Ok(format!("sum_dim per step {sd:?}"))
            } else {
                Err(err(format!("{} (sum_dim per step {sd:?})", why.join("; "))))
            }
        });
    }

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
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(30, 9).iter().map(|v| v * 3.0).collect::<Vec<_>>(), &[2, 3, 5], d)?;
            let y = forward_backward(|| ferrum_nn::softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["log_softmax(-1) [2,3,5]", "log_softmax(-1): grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(30, 10).iter().map(|v| v * 3.0).collect::<Vec<_>>(), &[2, 3, 5], d)?;
            let y = forward_backward(|| ferrum_nn::log_softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["silu", "silu: grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(24, 11).iter().map(|v| v * 4.0).collect::<Vec<_>>(), &[4, 6], d)?;
            let y = forward_backward(|| ferrum_nn::silu(&x))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    // The one-kernel backward recomputes the derivative: bitwise the stored
    // derivative times the gradient, over the whole range of inputs.
    for (op, name) in [
        (ferrum::core::gpu::GpuActivation::Silu, "silu backward = saved derivative * grad, bitwise"),
        (ferrum::core::gpu::GpuActivation::Gelu, "gelu backward = saved derivative * grad, bitwise"),
    ] {
        h.check_exact(name, || {
            let n = 100_003;
            let x: Vec<f32> = det(n, 15).iter().enumerate().map(|(i, v)| v * [0.1, 1.0, 10.0, 100.0][i % 4]).collect();
            let x = Tensor::from_slice(&x, [n], gpu)?;
            let g = Tensor::from_slice(&det(n, 16), [n], gpu)?;
            let deriv = x.cuda_activation(op, true)?.1.expect("derivative");
            Ok((x.cuda_activation_backward(&g, op)?, g.mul(&deriv)?))
        });
    }
    // Indices on the GPU: the kernel checks bounds, one 4-byte read-back.
    h.group(&["embedding", "embedding: weight grad"], || {
        both_on_device(gpu, 1, |d| {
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

    // ── Ops that copy through the host, and ops built on the host ───
    // cat, argmax, argmin, max_dim, min_dim and to_dtype have no GPU kernel:
    // they copy their input to the host with cuMemcpyDtoH (one copy per input,
    // counted exactly) and upload the result. eye, arange and linspace are
    // built on the host and uploaded: no device-to-host copy at all.
    h.group(&["cat dim 0: one D2H copy per input"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(6, 40), [2, 3], d)?;
            let y = Tensor::from_slice(&det(3, 41), [1, 3], d)?;
            Ok(vec![copies_exactly("cat", d, 2, || Tensor::cat(&[&x, &y], 0))?])
        })
    });
    h.group(&["argmax(-1): one D2H copy"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(30, 42), [5, 6], d)?;
            Ok(vec![indices_f32(&copies_exactly("argmax", d, 1, || x.argmax(-1, false))?)?])
        })
    });
    h.group(&["argmin(0): one D2H copy"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(30, 43), [5, 6], d)?;
            Ok(vec![indices_f32(&copies_exactly("argmin", d, 1, || x.argmin(0, false))?)?])
        })
    });
    h.group(&["max_dim(1): values, one D2H copy", "max_dim(1): indices"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(24, 44), [2, 3, 4], d)?;
            let (v, i) = copies_exactly("max_dim", d, 1, || x.max_dim(1, true))?;
            Ok(vec![v, indices_f32(&i)?])
        })
    });
    h.group(&["min_dim(0): values, one D2H copy", "min_dim(0): indices"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(24, 45), [2, 3, 4], d)?;
            let (v, i) = copies_exactly("min_dim", d, 1, || x.min_dim(0, false))?;
            Ok(vec![v, indices_f32(&i)?])
        })
    });
    h.group(&["to_dtype F32 -> F64 -> F32: one D2H copy each way"], || {
        both(gpu, |d| {
            let x = Tensor::from_slice(&det(12, 46), [3, 4], d)?;
            Ok(vec![copies_exactly("to_dtype", d, 2, || x.to_dtype(DType::F64)?.to_dtype(DType::F32))?])
        })
    });
    h.group(&["eye(4): no D2H copy"], || {
        both(gpu, |d| Ok(vec![copies_exactly("eye", d, 0, || Ok(Tensor::eye(4, DType::F32, d)))?]))
    });
    h.group(&["arange(-1, 2, 0.25): no D2H copy"], || {
        both(gpu, |d| Ok(vec![copies_exactly("arange", d, 0, || Ok(Tensor::arange(-1.0, 2.0, 0.25, DType::F32, d)))?]))
    });
    h.group(&["linspace(-1, 1, 7): no D2H copy"], || {
        both(gpu, |d| Ok(vec![copies_exactly("linspace", d, 0, || Ok(Tensor::linspace(-1.0, 1.0, 7, DType::F32, d)))?]))
    });

    // ── Device kernels: more shapes, GELU, ReLU mask, embedding variants ─
    h.group(&["softmax(1) [2,3,5]", "softmax(1): grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(30, 21).iter().map(|v| v * 3.0).collect::<Vec<_>>(), &[2, 3, 5], d)?;
            let y = forward_backward(|| ferrum_nn::softmax(&x, 1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["log_softmax(0) [4,6]", "log_softmax(0): grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(24, 22).iter().map(|v| v * 5.0).collect::<Vec<_>>(), &[4, 6], d)?;
            let y = forward_backward(|| ferrum_nn::log_softmax(&x, 0))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    // A large logit gap: softmax of the others underflows, log_softmax must
    // stay finite (and match).
    h.group(&["log_softmax(-1) gap 80 [3,4]", "log_softmax(-1) gap 80: grad"], || {
        both_on_device(gpu, 0, |d| {
            let v: Vec<f32> = (0..12).map(|i| if i % 4 == 0 { 80.0 } else { (i as f32) * 0.1 }).collect();
            let x = leaf(&v, &[3, 4], d)?;
            let y = forward_backward(|| ferrum_nn::log_softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    // ── Row-parallel softmax over the last axis (perf-b2) ─────────────────
    // Warp-per-row kernel up to 1024 elements, block-per-row above; the
    // fused backward over the same layout. 11 rows leave a partly filled
    // block of 8 rows for the warp kernel.
    for len in [1usize, 5, 32, 33, 128, 1000, 4097] {
        let (fwd, bwd) = (format!("softmax(-1) row {len} [11,{len}]"), format!("softmax(-1) row {len}: grad"));
        h.group(&[fwd.as_str(), bwd.as_str()], || {
            both_on_device(gpu, 0, |d| {
                let x = leaf(&det(11 * len, 40 + len as u32).iter().map(|v| v * 4.0).collect::<Vec<_>>(), &[11, len], d)?;
                let y = forward_backward(|| ferrum_nn::softmax(&x, -1))?;
                Ok(vec![y, grad(&x, "x")?])
            })
        });
    }
    // Large values: without subtracting the row max, exp overflows to inf.
    for len in [128usize, 4097] {
        let (fwd, bwd) = (format!("softmax(-1) large values row {len}"), format!("softmax(-1) large values row {len}: grad"));
        h.group(&[fwd.as_str(), bwd.as_str()], || {
            both_on_device(gpu, 0, |d| {
                let v: Vec<f32> = det(2 * len, 61).iter().map(|v| 5.0e4 + v * 1.0e4).collect();
                let x = leaf(&v, &[2, len], d)?;
                let y = forward_backward(|| ferrum_nn::softmax(&x, -1))?;
                Ok(vec![y, grad(&x, "x")?])
            })
        });
    }
    // Every entry of a row the same: 1 / len everywhere.
    for len in [33usize, 4097] {
        let (fwd, bwd) = (format!("softmax(-1) equal row {len}"), format!("softmax(-1) equal row {len}: grad"));
        h.group(&[fwd.as_str(), bwd.as_str()], || {
            both_on_device(gpu, 0, |d| {
                let x = leaf(&vec![7.5f32; 3 * len], &[3, len], d)?;
                let y = forward_backward(|| ferrum_nn::softmax(&x, -1))?;
                Ok(vec![y, grad(&x, "x")?])
            })
        });
    }
    // The attention shape [B,H,T,T] with the causal mask's -inf entries.
    h.group(&["softmax(-1) causal [2,3,16,16]", "softmax(-1) causal [2,3,16,16]: grad"], || {
        both_on_device(gpu, 0, |d| {
            let mut v = det(2 * 3 * 16 * 16, 62).iter().map(|v| v * 3.0).collect::<Vec<_>>();
            for (i, e) in v.iter_mut().enumerate() {
                if (i % 16) > (i / 16) % 16 {
                    *e = f32::NEG_INFINITY;
                }
            }
            let x = leaf(&v, &[2, 3, 16, 16], d)?;
            let y = forward_backward(|| ferrum_nn::softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    // log_softmax shares the forward kernel: the block-per-row case.
    h.group(&["log_softmax(-1) row 4097 [3,4097]", "log_softmax(-1) row 4097: grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(3 * 4097, 63).iter().map(|v| v * 4.0).collect::<Vec<_>>(), &[3, 4097], d)?;
            let y = forward_backward(|| ferrum_nn::log_softmax(&x, -1))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    // The softmax backward on the GPU is one fused launch, not mul/sum_dim/sub/mul.
    h.check_ok("softmax(-1) backward: one fused launch", || {
        use ferrum::core::gpu;
        if !gpu.is_cuda() {
            return Ok("self-test: no GPU launches to count".into());
        }
        let x = leaf(&det(4 * 128, 64), &[4, 128], gpu)?;
        gpu::reset_op_stats();
        gpu::set_op_attribution(true);
        let r = forward_backward(|| ferrum_nn::softmax(&x, -1));
        gpu::set_op_attribution(false);
        r?;
        let count = |op: &str| -> u64 {
            gpu::op_stats().iter().filter(|(k, _)| k.event == gpu::GpuEvent::Launch && k.op == op).map(|(_, c)| c.count).sum()
        };
        // Every subtract kernel: sub (old strided), sub_flat, sub_row, sub_col, sub_nd.
        let sub: u64 = ["sub", "sub_flat", "sub_row", "sub_col", "sub_nd"].iter().map(|n| count(n)).sum();
        let (fused, sum_dim) = (count("softmax_backward"), count("sum_dim"));
        if fused == 1 && sum_dim == 0 && sub == 0 {
            Ok("1 softmax_backward launch, 0 sum_dim, 0 sub".into())
        } else {
            Err(FerrumError::InternalError {
                message: format!("softmax_backward {fused}, sum_dim {sum_dim}, sub {sub} launches; want 1, 0, 0"),
            })
        }
    });
    h.group(&["gelu", "gelu: grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(24, 23).iter().map(|v| v * 4.0).collect::<Vec<_>>(), &[4, 6], d)?;
            let y = forward_backward(|| ferrum_nn::gelu(&x))?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    h.group(&["relu (backward mask)", "relu: grad"], || {
        both_on_device(gpu, 0, |d| {
            let x = leaf(&det(24, 24), &[4, 6], d)?;
            let y = forward_backward(|| x.relu())?;
            Ok(vec![y, grad(&x, "x")?])
        })
    });
    // Weight on the GPU, indices on the CPU: checked on the host and
    // uploaded, nothing read back.
    h.group(&["embedding (host indices)", "embedding (host indices): weight grad"], || {
        both_on_device(gpu, 0, |d| {
            let w = leaf(&det(7 * 4, 25), &[7, 4], d)?;
            let emb = ferrum_nn::Embedding::from_pretrained(w.clone(), false)?;
            let idx = Tensor::from_slice(&[3i64, 3, 0, 6, 2, 3], [2, 3], Device::Cpu)?;
            let y = forward_backward(|| emb.forward(&idx))?;
            Ok(vec![y, grad(&w, "weight")?])
        })
    });
    h.group(&["embedding padding_idx", "embedding padding_idx: weight grad"], || {
        both_on_device(gpu, 0, |d| {
            let w = leaf(&det(5 * 3, 26), &[5, 3], d)?;
            let mut emb = ferrum_nn::Embedding::from_pretrained(w.clone(), false)?;
            emb.padding_idx = Some(2);
            let idx = Tensor::from_slice(&[2i64, 1, 2, 4], [4], Device::Cpu)?;
            let y = forward_backward(|| emb.forward(&idx))?;
            Ok(vec![y, grad(&w, "weight")?])
        })
    });
    h.check_ok("embedding: out-of-range GPU index is an error", || {
        let w = Tensor::from_slice(&det(12, 27), [4, 3], gpu)?;
        let emb = ferrum_nn::Embedding::from_pretrained(w, true)?;
        let idx = Tensor::from_slice(&[1i64, 4], [2], gpu)?;
        match emb.forward(&idx) {
            Err(e) => Ok(format!("{e}")),
            Ok(_) => Err(FerrumError::InternalError { message: "index 4 of 4 rows accepted".into() }),
        }
    });

    // ── Fused RMSNorm (perf-b8) ─────────────────────────────────────────
    // y, dx and dw against f64 references from the raw values, with the
    // error bounds stated at `rms_ref` (fixed before running). Warp per row
    // up to 1024 elements, block per row above; float4 when len % 4 == 0
    // and aligned. On the GPU nothing may be read back to the host.
    for len in [1usize, 3, 33, 127, 128, 344, 1000, 4097] {
        for rows in [1usize, 5, 1000] {
            let x: Vec<f32> = det(rows * len, 700 + len as u32 + rows as u32).iter().map(|v| v * 2.0).collect();
            rms_f64_case(&mut h, &format!("rmsnorm [{rows},{len}]"), &x, &rms_weight(len), rows, RmsInput::Plain, gpu);
        }
    }
    // Contiguous but 4 mod 16: the scalar path of the forward. (The CPU
    // self-test fails this case: CPU ops ignore the offset of a contiguous
    // view, fixed on the fix-cpu-view-offset branch.)
    {
        let x: Vec<f32> = det(5 * 128, 720).iter().map(|v| v * 2.0).collect();
        rms_f64_case(&mut h, "rmsnorm misaligned [5,128]", &x, &rms_weight(128), 5, RmsInput::Misaligned, gpu);
    }
    h.check_ok("rmsnorm forward: float4 only when len % 4 == 0 and aligned", || {
        if !gpu.is_cuda() {
            return Ok("self-test: no GPU launches to count".into());
        }
        let flags = |input: RmsInput, len: usize| -> Result<Vec<String>> {
            let x: Vec<f32> = det(5 * len, 721).to_vec();
            let ev = launches_of(|| rms_run(&x, &rms_weight(len), 5, input, gpu))?;
            Ok(ev.into_iter().filter(|e| e.0 == "rms_norm").map(|e| e.1).collect())
        };
        let (aligned, misaligned, odd) = (flags(RmsInput::Plain, 128)?, flags(RmsInput::Misaligned, 128)?, flags(RmsInput::Plain, 127)?);
        let ok = aligned == ["contig,vec4"] && misaligned == ["contig"] && odd == ["contig"];
        let msg = format!("aligned [5,128] {aligned:?}, misaligned [5,128] {misaligned:?}, [5,127] {odd:?}");
        if ok { Ok(msg) } else { Err(FerrumError::InternalError { message: format!("{msg}; want contig,vec4 / contig / contig") }) }
    });
    // A row of zeros: r = 1/sqrt(eps), y = 0, dx = r w g.
    {
        let mut x: Vec<f32> = det(3 * 344, 722).iter().map(|v| v * 2.0).collect();
        x[344..688].iter_mut().for_each(|v| *v = 0.0);
        rms_f64_case(&mut h, "rmsnorm zero row [3,344]", &x, &rms_weight(344), 3, RmsInput::Plain, gpu);
    }
    // Large values whose sum of squares stays finite in f32: rows scaled
    // 1e-20, 1e-3, 1e5, 1e12, 1e17 (sum(x^2) <= 4097 * 1e34 < 3.4e38).
    // The composed path (the CPU in the self-test) fails dx here: its
    // pow(-0.5) backward computes v^-1.5, which underflows to 0 in f32 for
    // the 1e17 row (v ~ 5e33), dropping the x * c term of dx. The fused
    // kernel computes c as r * (r * (r * dot / n)), which stays normal.
    // So dx is compared on all five rows only when RMSNorm runs the fused
    // kernels (a CUDA device without FERRUM_RMSNORM_COMPOSED=1). On the
    // composed path (the CPU self-test, or FERRUM_RMSNORM_COMPOSED=1) the
    // 1e17 row is left out of dx and the message says so: that failure is
    // a known f32 limit of the composed ops, not of the fused kernels this
    // case tests. y and dw are compared on all rows on both paths.
    let composed_path = matches!(gpu, Device::Cpu) || std::env::var("FERRUM_RMSNORM_COMPOSED").as_deref() == Ok("1");
    for len in [344usize, 4097] {
        let scales = [1e-20f32, 1e-3, 1e5, 1e12, 1e17];
        let x: Vec<f32> = det(5 * len, 723).iter().enumerate().map(|(i, v)| v * scales[i / len]).collect();
        let label = format!("rmsnorm large finite [5,{len}]");
        if composed_path {
            let note = "composed path: dx row 4 (1e17) not compared, pow(-0.5) backward underflows v^-1.5 to 0 in f32";
            rms_f64_case_dx_rows(&mut h, &label, &x, &rms_weight(len), 5, RmsInput::Plain, gpu, 4, note);
        } else {
            rms_f64_case(&mut h, &label, &x, &rms_weight(len), 5, RmsInput::Plain, gpu);
        }
    }
    // Rows whose sum of squares overflows f32 (x ~ 1e19: each x^2 finite,
    // the sum not; x ~ 1e20: x^2 itself overflows). The f64 reference does
    // not overflow, so these are compared with the composed path on the
    // same device instead. Expected, stated before running: r = 0, so
    // y = 0 everywhere; dx = 0 everywhere (r w g = 0 and c = 0, the dot
    // product sum(g w x) stays finite at these sizes), no NaN or inf; dw = 0.
    // Both paths must give exactly these values (+0 and -0 count as equal).
    for len in [344usize, 4097] {
        let names = [
            format!("rmsnorm overflow rows [2,{len}]: y = 0, as composed"),
            format!("rmsnorm overflow rows [2,{len}]: dx = 0, no NaN or inf, as composed"),
            format!("rmsnorm overflow rows [2,{len}]: dw = 0, as composed"),
        ];
        let run = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
            let x: Vec<f32> = det(2 * len, 724).iter().enumerate().map(|(i, v)| v * if i < len { 1e19 } else { 1e20 }).collect();
            let w = rms_weight(len);
            let one = |fused: bool| -> Result<Vec<Vec<f32>>> {
                let xt = leaf(&x, &[2, len], gpu)?;
                let wt = leaf(&w, &[len], gpu)?;
                let norm = ferrum_nn::RMSNorm::from_weight(wt.clone(), RMS_EPS);
                let y = forward_backward(|| if fused { norm.forward(&xt) } else { composed_rms_norm(&xt, &wt) })?;
                Ok(vec![y.to_vec::<f32>()?, grad(&xt, "x")?.to_vec::<f32>()?, grad(&wt, "weight")?.to_vec::<f32>()?])
            };
            let (f, c) = (one(true)?, one(false)?);
            Ok(f.into_iter().zip(c).collect())
        }));
        for (k, name) in names.iter().enumerate() {
            h.check_ok(name, || {
                let pairs = match &run {
                    Ok(Ok(p)) => p,
                    Ok(Err(e)) => return Err(FerrumError::InternalError { message: format!("error: {e}") }),
                    Err(p) => return Err(FerrumError::InternalError { message: format!("panic: {}", panic_message(&**p)) }),
                };
                let (fused, composed) = &pairs[k];
                let nonzero = |v: &[f32]| v.iter().filter(|a| **a != 0.0).count();
                let nonfinite = |v: &[f32]| v.iter().filter(|a| !a.is_finite()).count();
                let differ = fused.iter().zip(composed).filter(|(a, b)| a != b).count();
                let msg = format!(
                    "{} values; fused: {} nonzero, {} NaN/inf; composed: {} nonzero, {} NaN/inf; {differ} differ",
                    fused.len(),
                    nonzero(fused),
                    nonfinite(fused),
                    nonzero(composed),
                    nonfinite(composed)
                );
                if nonzero(fused) == 0 && nonfinite(fused) == 0 && differ == 0 && fused.len() == composed.len() {
                    Ok(msg)
                } else {
                    Err(FerrumError::InternalError { message: msg })
                }
            });
        }
    }
    // NaN and inf in x. One NaN in row 1: that row of y and dx is NaN, and
    // so is all of dw. +inf in row 1 and -inf in row 3: r = 0 there, so y is
    // NaN at the inf and 0 elsewhere in the row, dx is NaN in the row, dw NaN
    // in that column. Other rows must match the reference within the bounds.
    for len in [33usize, 4097] {
        let base: Vec<f32> = det(4 * len, 725).iter().map(|v| v * 2.0).collect();
        let mut x = base.clone();
        x[len + 7] = f32::NAN;
        rms_f64_case(&mut h, &format!("rmsnorm NaN in a row [4,{len}]"), &x, &rms_weight(len), 4, RmsInput::Plain, gpu);
        let mut x = base;
        x[len + 3] = f32::INFINITY;
        x[3 * len + 11] = f32::NEG_INFINITY;
        rms_f64_case(&mut h, &format!("rmsnorm inf in rows [4,{len}]"), &x, &rms_weight(len), 4, RmsInput::Plain, gpu);
    }
    // A non-contiguous input: the layer falls back to the composed ops
    // (no rms_norm launch); same references and bounds.
    {
        let x: Vec<f32> = det(6 * 344, 726).iter().map(|v| v * 2.0).collect();
        rms_f64_case(&mut h, "rmsnorm transposed view [6,344]", &x, &rms_weight(344), 6, RmsInput::Transposed, gpu);
        h.check_ok("rmsnorm transposed view: composed ops, no fused launch", || {
            if !gpu.is_cuda() {
                return Ok("self-test: no GPU launches to count".into());
            }
            let ev = launches_of(|| rms_run(&x, &rms_weight(344), 6, RmsInput::Transposed, gpu))?;
            let count = |op: &str| -> u64 { ev.iter().filter(|e| e.0.starts_with(op)).map(|e| e.2).sum() };
            let (fused, pow, sum_dim) = (count("rms_norm"), count("pow_scalar"), count("sum_dim"));
            let msg = format!("{fused} rms_norm* launches, {pow} pow_scalar, {sum_dim} sum_dim");
            if fused == 0 && pow > 0 && sum_dim > 0 { Ok(msg) } else { Err(FerrumError::InternalError { message: msg }) }
        });
    }
    // Gradients only for inputs that require grad (B2 flags). Against the
    // run where both require grad: the gradient that is computed is
    // bit-identical, the other is absent, and its launch is gone.
    {
        let (rows, len) = (1000usize, 344usize);
        let x = det(rows * len, 727).iter().map(|v| v * 2.0).collect::<Vec<_>>();
        let w = rms_weight(len);
        type Events = Vec<(String, String, u64)>;
        let run = |rx: bool, rw: bool| -> Result<(Option<Tensor>, Option<Tensor>, Events, bool)> {
            let xt = Tensor::from_slice(&x, [rows, len], gpu)?.with_requires_grad(rx);
            let wt = Tensor::from_slice(&w, [len], gpu)?.with_requires_grad(rw);
            let norm = ferrum_nn::RMSNorm::from_weight(wt.clone(), RMS_EPS);
            let mut out_rg = false;
            let ev = launches_of(|| {
                forward_backward(|| {
                    let y = norm.forward(&xt)?;
                    out_rg = y.requires_grad();
                    Ok(y)
                })
            })?;
            Ok((xt.grad(), wt.grad(), ev, out_rg))
        };
        let count = |ev: &Events, op: &str| -> u64 { ev.iter().filter(|e| e.0 == op).map(|e| e.2).sum() };
        let err = |m: String| FerrumError::InternalError { message: m };
        let bits = |t: &Tensor| -> Result<Vec<u32>> { Ok(t.to_vec::<f32>()?.iter().map(|v| v.to_bits()).collect()) };
        let both = run(true, true);
        let x_only = run(true, false);
        let w_only = run(false, true);
        h.check_ok("rmsnorm, weight not requiring grad: dx bit-identical, no dw, no rms_norm_dw launch", || {
            let (Ok(b), Ok(o)) = (&both, &x_only) else { return Err(err("run failed".into())) };
            let same = bits(b.0.as_ref().ok_or_else(|| err("no dx".into()))?)? == bits(o.0.as_ref().ok_or_else(|| err("no dx".into()))?)?;
            let launches = if gpu.is_cuda() {
                (count(&o.2, "rms_norm_backward"), count(&o.2, "rms_norm_dw"), count(&b.2, "rms_norm_dw"))
            } else {
                (1, 0, 1)
            };
            let msg = format!(
                "dx same bits: {same}; dw present: {}; rms_norm_backward {} and rms_norm_dw {} launches (both requiring: {} rms_norm_dw)",
                o.1.is_some(),
                launches.0,
                launches.1,
                launches.2
            );
            if same && o.1.is_none() && launches == (1, 0, 1) { Ok(msg) } else { Err(err(msg)) }
        });
        h.check_ok("rmsnorm, x not requiring grad: dw bit-identical, no dx", || {
            let (Ok(b), Ok(o)) = (&both, &w_only) else { return Err(err("run failed".into())) };
            let same = bits(b.1.as_ref().ok_or_else(|| err("no dw".into()))?)? == bits(o.1.as_ref().ok_or_else(|| err("no dw".into()))?)?;
            let launches = if gpu.is_cuda() { (count(&o.2, "rms_norm_backward"), count(&o.2, "rms_norm_dw")) } else { (1, 1) };
            let msg = format!(
                "dw same bits: {same}; dx present: {}; output requires grad: {}; rms_norm_backward {} and rms_norm_dw {} launches",
                o.0.is_some(),
                o.3,
                launches.0,
                launches.1
            );
            if same && o.0.is_none() && o.3 && launches == (1, 1) { Ok(msg) } else { Err(err(msg)) }
        });
        h.check_ok("rmsnorm, neither requires grad: forward only, output does not require grad", || {
            let xt = Tensor::from_slice(&x, [rows, len], gpu)?;
            let wt = Tensor::from_slice(&w, [len], gpu)?;
            let norm = ferrum_nn::RMSNorm::from_weight(wt, RMS_EPS);
            let mut rg = true;
            let ev = launches_of(|| {
                GradientTape::with_tape(|_t| -> Result<()> {
                    rg = norm.forward(&xt)?.requires_grad();
                    Ok(())
                })
            })?;
            let n = if gpu.is_cuda() { ev.iter().map(|e| e.2).sum::<u64>() } else { 1 };
            let fused = if gpu.is_cuda() { count(&ev, "rms_norm") } else { 1 };
            let msg = format!("output requires grad: {rg}; {n} launches, {fused} rms_norm");
            if !rg && n == 1 && fused == 1 { Ok(msg) } else { Err(err(msg)) }
        });
    }
    // dw (and y, dx) the same bits on two runs, for both backward kernels.
    for len in [344usize, 4097] {
        h.check_ok(&format!("rmsnorm [1000,{len}]: y, dx, dw bit-identical on two runs"), || {
            let x: Vec<f32> = det(1000 * len, 728).iter().map(|v| v * 2.0).collect();
            let w = rms_weight(len);
            let bits = |t: &Tensor| -> Result<Vec<u32>> { Ok(t.to_vec::<f32>()?.iter().map(|v| v.to_bits()).collect()) };
            let a = rms_run(&x, &w, 1000, RmsInput::Plain, gpu)?;
            let b = rms_run(&x, &w, 1000, RmsInput::Plain, gpu)?;
            let same = [bits(&a.0)? == bits(&b.0)?, bits(&a.1)? == bits(&b.1)?, bits(&a.2)? == bits(&b.2)?];
            let msg = format!("same bits y/dx/dw: {same:?}");
            if same == [true; 3] { Ok(msg) } else { Err(FerrumError::InternalError { message: msg }) }
        });
    }
    // Launch names: as in the model, the norm runs in layer scope "rmsnorm";
    // its backward node keeps that scope. Exactly 1 forward launch
    // (rms_norm) and 2 backward (rms_norm_backward, rms_norm_dw) under it,
    // so no pow, mean, sum_dim or mul launches from the norm.
    for len in [344usize, 4097] {
        h.check_ok(&format!("rmsnorm [64,{len}] in the model's scope: 1 forward and 2 backward launches, nothing else"), || {
            use ferrum::core::gpu as g;
            if !gpu.is_cuda() {
                return Ok("self-test: no GPU launches to count".into());
            }
            let x = leaf(&det(64 * len, 729), &[64, len], gpu)?;
            let w = leaf(&rms_weight(len), &[len], gpu)?;
            let norm = ferrum_nn::RMSNorm::from_weight(w, RMS_EPS);
            g::reset_op_stats();
            g::set_op_attribution(true);
            let r = GradientTape::with_tape(|_t| -> Result<()> {
                let y = {
                    let _p = g::phase_scope("forward");
                    let _l = g::layer_scope("rmsnorm");
                    norm.forward(&x)?
                };
                let loss = weighted_sum(&y)?;
                let _p = g::phase_scope("backward");
                loss.backward()
            });
            g::set_op_attribution(false);
            r?;
            let mut seen: Vec<(String, String, u64)> = Vec::new();
            for (k, c) in g::launch_stats() {
                if k.event == g::GpuEvent::Launch && k.layer == "rmsnorm" {
                    seen.push((k.phase.to_string(), k.op.to_string(), c.count));
                }
            }
            seen.sort();
            let want: Vec<(String, String, u64)> = [("backward", "rms_norm_backward", 1), ("backward", "rms_norm_dw", 1), ("forward", "rms_norm", 1)]
                .iter()
                .map(|(p, o, c)| (p.to_string(), o.to_string(), *c))
                .collect();
            let banned = ["pow", "mean", "sum_dim", "mul"];
            let hits: u64 = seen.iter().filter(|s| banned.iter().any(|b| s.1.starts_with(b))).map(|s| s.2).sum();
            let msg = format!("launches under rmsnorm: {seen:?}; pow/mean/sum_dim/mul: {hits}");
            if seen == want && hits == 0 { Ok(msg) } else { Err(FerrumError::InternalError { message: msg }) }
        });
    }

    // ── Multi-tensor AdamW and gradient clipping ────────────────────
    // Both paths are Adam on the same device: multi = the multi-tensor
    // kernels (multi_sumsq, multi_sumsq_final, multi_adamw), per-tensor =
    // the composed ops (set_multi_tensor(false)). Parameters of OPT_SIZES,
    // 10 steps, fresh random gradients every step. In the CPU self-test both
    // are the per-tensor path (no multi-tensor kernels off CUDA), so these
    // checks only test this program there.
    let opt_err = |m: String| FerrumError::InternalError { message: m };
    let multi_note = |r: &OptRun| -> Result<String> {
        if gpu.is_cuda() && r.multi_launches != 10 {
            return Err(FerrumError::InternalError { message: format!("multi path made {} multi_adamw launches, want 10", r.multi_launches) });
        }
        Ok(format!("multi_adamw launches {}", r.multi_launches))
    };
    // (i) No clipping. Expected, stated before running: bit-identical p, m
    // and v. The kernel does the per-tensor ops' f32 operations in the same
    // order with the same f32 scalars, each rounded on its own (__f*_rn,
    // so no fused multiply-add), sqrt and division IEEE as in the
    // per-tensor kernels; nothing is summed across elements.
    for wd in [0.1f64, 0.0] {
        h.check_ok(&format!("adamw multi vs per-tensor, no clip, wd {wd}, 10 steps: bit-identical"), || {
            let a = opt_run(gpu, true, wd, 10, None, &opt_grad)?;
            let b = opt_run(gpu, false, wd, 10, None, &opt_grad)?;
            let (_, differ, msg) = opt_bits(&a, &b, false);
            let note = multi_note(&a)?;
            if differ == 0 { Ok(format!("{msg}; {note}")) } else { Err(opt_err(msg)) }
        });
    }
    // (ii) The clip norm against an f64 reference (sqrt of the f64 sum of
    // the exact squares). Bound, stated before running: the kernels square
    // in f32 (relative error <= u = 2^-24 per term) and add in f64 (at most
    // N 2^-53 relative over N terms), and sqrt halves a relative error and
    // adds 2^-53, so |norm - ref| <= (u/2 + (N + 1) 2^-53) ref; checked
    // with twice that, (u + N 2^-52) ref, plus N 2^-150 for squares that
    // underflow. One step's gradients: each size alone, then all six.
    let opt_sets: Vec<Vec<usize>> = (0..OPT_SIZES.len()).map(|i| vec![i]).chain(std::iter::once((0..OPT_SIZES.len()).collect())).collect();
    for set in &opt_sets {
        let n_el: usize = set.iter().map(|&i| OPT_SIZES[i]).sum();
        let label = if set.len() == 1 { format!("[{}]", OPT_SIZES[set[0]]) } else { format!("all six, {n_el} elements") };
        h.check_ok(&format!("clip norm {label} vs f64"), || {
            use ferrum::optim::{AdamConfig, AdamW};
            let grads: Vec<Vec<f32>> = set.iter().map(|&i| opt_grad(3, i)).collect();
            let reference = grads.iter().flatten().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let params = set
                .iter()
                .zip(&grads)
                .map(|(&i, g)| {
                    let p = leaf(&rnd(OPT_SIZES[i], 1000 + i as u64), &[OPT_SIZES[i]], gpu)?;
                    p.set_grad(Some(Tensor::from_slice(g, [OPT_SIZES[i]], gpu)?));
                    Ok(p)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut opt = AdamW::new(params.clone(), AdamConfig::new(1e-3));
            opt.set_multi_tensor(true);
            let norm = opt.clip_grad_norm_(1e30)?;
            let composed = ferrum::optim::grad_norm(&params)?;
            let n = n_el as f64;
            let bound = (F32_U + n * 2f64.powi(-52)) * reference + n * 2f64.powi(-150);
            let err = (norm - reference).abs();
            let msg = format!(
                "norm {norm:.17e}, f64 ref {reference:.17e}, err {err:.2e}, bound {bound:.2e}, err/bound {:.3}; per-tensor path's norm differs from ref by {:.2e}",
                err / bound,
                (composed - reference).abs()
            );
            if err <= bound { Ok(msg) } else { Err(opt_err(msg)) }
        });
    }
    // (iii) Clipped and unclipped steps, zero, NaN and inf gradients.
    // Unclipped (max norm 1e9, far above the norm): expected bit-identical
    // to the per-tensor path, since neither scales anything.
    h.check_ok("adamw multi vs per-tensor, clip not reached, 10 steps: bit-identical", || {
        let a = opt_run(gpu, true, 0.1, 10, Some(1e9), &opt_grad)?;
        let b = opt_run(gpu, false, 0.1, 10, Some(1e9), &opt_grad)?;
        let (_, differ, msg) = opt_bits(&a, &b, false);
        let note = multi_note(&a)?;
        if differ == 0 { Ok(format!("{msg}; {note}")) } else { Err(opt_err(msg)) }
    });
    // Clipped (max norm 1, below every step's norm of about 600): the two
    // paths sum the norm in different orders, so their scales can differ in
    // the last bit and the runs are not compared bitwise. Instead, expected:
    // the multi run is bit-identical to a per-tensor run whose gradients
    // are multiplied on the host by f32(1 / (norm + 1e-6)), the scale from
    // the multi run's own norm (the same f64 arithmetic the kernel does),
    // i.e. the multi path applies exactly its stated scale. Every step must
    // be clipped (norm > 1).
    h.check_ok("adamw multi, clipped every step, 10 steps: equals per-tensor on host-scaled gradients", || {
        let a = opt_run(gpu, true, 0.1, 10, Some(1.0), &opt_grad)?;
        let scales: Vec<f32> = a.norms.iter().map(|n| (1.0 / (n + 1e-6)) as f32).collect();
        let scaled = |s: usize, i: usize| -> Vec<f32> { opt_grad(s, i).iter().map(|g| g * scales[s]).collect() };
        let b = opt_run(gpu, false, 0.1, 10, None, &scaled)?;
        let (_, differ, msg) = opt_bits(&a, &b, false);
        let note = multi_note(&a)?;
        let unclipped = a.norms.iter().filter(|n| **n <= 1.0).count();
        let msg = format!("{msg}; norms {:.3}..{:.3}, {unclipped} steps not clipped; {note}", a.norms.iter().cloned().fold(f64::MAX, f64::min), a.norms.iter().cloned().fold(0.0, f64::max));
        if differ == 0 && unclipped == 0 { Ok(msg) } else { Err(opt_err(msg)) }
    });
    // Zero gradients, clip 1. Expected: norm exactly 0, nothing clipped
    // (coef = 1 / 1e-6), m = v = 0 so the update is 0 / (0 + eps) = 0 and
    // only the weight decay moves p; bit-identical to the per-tensor path.
    h.check_ok("adamw multi vs per-tensor, zero gradients, clip 1: norm 0, bit-identical", || {
        let zero = |_s: usize, i: usize| vec![0.0f32; OPT_SIZES[i]];
        let a = opt_run(gpu, true, 0.1, 10, Some(1.0), &zero)?;
        let b = opt_run(gpu, false, 0.1, 10, Some(1.0), &zero)?;
        let (_, differ, msg) = opt_bits(&a, &b, false);
        let note = multi_note(&a)?;
        let nonzero = a.norms.iter().chain(&b.norms).filter(|n| **n != 0.0).count();
        let msg = format!("{msg}; nonzero norms {nonzero}; {note}");
        if differ == 0 && nonzero == 0 { Ok(msg) } else { Err(opt_err(msg)) }
    });
    // NaN or inf in one gradient element of the 4097 tensor at step 4.
    // With clip 1, expected: clip_grad_norm_ returns an error on both paths
    // (non-finite norm), raised before the step. Without clipping,
    // expected: the step runs; that element's p, m or v become NaN or inf
    // exactly where the per-tensor path's do (NaN = NaN, payloads not
    // compared; inf: m = inf, v = inf, u = inf / inf = NaN, p NaN), every
    // other value bit-identical.
    for (what, bad) in [("a NaN", f32::NAN), ("an inf", f32::INFINITY)] {
        let poisoned = move |s: usize, i: usize| -> Vec<f32> {
            let mut g = opt_grad(s, i);
            if s == 4 && i == 4 {
                g[4096] = bad;
            }
            g
        };
        h.check_ok(&format!("clip with {what} gradient: an error on both paths"), || {
            let a = opt_run(gpu, true, 0.1, 10, Some(1.0), &poisoned);
            let b = opt_run(gpu, false, 0.1, 10, Some(1.0), &poisoned);
            let (ea, eb) = (a.as_ref().err().map(|e| e.to_string()), b.as_ref().err().map(|e| e.to_string()));
            let msg = format!("multi: {}; per-tensor: {}", ea.as_deref().unwrap_or("no error"), eb.as_deref().unwrap_or("no error"));
            let ok = ea.as_deref().is_some_and(|e| e.contains("gradient norm is")) && eb.as_deref().is_some_and(|e| e.contains("gradient norm is"));
            if ok { Ok(msg) } else { Err(opt_err(msg)) }
        });
        h.check_ok(&format!("adamw multi vs per-tensor, {what} gradient, no clip: same NaN/inf, rest bit-identical"), || {
            let a = opt_run(gpu, true, 0.1, 10, None, &poisoned)?;
            let b = opt_run(gpu, false, 0.1, 10, None, &poisoned)?;
            let (_, differ, msg) = opt_bits(&a, &b, true);
            let note = multi_note(&a)?;
            let nonfinite = a.p[4].iter().filter(|x| !x.is_finite()).count();
            let msg = format!("{msg}; non-finite p in the 4097 tensor: {nonfinite}; {note}");
            if differ == 0 && nonfinite == 1 { Ok(msg) } else { Err(opt_err(msg)) }
        });
    }
    // (iv) Two multi runs, clipped every step: expected bit-identical
    // parameters, moments and norms (fixed summation order, no atomics).
    h.check_ok("adamw multi, clipped, 10 steps: two runs bit-identical", || {
        let a = opt_run(gpu, true, 0.1, 10, Some(1.0), &opt_grad)?;
        let b = opt_run(gpu, true, 0.1, 10, Some(1.0), &opt_grad)?;
        let (_, differ, msg) = opt_bits(&a, &b, false);
        let norms_differ = a.norms.iter().zip(&b.norms).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let note = multi_note(&a)?;
        let msg = format!("{msg}; norms differing in bits: {norms_differ}; {note}");
        if differ == 0 && norms_differ == 0 { Ok(msg) } else { Err(opt_err(msg)) }
    });
    // (v) One clipped step of the six tensors under phase "optimizer":
    // expected exactly multi_sumsq, multi_sumsq_final, multi_adamw, one
    // each, and no other launch (at most 3 optimizer launches per step).
    h.check_ok("adamw multi, one clipped step: at most 3 optimizer launches", || {
        use ferrum::core::gpu as g;
        use ferrum::optim::{AdamConfig, AdamW, Optimizer};
        if !gpu.is_cuda() {
            return Ok("self-test: no GPU launches to count".into());
        }
        let params = OPT_SIZES.iter().enumerate().map(|(i, &n)| leaf(&rnd(n, 1000 + i as u64), &[n], gpu)).collect::<Result<Vec<_>>>()?;
        for (i, p) in params.iter().enumerate() {
            p.set_grad(Some(Tensor::from_slice(&opt_grad(0, i), [OPT_SIZES[i]], gpu)?));
        }
        let mut opt = AdamW::new(params, AdamConfig::new(3e-3).with_weight_decay(0.1));
        opt.set_multi_tensor(true);
        g::reset_op_stats();
        g::set_op_attribution(true);
        let r = (|| -> Result<f64> {
            let _p = g::phase_scope("optimizer");
            let norm = {
                let _l = g::layer_scope("clip_grad");
                opt.clip_grad_norm_(1.0)?
            };
            let _l = g::layer_scope("adamw");
            opt.step()?;
            Ok(norm)
        })();
        g::set_op_attribution(false);
        r?;
        let mut seen: Vec<(String, String, u64)> = g::launch_stats()
            .iter()
            .filter(|(k, _)| k.event == g::GpuEvent::Launch)
            .map(|(k, c)| (k.layer.to_string(), k.op.to_string(), c.count))
            .collect();
        seen.sort();
        let want: Vec<(String, String, u64)> = [("adamw", "multi_adamw", 1), ("clip_grad", "multi_sumsq", 1), ("clip_grad", "multi_sumsq_final", 1)]
            .iter()
            .map(|(l, o, c)| (l.to_string(), o.to_string(), *c))
            .collect();
        let msg = format!("launches: {seen:?}");
        if seen == want { Ok(msg) } else { Err(opt_err(msg)) }
    });

    // (vi) Regression: no step writes into moments a caller still holds.
    // A state() taken after step 5 and held to the end: expected its m and
    // v bitwise unchanged by steps 6-10 (on both paths), and the final p,
    // m, v bitwise as the per-tensor path.
    h.check_ok("adamw multi: a held state() is not written by later steps", || {
        use ferrum::optim::{AdamConfig, AdamW, Optimizer};
        let host = |t: &Option<Tensor>| -> Result<Vec<f32>> { t.as_ref().map_or(Ok(Vec::new()), |t| t.to_vec::<f32>()) };
        let run = |multi: bool| -> Result<(OptRun, usize)> {
            let params = OPT_SIZES.iter().enumerate().map(|(i, &n)| leaf(&rnd(n, 1000 + i as u64), &[n], gpu)).collect::<Result<Vec<_>>>()?;
            let grads = OPT_SIZES.iter().enumerate().map(|(i, &n)| Tensor::from_slice(&opt_grad(0, i), [n], gpu)).collect::<Result<Vec<_>>>()?;
            let mut opt = AdamW::new(params.clone(), AdamConfig::new(3e-3).with_betas(0.9, 0.95).with_eps(1e-8).with_weight_decay(0.1));
            opt.set_multi_tensor(multi);
            let (mut held, mut snap) = (None, Vec::new());
            for s in 0..10 {
                for (p, g) in params.iter().zip(&grads) {
                    p.set_grad(Some(g.clone()));
                }
                opt.clip_grad_norm_(1e9)?;
                opt.step()?;
                if s == 4 {
                    let st = opt.state();
                    snap = st.m.iter().chain(&st.v).map(host).collect::<Result<Vec<_>>>()?;
                    held = Some(st);
                }
            }
            let st = held.expect("taken at step 5");
            let now = st.m.iter().chain(&st.v).map(host).collect::<Result<Vec<_>>>()?;
            let changed = snap.iter().flatten().zip(now.iter().flatten()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let end = opt.state();
            let r = OptRun {
                p: params.iter().map(|p| p.to_vec::<f32>()).collect::<Result<_>>()?,
                m: end.m.iter().map(host).collect::<Result<_>>()?,
                v: end.v.iter().map(host).collect::<Result<_>>()?,
                norms: Vec::new(),
                multi_launches: 0,
            };
            Ok((r, changed))
        };
        let (multi, changed_m) = run(true)?;
        let (comp, changed_c) = run(false)?;
        let (total, differ, msg) = opt_bits(&multi, &comp, false);
        let msg = format!("{msg}; held state values changed: multi {changed_m}, per-tensor {changed_c}");
        let ok = differ == 0 && total > 0 && changed_m == 0 && changed_c == 0;
        let msg = if gpu.is_cuda() { msg } else { format!("self-test: {msg}") };
        if ok { Ok(msg) } else { Err(opt_err(msg)) }
    });

    // ── Fused RoPE (perf-b10) ───────────────────────────────────────
    // Expected, stated before running:
    // (a) Finite inputs: RotaryEmbedding::apply (fused on CUDA) and
    //     apply_composed give the same bits for y and for dx (the gradient
    //     of weighted_sum(y)), on every shape and layout below. The one
    //     allowed difference is the sign of a zero: the composed matmul sums
    //     +-0 terms, so a zero is compared equal to a zero of either sign
    //     (such pairs are counted and printed). On the GPU the fused run
    //     must make exactly one rope and one rope_backward launch.
    // (b) Two fused runs: the same bits, zeros included.
    // (c) inf/NaN in x (forward) or in dy (backward, the kernel called
    //     directly): the fused result is compared with an f64 evaluation of
    //     the same formula from the same f32 inputs and tables. Expected:
    //     non-finite exactly where the f64 result is, with the same class
    //     (NaN, +inf, -inf); finite values within 2^-23 * (|x*c| + |r*s|)
    //     + 2^-148 of it (two rounded products and a rounded sum). The
    //     composed path is not compared: its matmul turns inf * 0 into NaN
    //     over the whole row, so it has more NaN (its count is printed).
    // (d) x not requiring grad: the output does not require grad and no
    //     rope_backward runs. (e) Under a "rope" layer scope around apply:
    //     launches rope 1 and rope_backward 1, and no cuBLAS call, mul_nd,
    //     mul_row or add_flat in that scope (the composed launches printed).
    {
        let rope = RotaryEmbedding::new(32, 10000.0)?;
        for b in [1usize, 3, 256] {
            for heads in [1usize, 4] {
                for t in [1usize, 2, 5, 128] {
                    let name = format!("rope fused vs composed [{b},{heads},{t},32] split_heads view: y, dx bitwise (zero sign ignored)");
                    h.check_ok(&name, || rope_vs_composed(&rope, RopeLayout::SplitHeads, [b, heads, t, 32], gpu));
                }
            }
        }
        for (label, layout, dims) in [
            ("contiguous", RopeLayout::Contiguous, [3usize, 4, 5, 32]),
            ("last axis strided (transposed)", RopeLayout::LastStrided, [3, 4, 5, 32]),
            ("offset view (narrow)", RopeLayout::Offset, [3, 4, 5, 32]),
            ("rank 3", RopeLayout::Contiguous, [1, 4, 5, 32]),
            ("rank 2", RopeLayout::Contiguous, [1, 1, 128, 32]),
        ] {
            let name = format!("rope fused vs composed {label} {dims:?}: y, dx bitwise (zero sign ignored)");
            let rank = match label { "rank 3" => 3, "rank 2" => 2, _ => 4 };
            h.check_ok(&name, || rope_vs_composed_rank(&rope, layout, dims, rank, gpu));
        }
        h.check_ok("rope fused [256,4,128,32]: two runs bit-identical (y, dx)", || {
            let a = rope_run(&rope, RopeLayout::SplitHeads, [256, 4, 128, 32], 4, gpu, false)?;
            let b = rope_run(&rope, RopeLayout::SplitHeads, [256, 4, 128, 32], 4, gpu, false)?;
            let same = |x: &[f32], y: &[f32]| x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            let (dy, ddx) = (same(&a.y, &b.y), same(&a.dx, &b.dx));
            let msg = format!("{} y and {} dx values, {dy} and {ddx} differ in bits", a.y.len(), a.dx.len());
            if dy == 0 && ddx == 0 && !a.y.is_empty() { Ok(msg) } else { Err(rope_err(msg)) }
        });
        h.check_ok("rope fused, inf/NaN in x: forward vs f64 (same non-finite places and classes)", || {
            rope_nonfinite(&rope, false, gpu)
        });
        h.check_ok("rope fused, inf/NaN in dy: backward vs f64 (same non-finite places and classes)", || {
            rope_nonfinite(&rope, true, gpu)
        });
        h.check_ok("rope, x not requiring grad: output without grad, no rope_backward launch", || {
            let x = Tensor::from_slice(&rnd(3 * 5 * 4 * 32, 31), [3, 5, 4, 32], gpu)?.permute(&[0, 2, 1, 3])?;
            let w = leaf(&rnd(3 * 4 * 5 * 32, 32), &[3, 4, 5, 32], gpu)?;
            let mut out_rg = true;
            let ev = launches_of(|| {
                forward_backward(|| {
                    let y = rope.apply(&x)?;
                    out_rg = y.requires_grad();
                    y.mul(&w)
                })
            })?;
            let count = |op: &str| -> u64 { ev.iter().filter(|e| e.0 == op).map(|e| e.2).sum() };
            let msg = format!("output requires grad: {out_rg}; rope {} and rope_backward {} launches; w grad present: {}", count("rope"), count("rope_backward"), w.grad().is_some());
            let launches_ok = !gpu.is_cuda() || (count("rope") == 1 && count("rope_backward") == 0);
            if !out_rg && launches_ok && w.grad().is_some() { Ok(msg) } else { Err(rope_err(msg)) }
        });
        h.check_ok("rope fused under a rope scope: rope + rope_backward only, no cuBLAS/mul_nd/mul_row/add_flat", || {
            if !gpu.is_cuda() {
                return Ok("self-test: no GPU launches to count".into());
            }
            let fused = rope_scope_launches(&rope, gpu, false)?;
            let composed = rope_scope_launches(&rope, gpu, true)?;
            let banned = |l: &[(String, String, u64)]| -> u64 {
                l.iter().filter(|(ev, op, _)| ev == "Cublas" || ["mul_nd", "mul_row", "add_flat"].contains(&op.as_str())).map(|e| e.2).sum()
            };
            let msg = format!("fused: {fused:?}; composed (for reference): {composed:?}");
            let want = vec![("Launch".to_string(), "rope".to_string(), 1), ("Launch".to_string(), "rope_backward".to_string(), 1)];
            if fused == want && banned(&fused) == 0 { Ok(msg) } else { Err(rope_err(msg)) }
        });
    }

    // ── Fused attention softmax (perf-b11) ──────────────────────────
    // y = softmax(x * scale + mask) over the last axis, scale = 1/sqrt(32)
    // (the language model's), mask None or [T, T]: -inf above the
    // diagonal, finite values in [-2, 2) on and below it. Expected, stated
    // before running:
    // (a) Finite inputs: ferrum_nn::attn_softmax (fused on CUDA) and
    //     attn_softmax_composed (mul_scalar, add, softmax) give the same
    //     bits for y and for dx (the gradient of weighted_sum(y)), every
    //     bit including the sign of zeros: the fused kernel does the same
    //     f32 operations in the same order (product and sum rounded on
    //     their own, the softmax kernel's reductions, then the backward's
    //     multiply by scale). Row lengths L = 1, 2, 5, 33, 127, 128, 129,
    //     1000, 4097 (warp kernel up to 1024, block kernel above); no mask
    //     on [1, L] (1 row) and [1024, L] (1024 rows); mask [L, L] on
    //     [1, L, L] (batch dim 1, L rows) and [B, L, L] with B =
    //     ceil(1024 / L) (at least 1024 rows; for L = 4097 that is B = 1,
    //     run once). On the GPU the fused run makes exactly one
    //     attn_softmax and one attn_softmax_backward launch, the composed
    //     run none.
    // (b) Non-finite inputs, [1, T, T] with T = 33 (warp kernel) and T =
    //     1029 (block kernel), composed and fused compared bit for bit, NaN
    //     encodings included (every NaN comes out of GPU arithmetic, which
    //     returns one canonical NaN; on the CPU self-test both sides are
    //     the same composed code). Rows: 0 fully masked (mask row all
    //     -inf): max = -inf, x - max = NaN, so y and dx all NaN; 1: one
    //     -inf in x at an unmasked place: that y is 0, the row finite; 2: a
    //     NaN in x: the sum is NaN, y and dx all NaN; 3: +inf in x at an
    //     unmasked place: max = +inf, inf - inf = NaN, y and dx all NaN; 4:
    //     +inf in x at a masked place: inf + -inf = NaN, which the max
    //     skips but the sum does not, so y and dx all NaN; the other rows
    //     finite. These classes are checked as well as the bits.
    // (c) Two fused runs on [64, 128, 128] with the mask: the same bits.
    // (d) Non-contiguous x (a transposed view of [B, L, T]): bitwise as in
    //     (a); the fused run makes one copy_strided (x made contiguous) and
    //     one attn_softmax forward, one attn_softmax_backward.
    // (e) A mask that requires grad: an error, on the fused and composed
    //     paths. x not requiring grad: the output does not require grad
    //     and no attn_softmax_backward runs.
    // (f) A mask of an unsupported shape ([1, L] broadcast rows, not
    //     [T, L]) takes the composed ops: mul_scalar, add_row, softmax, no
    //     attn_softmax.
    // (g) train_shakespeare's model (3 layers here), one train_step: in the
    //     attention scope attn_softmax 3 and attn_softmax_backward 3 (one
    //     each per layer), and mul_scalar, add_row, softmax and
    //     softmax_backward 0 (all launches of the scope printed).
    {
        let scale = 1.0 / (32f64).sqrt();
        for len in [1usize, 2, 5, 33, 127, 128, 129, 1000, 4097] {
            h.check_ok(&format!("attn_softmax fused vs composed L={len}, no mask, [1, {len}]: y, dx bitwise"), || {
                attn_vs_composed(&[1, len], false, scale, false, gpu)
            });
            h.check_ok(&format!("attn_softmax fused vs composed L={len}, no mask, [1024, {len}]: y, dx bitwise"), || {
                attn_vs_composed(&[1024, len], false, scale, false, gpu)
            });
            let big = 1024usize.div_ceil(len);
            for b in if big == 1 { vec![1] } else { vec![1, big] } {
                h.check_ok(
                    &format!("attn_softmax fused vs composed L={len}, mask [{len}, {len}], [{b}, {len}, {len}] ({} rows): y, dx bitwise", b * len),
                    || attn_vs_composed(&[b, len, len], true, scale, false, gpu),
                );
            }
        }
        for t in [33usize, 1029] {
            h.check_ok(&format!("attn_softmax fused vs composed, -inf/NaN/+inf rows and a fully masked row, [1, {t}, {t}]: bitwise, stated classes"), || {
                attn_nonfinite(t, scale, gpu)
            });
        }
        h.check_ok("attn_softmax fused [64, 128, 128] with mask: two runs bit-identical (y, dx)", || {
            let x = rnd(64 * 128 * 128, 0xa77e);
            let a = attn_run(&x, &[64, 128, 128], Some(&attn_mask(128)), scale, gpu, false, false)?;
            let b = attn_run(&x, &[64, 128, 128], Some(&attn_mask(128)), scale, gpu, false, false)?;
            let (dy, ddx) = (attn_bits(&a.y, &b.y), attn_bits(&a.dx, &b.dx));
            let msg = format!("{} y and {} dx values, {dy} and {ddx} differ in bits", a.y.len(), a.dx.len());
            if dy == 0 && ddx == 0 && !a.y.is_empty() { Ok(msg) } else { Err(attn_err(msg)) }
        });
        h.check_ok("attn_softmax fused vs composed, x a transposed (non-contiguous) view [3, 129, 129] with mask: y, dx bitwise", || {
            attn_vs_composed(&[3, 129, 129], true, scale, true, gpu)
        });
        h.check_ok("attn_softmax, a mask requiring grad: an error, fused and composed", || {
            let x = leaf(&rnd(2 * 5 * 5, 3), &[2, 5, 5], gpu)?;
            let m = leaf(&attn_mask(5), &[5, 5], gpu)?;
            let f = GradientTape::with_tape(|_| ferrum_nn::attn_softmax(&x, scale, Some(&m)));
            let c = GradientTape::with_tape(|_| ferrum_nn::attn_softmax_composed(&x, scale, Some(&m)));
            let msg = format!("fused: {:?}; composed: {:?}", f.as_ref().err().map(|e| e.to_string()), c.as_ref().err().map(|e| e.to_string()));
            if f.is_err() && c.is_err() { Ok(msg) } else { Err(attn_err(msg)) }
        });
        h.check_ok("attn_softmax, x not requiring grad: output without grad, no attn_softmax_backward launch", || {
            let x = Tensor::from_slice(&rnd(2 * 5 * 5, 4), [2, 5, 5], gpu)?;
            let m = Tensor::from_slice(&attn_mask(5), [5, 5], gpu)?;
            let w = leaf(&rnd(2 * 5 * 5, 5), &[2, 5, 5], gpu)?;
            let mut out_rg = true;
            let ev = launches_of(|| {
                forward_backward(|| {
                    let y = ferrum_nn::attn_softmax(&x, scale, Some(&m))?;
                    out_rg = y.requires_grad();
                    y.mul(&w)
                })
            })?;
            let count = |op: &str| -> u64 { ev.iter().filter(|e| e.0 == op).map(|e| e.2).sum() };
            let msg = format!(
                "output requires grad: {out_rg}; attn_softmax {} and attn_softmax_backward {} launches; w grad present: {}",
                count("attn_softmax"),
                count("attn_softmax_backward"),
                w.grad().is_some()
            );
            let launches_ok = !gpu.is_cuda() || (count("attn_softmax") == 1 && count("attn_softmax_backward") == 0);
            if !out_rg && launches_ok && w.grad().is_some() { Ok(msg) } else { Err(attn_err(msg)) }
        });
        h.check_ok("attn_softmax, mask [1, L] (not [T, L]): composed ops (mul_scalar, add_row, softmax), no attn_softmax", || {
            let x = Tensor::from_slice(&rnd(4 * 6 * 7, 6), [4, 6, 7], gpu)?;
            let m = Tensor::from_slice(&rnd(7, 7), [1, 7], gpu)?;
            let mut y = None;
            let ev = launches_of(|| {
                y = Some(ferrum_nn::attn_softmax(&x, scale, Some(&m))?);
                Ok(())
            })?;
            let c = ferrum_nn::attn_softmax_composed(&x, scale, Some(&m))?.to_vec::<f32>()?;
            let differ = attn_bits(&y.expect("ran").to_vec::<f32>()?, &c);
            let count = |op: &str| -> u64 { ev.iter().filter(|e| e.0 == op).map(|e| e.2).sum() };
            let msg = format!("launches {ev:?}; {differ} values differ from attn_softmax_composed");
            let launches_ok = !gpu.is_cuda()
                || (count("attn_softmax") == 0 && count("mul_scalar") == 1 && count("add_row") == 1 && count("softmax") == 1);
            if differ == 0 && launches_ok { Ok(msg) } else { Err(attn_err(msg)) }
        });
        h.check_ok("attn_softmax in train_shakespeare's model (3 layers), one step: attention scope attn_softmax 3, attn_softmax_backward 3, no mul_scalar/add_row/softmax/softmax_backward", || {
            attn_lm_scope(gpu)
        });
    }

    // ── Module::to_device on the nn layers ──────────────────────────
    for (name, m, x) in to_device_cases()? {
        h.check(&format!("to_device: {name}"), || moved_forward(m, &x, gpu));
    }
    h.check_ok("device(): parameters on two devices is an error", || {
        let w = Tensor::from_slice(&det(6, 28), [3, 2], gpu)?;
        let b = Tensor::from_slice(&det(2, 29), [2], Device::Cpu)?;
        let lin = Linear::from_weights(w, Some(b))?;
        match lin.device() {
            Err(e) => Ok(format!("{e}")),
            Ok(d) if gpu == Device::Cpu => Ok(format!("self-test: one device {d:?}")),
            Ok(d) => Err(FerrumError::InternalError { message: format!("mixed devices reported as {d:?}") }),
        }
    });

    // ── Per-step overhead fixes (counted, not timed) ────────────────
    h.check_ok("batched matmul: one cuBLAS call for the whole batch", || {
        use ferrum::core::gpu::{stats, GpuEvent};
        let a = Tensor::from_slice(&det(2 * 3 * 4 * 5, 30), [2, 3, 4, 5], gpu)?;
        let b = Tensor::from_slice(&det(2 * 3 * 5 * 6, 31), [2, 3, 5, 6], gpu)?;
        let before = stats();
        let _ = a.matmul(&b)?;
        let calls = (stats() - before).count(GpuEvent::Cublas);
        match (gpu, calls) {
            (Device::Cpu, _) => Ok("self-test: no cuBLAS on the CPU".into()),
            (_, 1) => Ok("1 call for 6 matrices".into()),
            (_, n) => Err(FerrumError::InternalError { message: format!("{n} cuBLAS calls for 6 matrices") }),
        }
    });
    h.check_ok("caching allocator: a repeated op makes no cuMemAlloc", || {
        use ferrum::core::gpu::{stats, GpuEvent};
        let x = Tensor::from_slice(&det(1000, 32), [10, 100], gpu)?;
        let _ = x.add(&x)?; // first output: may come from the driver
        let before = stats();
        for _ in 0..10 {
            let _ = x.add(&x)?;
        }
        let d = stats() - before;
        let (fresh, cached) = (d.count(GpuEvent::Alloc), d.count(GpuEvent::CachedAlloc));
        if gpu == Device::Cpu {
            Ok("self-test: no device memory on the CPU".into())
        } else if std::env::var("FERRUM_CUDA_CACHE").as_deref() == Ok("0") {
            Ok(format!("cache off (FERRUM_CUDA_CACHE=0): {fresh} cuMemAlloc"))
        } else if fresh == 0 && cached >= 10 {
            Ok(format!("10 outputs, {cached} from the cache, 0 cuMemAlloc"))
        } else {
            Err(FerrumError::InternalError { message: format!("{fresh} cuMemAlloc, {cached} cached for 10 outputs") })
        }
    });

    // ── Optimizer and checkpoint on GPU parameters ──────────────────
    h.group(&["adamw+clip: weight", "adamw+clip: bias", "adamw+clip: grad norms"], || {
        both(gpu, |d| adamw_run(d, 6, None))
    });
    h.group(&["checkpoint resume on GPU: weight", "checkpoint resume on GPU: bias", "checkpoint resume on GPU: grad norms"], || {
        let path = std::env::temp_dir().join(format!("ferrum_gpu_smoke_{}.ckpt", std::process::id()));
        let straight = adamw_run(gpu, 6, None)?;
        let resumed = adamw_run(gpu, 6, Some((3, path.clone())));
        let _ = std::fs::remove_file(&path);
        // Same ops on the same device: expected to match exactly.
        Ok(straight.into_iter().zip(resumed?).collect())
    });

    // ── train_shakespeare: 20 steps, GPU against CPU ────────────────
    shakespeare_steps(&mut h, gpu);
    retained_graph(&mut h, gpu);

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

// ── RoPE checks ─────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum RopeLayout {
    /// `[b, t, h, d]` stored, viewed `[b, h, t, d]` (CausalSelfAttention).
    SplitHeads,
    Contiguous,
    /// `[b, h, d, t]` stored, viewed through a transpose of the last two.
    LastStrided,
    /// Contiguous strides at element offset 1 (a narrowed buffer).
    Offset,
}

fn rope_err(m: String) -> FerrumError {
    FerrumError::InternalError { message: m }
}

/// One RoPE forward and backward (`weighted_sum`), fused when the device
/// allows (`composed` false) or always composed. Values are logical-order
/// `[.., t, d]` for y, storage order of the leaf for dx.
struct RopeOut {
    y: Vec<f32>,
    dx: Vec<f32>,
    rope_launches: (u64, u64),
}

fn rope_run(rope: &RotaryEmbedding, layout: RopeLayout, dims: [usize; 4], rank: usize, dev: Device, composed: bool) -> Result<RopeOut> {
    let [b, h, t, d] = dims;
    let n = b * h * t * d;
    let vals = rnd(n, 0x5eed + n as u64);
    let shape: Vec<usize> = dims[4 - rank..].to_vec();
    // The leaf; the view of it (permute, transpose) is taken on the tape.
    let base = match layout {
        RopeLayout::SplitHeads => leaf(&vals, &[b, t, h, d], dev)?,
        RopeLayout::Contiguous => leaf(&vals, &shape, dev)?,
        RopeLayout::LastStrided => leaf(&vals, &[b, h, d, t], dev)?,
        RopeLayout::Offset => {
            // The view itself is the leaf (narrow has no backward).
            let mut p = vec![0.5f32];
            p.extend_from_slice(&vals);
            Tensor::from_slice(&p, [p.len()], dev)?.narrow(0, 1, n)?.reshape(shape.clone())?.with_requires_grad(true)
        }
    };
    let view = |base: &Tensor| -> Result<Tensor> {
        match layout {
            RopeLayout::SplitHeads => base.permute(&[0, 2, 1, 3]),
            RopeLayout::LastStrided => base.transpose(2, 3),
            RopeLayout::Contiguous | RopeLayout::Offset => Ok(base.clone()),
        }
    };
    let mut y = None;
    let ev = launches_of(|| {
        y = Some(forward_backward(|| {
            let x = view(&base)?;
            if composed { rope.apply_composed(&x) } else { rope.apply(&x) }
        })?);
        Ok(())
    })?;
    let count = |op: &str| -> u64 { ev.iter().filter(|e| e.0 == op).map(|e| e.2).sum() };
    Ok(RopeOut {
        y: y.expect("ran").contiguous()?.to_vec::<f32>()?,
        dx: grad(&base, "x")?.contiguous()?.to_vec::<f32>()?,
        rope_launches: (count("rope"), count("rope_backward")),
    })
}

/// Bits compared with +0 == -0: (differing, zero-sign-only pairs).
fn rope_bits(a: &[f32], b: &[f32]) -> (usize, usize) {
    let (mut differ, mut zsign) = (0, 0);
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            if *x == 0.0 && *y == 0.0 {
                zsign += 1;
            } else {
                differ += 1;
            }
        }
    }
    (differ + a.len().abs_diff(b.len()), zsign)
}

fn rope_vs_composed(rope: &RotaryEmbedding, layout: RopeLayout, dims: [usize; 4], gpu: Device) -> Result<String> {
    rope_vs_composed_rank(rope, layout, dims, 4, gpu)
}

fn rope_vs_composed_rank(rope: &RotaryEmbedding, layout: RopeLayout, dims: [usize; 4], rank: usize, gpu: Device) -> Result<String> {
    let f = rope_run(rope, layout, dims, rank, gpu, false)?;
    let c = rope_run(rope, layout, dims, rank, gpu, true)?;
    let (yd, yz) = rope_bits(&f.y, &c.y);
    let (dd, dz) = rope_bits(&f.dx, &c.dx);
    let msg = format!(
        "y {} values: {yd} differ, {yz} zero-sign only; dx {} values: {dd} differ, {dz} zero-sign only; fused run: rope {} rope_backward {} launches",
        f.y.len(),
        f.dx.len(),
        f.rope_launches.0,
        f.rope_launches.1
    );
    let fused_ran = !gpu.is_cuda() || f.rope_launches == (1, 1);
    let msg = if gpu.is_cuda() { msg } else { format!("self-test: {msg}") };
    if yd == 0 && dd == 0 && !f.y.is_empty() && fused_ran { Ok(msg) } else { Err(rope_err(msg)) }
}

/// inf and NaN in the input of the fused forward (or backward) on
/// `[3, 4, 5, 32]` (split_heads view for the forward), against f64.
fn rope_nonfinite(rope: &RotaryEmbedding, backward: bool, gpu: Device) -> Result<String> {
    if !gpu.is_cuda() {
        return Ok("self-test: the fused kernel runs only on CUDA".into());
    }
    let (b, h, t, d) = (3usize, 4usize, 5usize, 32usize);
    let half = d / 2;
    // Logical [b, h, t, d] values; the specials sit at t = 0 (sin = 0, cos
    // = 1) and t = 3, in both halves.
    let mut v = rnd(b * h * t * d, 77);
    let at = |bi: usize, hi: usize, ti: usize, di: usize| ((bi * h + hi) * t + ti) * d + di;
    v[at(0, 1, 0, 3)] = f32::INFINITY;
    v[at(1, 2, 3, 20)] = f32::NEG_INFINITY;
    v[at(2, 3, 3, 5)] = f32::NAN;
    let (cos, sin) = rope.cos_sin(t)?;
    let (cv, sv) = (cos.to_vec::<f32>()?, sin.to_vec::<f32>()?);
    let got = if backward {
        let dy = Tensor::from_slice(&v, [b, h, t, d], gpu)?;
        dy.cuda_rope(&cos.to_device(gpu)?, &sin.to_device(gpu)?, true)?.to_vec::<f32>()?
    } else {
        // stored [b, t, h, d], viewed [b, h, t, d]
        let mut stored = vec![0f32; v.len()];
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    for di in 0..d {
                        stored[((bi * t + ti) * h + hi) * d + di] = v[at(bi, hi, ti, di)];
                    }
                }
            }
        }
        let x = Tensor::from_slice(&stored, [b, t, h, d], gpu)?.permute(&[0, 2, 1, 3])?;
        let composed = rope.apply_composed(&x)?.to_vec::<f32>()?;
        let cn = composed.iter().filter(|x| !x.is_finite()).count();
        let y = rope.apply(&x)?.to_vec::<f32>()?;
        println!("     (composed forward: {cn} non-finite of {})", composed.len());
        y
    };
    let (mut bad, mut nonfinite, mut worst) = (0usize, 0usize, 0f64);
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    let lo = di < half;
                    let pd = if lo { di + half } else { di - half };
                    let (x, xp) = (v[at(bi, hi, ti, di)] as f64, v[at(bi, hi, ti, pd)] as f64);
                    let c = cv[ti * d + di] as f64;
                    let (a, r) = if backward {
                        let m = xp * sv[ti * d + pd] as f64;
                        (x * c, if lo { m } else { -m })
                    } else {
                        let rr = if lo { -xp } else { xp };
                        (x * c, rr * sv[ti * d + di] as f64)
                    };
                    let refv = a + r;
                    let g = got[at(bi, hi, ti, di)] as f64;
                    if !refv.is_finite() {
                        nonfinite += 1;
                        let same = (refv.is_nan() && g.is_nan()) || refv == g;
                        if !same {
                            bad += 1;
                        }
                    } else {
                        let bound = 2f64.powi(-23) * (a.abs() + r.abs()) + 2f64.powi(-148);
                        let e = (g - refv).abs();
                        if !(e <= bound) {
                            bad += 1;
                        }
                        if bound > 0.0 {
                            worst = worst.max(e / bound);
                        }
                    }
                }
            }
        }
    }
    let msg = format!(
        "{} values, {nonfinite} non-finite in the f64 result, {bad} not matching (class or bound 2^-23*(|x*c|+|r*s|)+2^-148), worst err/bound {worst:.3}",
        got.len()
    );
    if bad == 0 && nonfinite > 0 { Ok(msg) } else { Err(rope_err(msg)) }
}

/// Launches and cuBLAS calls attributed to a "rope" layer scope opened
/// around `apply` (fused) or `apply_composed`, forward and backward of
/// weighted_sum on a split_heads view [3, 4, 5, 32]: (event, op, count).
fn rope_scope_launches(rope: &RotaryEmbedding, gpu: Device, composed: bool) -> Result<Vec<(String, String, u64)>> {
    use ferrum::core::gpu as g;
    let base = leaf(&rnd(3 * 5 * 4 * 32, 41), &[3, 5, 4, 32], gpu)?;
    g::reset_op_stats();
    g::set_op_attribution(true);
    let r = forward_backward(|| {
        let x = base.permute(&[0, 2, 1, 3])?;
        let _l = g::layer_scope("rope");
        if composed { rope.apply_composed(&x) } else { rope.apply(&x) }
    });
    g::set_op_attribution(false);
    r?;
    let mut v: Vec<(String, String, u64)> = g::launch_stats()
        .iter()
        .filter(|(k, _)| k.layer == "rope" && matches!(k.event, g::GpuEvent::Launch | g::GpuEvent::Cublas))
        .map(|(k, c)| (format!("{:?}", k.event), k.op.to_string(), c.count))
        .collect();
    v.sort();
    v.dedup_by(|a, b| {
        if a.0 == b.0 && a.1 == b.1 {
            b.2 += a.2;
            true
        } else {
            false
        }
    });
    Ok(v)
}

// ── Fused attention softmax checks ──────────────────────────────────

fn attn_err(m: String) -> FerrumError {
    FerrumError::InternalError { message: m }
}

/// `[t, t]` mask: -inf above the diagonal, finite values in [-2, 2) on and
/// below it.
fn attn_mask(t: usize) -> Vec<f32> {
    let v = rnd(t * t, 0x3a5c + t as u64);
    (0..t * t).map(|i| if i % t > i / t { f32::NEG_INFINITY } else { 2.0 * v[i] }).collect()
}

/// Values differing in bits (NaN encodings count) plus any length difference.
fn attn_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len())
}

struct AttnOut {
    y: Vec<f32>,
    dx: Vec<f32>,
    launches: Vec<(String, String, u64)>,
}

impl AttnOut {
    fn count(&self, op: &str) -> u64 {
        self.launches.iter().filter(|e| e.0 == op).map(|e| e.2).sum()
    }
}

/// One attention softmax forward and backward (`weighted_sum`) of `x`
/// (logical `shape`, values in logical order), fused when the device allows
/// (`composed` false) or always composed. `transposed`: the leaf is stored
/// with the last two dims swapped and viewed through a transpose. dx in the
/// leaf's storage order.
fn attn_run(x: &[f32], shape: &[usize], mask: Option<&[f32]>, scale: f64, dev: Device, composed: bool, transposed: bool) -> Result<AttnOut> {
    let r = shape.len();
    let base = if transposed {
        let (q, l) = (shape[r - 2], shape[r - 1]);
        let outer = x.len() / (q * l);
        let mut stored = vec![0f32; x.len()];
        for o in 0..outer {
            for i in 0..q {
                for j in 0..l {
                    stored[o * q * l + j * q + i] = x[o * q * l + i * l + j];
                }
            }
        }
        let mut sshape = shape.to_vec();
        sshape.swap(r - 2, r - 1);
        leaf(&stored, &sshape, dev)?
    } else {
        leaf(x, shape, dev)?
    };
    let m = match mask {
        Some(m) => Some(Tensor::from_slice(m, [shape[r - 2], shape[r - 1]], dev)?),
        None => None,
    };
    let mut y = None;
    let launches = launches_of(|| {
        y = Some(forward_backward(|| {
            let xv = if transposed { base.transpose(-1, -2)? } else { base.clone() };
            if composed {
                ferrum_nn::attn_softmax_composed(&xv, scale, m.as_ref())
            } else {
                ferrum_nn::attn_softmax(&xv, scale, m.as_ref())
            }
        })?);
        Ok(())
    })?;
    Ok(AttnOut {
        y: y.expect("ran").contiguous()?.to_vec::<f32>()?,
        dx: grad(&base, "x")?.contiguous()?.to_vec::<f32>()?,
        launches,
    })
}

/// Expectation (a) or (d): fused vs composed bit for bit, and the launches.
fn attn_vs_composed(shape: &[usize], masked: bool, scale: f64, transposed: bool, gpu: Device) -> Result<String> {
    let n: usize = shape.iter().product();
    let x: Vec<f32> = rnd(n, 0xa110 + n as u64).iter().map(|v| 8.0 * v).collect();
    let mask = masked.then(|| attn_mask(shape[shape.len() - 1]));
    let f = attn_run(&x, shape, mask.as_deref(), scale, gpu, false, transposed)?;
    let c = attn_run(&x, shape, mask.as_deref(), scale, gpu, true, transposed)?;
    let (yd, dd) = (attn_bits(&f.y, &c.y), attn_bits(&f.dx, &c.dx));
    let nonfinite = f.y.iter().chain(&f.dx).filter(|v| !v.is_finite()).count();
    let msg = format!(
        "y {} values: {yd} differ; dx {} values: {dd} differ; {nonfinite} non-finite; fused run: attn_softmax {} attn_softmax_backward {} copy_strided {}; composed run: attn_softmax {} softmax {}",
        f.y.len(),
        f.dx.len(),
        f.count("attn_softmax"),
        f.count("attn_softmax_backward"),
        f.count("copy_strided"),
        c.count("attn_softmax"),
        c.count("softmax")
    );
    let launches_ok = !gpu.is_cuda()
        || (f.count("attn_softmax") == 1
            && f.count("attn_softmax_backward") == 1
            && f.count("softmax") == 0
            && f.count("mul_scalar") == 0
            && c.count("attn_softmax") == 0
            && c.count("softmax") == 1
            && (!transposed || f.count("copy_strided") >= 1));
    let msg = if gpu.is_cuda() { msg } else { format!("self-test: {msg}") };
    if yd == 0 && dd == 0 && nonfinite == 0 && !f.y.is_empty() && launches_ok { Ok(msg) } else { Err(attn_err(msg)) }
}

/// Expectation (b): the special rows of `[1, t, t]`, fused vs composed.
fn attn_nonfinite(t: usize, scale: f64, gpu: Device) -> Result<String> {
    let mut x: Vec<f32> = rnd(t * t, 0xbad + t as u64).iter().map(|v| 8.0 * v).collect();
    let mut mask = attn_mask(t);
    // Row 0 fully masked.
    for j in 0..t {
        mask[j] = f32::NEG_INFINITY;
    }
    // Row r's unmasked places are j <= r; put the specials there (or above).
    x[t] = f32::NEG_INFINITY; // row 1, j 0 (unmasked)
    x[2 * t + 1] = f32::NAN; // row 2, j 1
    x[3 * t + 2] = f32::INFINITY; // row 3, j 2 (unmasked)
    x[4 * t + 4 + 1] = f32::INFINITY; // row 4, j 5 (masked)
    let f = attn_run(&x, &[1, t, t], Some(&mask), scale, gpu, false, false)?;
    let c = attn_run(&x, &[1, t, t], Some(&mask), scale, gpu, true, false)?;
    let (yd, dd) = (attn_bits(&f.y, &c.y), attn_bits(&f.dx, &c.dx));
    // Stated classes: rows 0, 2, 3, 4 all NaN in y and dx; the rest finite;
    // y = 0 exactly at row 1, j 0.
    let row = |v: &[f32], r: usize| v[r * t..(r + 1) * t].to_vec();
    let mut class_bad = Vec::new();
    for (name, v) in [("y", &f.y), ("dx", &f.dx)] {
        for r in 0..t {
            let want_nan = [0, 2, 3, 4].contains(&r);
            let ok = if want_nan { row(v, r).iter().all(|e| e.is_nan()) } else { row(v, r).iter().all(|e| e.is_finite()) };
            if !ok {
                class_bad.push(format!("{name} row {r}"));
            }
        }
    }
    if f.y[t] != 0.0 {
        class_bad.push(format!("y[1][0] = {} (want 0)", f.y[t]));
    }
    let nan_bits: std::collections::BTreeSet<u32> = f.y.iter().chain(&f.dx).chain(&c.y).chain(&c.dx).filter(|v| v.is_nan()).map(|v| v.to_bits()).collect();
    let msg = format!(
        "y {} values: {yd} differ in bits; dx {} values: {dd} differ in bits; NaN encodings seen {:x?}; class mismatches {class_bad:?}; fused attn_softmax {} attn_softmax_backward {}",
        f.y.len(),
        f.dx.len(),
        nan_bits,
        f.count("attn_softmax"),
        f.count("attn_softmax_backward")
    );
    let launches_ok = !gpu.is_cuda() || (f.count("attn_softmax") == 1 && f.count("attn_softmax_backward") == 1);
    if yd == 0 && dd == 0 && class_bad.is_empty() && launches_ok { Ok(msg) } else { Err(attn_err(msg)) }
}

/// Expectation (g): one train_step of the language model with 3 layers,
/// launches attributed to the attention scope.
fn attn_lm_scope(gpu: Device) -> Result<String> {
    use ferrum::core::gpu as g;
    use ferrum::data::text::{split_by_position, CharTokenizer, Tokenizer};
    use ferrum_examples::lm::{LmConfig, Trainer};
    if !gpu.is_cuda() {
        return Ok("self-test: no GPU launches to count".into());
    }
    let text = smoke_text();
    let tok = CharTokenizer::from_text(&text);
    let ids = tok.encode(&text)?;
    let (train, _) = split_by_position(&ids, 0.9);
    let layers = 3;
    let cfg = LmConfig {
        vocab: tok.vocab_size(),
        d_model: 32,
        n_layers: layers,
        n_heads: 2,
        hidden: 64,
        seq_len: 32,
        batch: 4,
        grad_accum: 1,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 5,
        total_steps: 20,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        grad_clip: 1.0,
        init_seed: 1,
        data_seed: 2,
    };
    let mut t = Trainer::new_on(cfg, train, gpu)?;
    g::reset_op_stats();
    g::set_op_attribution(true);
    let r = t.train_step();
    g::set_op_attribution(false);
    r?;
    let mut v: Vec<(String, String, u64)> = g::launch_stats()
        .iter()
        .filter(|(k, _)| k.layer == "attention" && matches!(k.event, g::GpuEvent::Launch | g::GpuEvent::Cublas))
        .map(|(k, c)| (format!("{:?}", k.event), k.op.to_string(), c.count))
        .collect();
    v.sort();
    v.dedup_by(|a, b| {
        if a.0 == b.0 && a.1 == b.1 {
            b.2 += a.2;
            true
        } else {
            false
        }
    });
    let count = |op: &str| -> u64 { v.iter().filter(|e| e.0 == "Launch" && e.1 == op).map(|e| e.2).sum() };
    let banned: u64 = ["mul_scalar", "add_row", "softmax", "softmax_backward"].iter().map(|op| count(op)).sum();
    let msg = format!("attention scope: {v:?}");
    let l = layers as u64;
    if count("attn_softmax") == l && count("attn_softmax_backward") == l && banned == 0 { Ok(msg) } else { Err(attn_err(msg)) }
}
