//! GPU matmul throughput and accuracy, for comparison with
//! `gpu_matmul_bench.py` (PyTorch on the same GPU).
//!
//! ```sh
//! cargo run --release -p ferrum-examples --example gpu_matmul_bench
//! ```
//!
//! Modes:
//! - `f32`: `cublasSgemm`, math mode `CUBLAS_DEFAULT_MATH` (full FP32).
//! - `tf32`: `cublasSgemm`, math mode `CUBLAS_TF32_TENSOR_OP_MATH`.
//!   Needs compute capability 8.0 or newer, else `unsupported`.
//! - `tensor_f32`: `Tensor::matmul` on `Device::Cuda(0)`: the path training
//!   uses (cuBLAS SGEMM after `enable_tf32`, i.e. math mode 1), including
//!   output allocation. PyTorch has no matching mode.
//! - `f16`: `cublasGemmEx`, FP16 in and out, FP32 accumulation. Needs
//!   compute capability 7.0 or newer, else `unsupported`.
//!
//! Each timing is the median of runs after one warm-up, repeated until at
//! least 0.5 s and 3 runs have passed, with a device synchronize after
//! every run. Each mode's output is checked on 64 sampled elements against
//! an f64 reference: the error is |gpu - ref| / sum_k |a_ik * b_kj|.
//!
//! One line per (mode, shape):
//! `BENCH impl=ferrum mode=<mode> shape=<m>x<k>x<n> gflops=<g> max_err=<e> status=<ok|FAIL|unsupported>`
//!
//! Exit code: 0 when every line is `ok` or `unsupported`, 1 when any is
//! `FAIL`, 2 when there is no CUDA device.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrum::prelude::*;
use ferrum_cuda::{CublasHandle, CudaBuffer, CudaDevice};
use half::f16;

/// (m, k, n): A is [m, k], B is [k, n].
const SHAPES: [(usize, usize, usize); 5] = [
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    // CIFAR-10 example's first layer at batch 128.
    (128, 3072, 256),
];

const CUBLAS_DEFAULT_MATH: i32 = 0;
const CUBLAS_TF32_TENSOR_OP_MATH: i32 = 3;

fn tolerance(mode: &str) -> f64 {
    match mode {
        "f32" => 1e-4,
        _ => 1e-2,
    }
}

/// Deterministic values in [-1, 1).
fn fill(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn median_secs(mut run: impl FnMut() -> std::result::Result<(), String>) -> std::result::Result<f64, String> {
    run()?;
    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < 3 || start.elapsed() < Duration::from_millis(500) {
        let t = Instant::now();
        run()?;
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(times[times.len() / 2])
}

/// Max normalized error of `c` (row-major [m, n]) on 64 sampled elements.
fn max_err(a: &[f32], b: &[f32], c: &[f32], m: usize, k: usize, n: usize) -> f64 {
    let mut worst = 0.0f64;
    for s in 0..64usize {
        let i = (s * 7919) % m;
        let j = (s * 104_729) % n;
        let (mut exact, mut scale) = (0.0f64, 0.0f64);
        for p in 0..k {
            let prod = a[i * k + p] as f64 * b[p * n + j] as f64;
            exact += prod;
            scale += prod.abs();
        }
        let got = c[i * n + j] as f64;
        let err = if got.is_finite() { (got - exact).abs() / scale.max(1e-30) } else { f64::INFINITY };
        worst = worst.max(err);
    }
    worst
}

fn to_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn upload(dev: &Arc<CudaDevice>, bytes: &[u8]) -> std::result::Result<CudaBuffer, String> {
    let mut buf = CudaBuffer::new(dev.clone(), bytes.len()).map_err(|e| e.to_string())?;
    buf.copy_from_host(bytes).map_err(|e| e.to_string())?;
    Ok(buf)
}

/// Runs a raw cuBLAS mode; returns (seconds, output as f32).
fn run_cublas(
    dev: &Arc<CudaDevice>,
    mode: &str,
    a: &[f32],
    b: &[f32],
    (m, k, n): (usize, usize, usize),
) -> std::result::Result<(f64, Vec<f32>), String> {
    let handle = CublasHandle::new(dev.clone()).map_err(|e| e.to_string())?;
    let (mi, ki, ni) = (m as i32, k as i32, n as i32);
    if mode == "f16" {
        let ah: Vec<f16> = a.iter().map(|&x| f16::from_f32(x)).collect();
        let bh: Vec<f16> = b.iter().map(|&x| f16::from_f32(x)).collect();
        let (abuf, bbuf) = (upload(dev, to_bytes(&ah))?, upload(dev, to_bytes(&bh))?);
        let cbuf = CudaBuffer::new(dev.clone(), m * n * 2).map_err(|e| e.to_string())?;
        let secs = median_secs(|| {
            handle
                .gemm_f16(false, false, mi, ni, ki, 1.0, abuf.ptr(), ki, bbuf.ptr(), ni, 0.0, cbuf.ptr(), ni)
                .map_err(|e| e.to_string())?;
            dev.synchronize().map_err(|e| e.to_string())
        })?;
        let mut out = vec![f16::ZERO; m * n];
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * n * 2) };
        cbuf.copy_to_host(out_bytes).map_err(|e| e.to_string())?;
        return Ok((secs, out.iter().map(|x| x.to_f32()).collect()));
    }
    let math = if mode == "tf32" { CUBLAS_TF32_TENSOR_OP_MATH } else { CUBLAS_DEFAULT_MATH };
    handle.set_math_mode(math).map_err(|e| e.to_string())?;
    let (abuf, bbuf) = (upload(dev, to_bytes(a))?, upload(dev, to_bytes(b))?);
    let cbuf = CudaBuffer::new(dev.clone(), m * n * 4).map_err(|e| e.to_string())?;
    let secs = median_secs(|| {
        handle
            .sgemm(false, false, mi, ni, ki, 1.0, abuf.ptr(), ki, bbuf.ptr(), ni, 0.0, cbuf.ptr(), ni)
            .map_err(|e| e.to_string())?;
        dev.synchronize().map_err(|e| e.to_string())
    })?;
    let mut out = vec![0f32; m * n];
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, m * n * 4) };
    cbuf.copy_to_host(out_bytes).map_err(|e| e.to_string())?;
    Ok((secs, out))
}

/// Runs `Tensor::matmul` on `Device::Cuda(0)`.
fn run_tensor(a: &[f32], b: &[f32], (m, k, n): (usize, usize, usize)) -> std::result::Result<(f64, Vec<f32>), String> {
    let gpu = Device::Cuda(0);
    let at = Tensor::from_slice(a, [m, k], gpu).map_err(|e| e.to_string())?;
    let bt = Tensor::from_slice(b, [k, n], gpu).map_err(|e| e.to_string())?;
    let secs = median_secs(|| {
        at.matmul(&bt).map_err(|e| e.to_string())?;
        ferrum_cuda::synchronize().map_err(|e| e.to_string())
    })?;
    let out = at.matmul(&bt).and_then(|c| c.to_vec::<f32>()).map_err(|e| e.to_string())?;
    Ok((secs, out))
}

fn main() {
    let dev = match CudaDevice::new(0) {
        Ok(d) => Arc::new(d),
        Err(e) => {
            eprintln!("FAILED: no CUDA device: {e}");
            std::process::exit(2);
        }
    };
    ferrum_cuda::backend::register_gpu_backend();
    let props = dev.properties();
    let cc = (props.compute_major, props.compute_minor);
    println!("GPU: {} (compute capability {}.{})", dev.name(), cc.0, cc.1);

    let mut failed = 0usize;
    for (mi, &shape) in SHAPES.iter().enumerate() {
        let (m, k, n) = shape;
        let a = fill(m * k, 2 * mi as u64 + 1);
        let b = fill(k * n, 2 * mi as u64 + 2);
        let flops = 2.0 * (m * n * k) as f64;
        for mode in ["f32", "tf32", "tensor_f32", "f16"] {
            let label = format!("BENCH impl=ferrum mode={mode} shape={m}x{k}x{n}");
            let needs = match mode {
                "tf32" => Some((8, "TF32 needs compute capability 8.0+")),
                "f16" => Some((7, "FP16 Tensor Cores need compute capability 7.0+")),
                _ => None,
            };
            if let Some((major, why)) = needs {
                if cc.0 < major {
                    println!("{label} gflops=- max_err=- status=unsupported ({why})");
                    continue;
                }
            }
            let result = if mode == "tensor_f32" {
                run_tensor(&a, &b, shape)
            } else {
                run_cublas(&dev, mode, &a, &b, shape)
            };
            match result {
                Ok((secs, c)) => {
                    let err = max_err(&a, &b, &c, m, k, n);
                    let ok = err <= tolerance(mode);
                    if !ok {
                        failed += 1;
                    }
                    println!(
                        "{label} gflops={:.1} max_err={err:.2e} status={}",
                        flops / secs / 1e9,
                        if ok { "ok" } else { "FAIL" }
                    );
                }
                Err(e) => {
                    failed += 1;
                    println!("{label} gflops=- max_err=- status=FAIL ({e})");
                }
            }
        }
    }
    if failed > 0 {
        eprintln!("{failed} benchmark line(s) failed");
        std::process::exit(1);
    }
}
