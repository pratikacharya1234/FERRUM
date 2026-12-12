//! `ferrum_core::gpu::GpuBackend` implementation.
//!
//! This is the bridge that makes `Tensor` ops on `Device::Cuda` execute on
//! the GPU: element-wise and reduction ops run NVRTC-compiled kernels
//! (`kernel_launch`), matmul runs cuBLAS SGEMM. Errors
//! propagate — there are no CPU fallbacks on this path; if a kernel or
//! library is unavailable the tensor op fails loudly.
//!
//! Call [`register_gpu_backend`] once at startup (before any CUDA tensor
//! compute) to install it.
//!
//! # FP32 matmul precision
//!
//! `Tensor::matmul` on CUDA computes in full FP32 by default, like PyTorch
//! (`torch.backends.cuda.matmul.allow_tf32 = False`), so GPU results match
//! the CPU path to FP32 rounding. TF32 Tensor Cores (compute capability
//! 8.0+: inputs rounded to a 10-bit mantissa, FP32 accumulation, several
//! times faster) are opt-in: call [`set_allow_tf32`]`(true)` or set
//! `FERRUM_ALLOW_TF32=1`. Up to 0.5.0 the backend always called
//! `enable_tf32`, which set the deprecated `CUBLAS_TENSOR_OP_MATH` mode.

use std::sync::atomic::{AtomicI32, AtomicU8, Ordering};
use std::sync::Arc;

use once_cell::sync::OnceCell;

use ferrum_core::gpu::{GpuActivation, GpuBackend, GpuBinaryOp, GpuScalarOp, GpuUnaryOp};

use crate::cublas::{CublasHandle, CUBLAS_DEFAULT_MATH, CUBLAS_TF32_TENSOR_OP_MATH};
use crate::cuda_device::CudaDevice;
use crate::kernel_launch;

/// cuBLAS handle for device 0, created once. Handle creation costs
/// milliseconds; per-matmul creation would dominate small GEMMs.
static CUBLAS: OnceCell<Result<CublasHandle, String>> = OnceCell::new();

fn cublas() -> Result<&'static CublasHandle, String> {
    CUBLAS
        .get_or_init(|| {
            let device = CudaDevice::new(0).map_err(|e| format!("CudaDevice::new(0): {e}"))?;
            CublasHandle::new(Arc::new(device)).map_err(|e| format!("cublasCreate: {e}"))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// 0: not decided yet (read `FERRUM_ALLOW_TF32`), 1: full FP32, 2: TF32.
static TF32: AtomicU8 = AtomicU8::new(0);
/// Math mode last set on the shared handle; -1 before the first matmul.
static APPLIED_MATH_MODE: AtomicI32 = AtomicI32::new(-1);

/// Let `Tensor::matmul` on CUDA use TF32 Tensor Cores (`true`) or keep full
/// FP32 (`false`, the default). Takes effect at the next matmul.
pub fn set_allow_tf32(allow: bool) {
    TF32.store(if allow { 2 } else { 1 }, Ordering::Relaxed);
}

/// Whether `Tensor::matmul` on CUDA may use TF32: the last
/// [`set_allow_tf32`] value, else `FERRUM_ALLOW_TF32=1`, else `false`.
pub fn allow_tf32() -> bool {
    match TF32.load(Ordering::Relaxed) {
        0 => {
            let allow = std::env::var("FERRUM_ALLOW_TF32").as_deref() == Ok("1");
            let _ = TF32.compare_exchange(0, if allow { 2 } else { 1 }, Ordering::Relaxed, Ordering::Relaxed);
            TF32.load(Ordering::Relaxed) == 2
        }
        v => v == 2,
    }
}

/// The shared handle, with the math mode [`allow_tf32`] asks for.
fn cublas_for_matmul() -> Result<&'static CublasHandle, String> {
    let handle = cublas()?;
    let mode = if allow_tf32() { CUBLAS_TF32_TENSOR_OP_MATH } else { CUBLAS_DEFAULT_MATH };
    if APPLIED_MATH_MODE.load(Ordering::Relaxed) != mode {
        handle.set_math_mode(mode).map_err(|e| e.to_string())?;
        APPLIED_MATH_MODE.store(mode, Ordering::Relaxed);
    }
    Ok(handle)
}

pub struct CudaComputeBackend;

impl GpuBackend for CudaComputeBackend {
    fn matmul_f32(
        &self,
        a: u64,
        b: u64,
        c: u64,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let handle = cublas_for_matmul()?;
        ferrum_core::gpu::record_op_desc(ferrum_core::gpu::GpuEvent::Cublas, "gemm", 0, || Some(gemm_desc(1, m, k, n)), || handle
            .sgemm(
                false,
                false,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a,
                k as i32,
                b,
                n as i32,
                0.0,
                c,
                n as i32,
            ))
            .map_err(|e| format!("cublasSgemm: {e}"))
    }

    fn matmul_batched_f32(
        &self,
        a: u64,
        b: u64,
        c: u64,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let as_i32 = |v: usize, what: &str| i32::try_from(v).map_err(|_| format!("{what} {v} exceeds i32"));
        let handle = cublas_for_matmul()?;
        let (bi, mi, ki, ni) = (as_i32(batch, "batch")?, as_i32(m, "m")?, as_i32(k, "k")?, as_i32(n, "n")?);
        ferrum_core::gpu::record_op_desc(ferrum_core::gpu::GpuEvent::Cublas, "gemm_batched", 0, || Some(gemm_desc(batch, m, k, n)), || {
            handle.sgemm_strided_batched(
                mi,
                ni,
                ki,
                1.0,
                a,
                (m * k) as i64,
                b,
                (k * n) as i64,
                0.0,
                c,
                (m * n) as i64,
                bi,
            )
        })
        .map_err(|e| format!("cublasSgemmStridedBatched: {e}"))
    }

    fn supports_gemm_strided(&self) -> bool {
        true
    }

    fn gemm_strided_f32(
        &self,
        a: ferrum_core::gpu::GemmOperand,
        b: ferrum_core::gpu::GemmOperand,
        c: u64,
        stride_c: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let i32_of = |v: usize, what: &str| i32::try_from(v).map_err(|_| format!("{what} {v} exceeds i32"));
        let i64_of = |v: usize, what: &str| i64::try_from(v).map_err(|_| format!("{what} {v} exceeds i64"));
        let (mi, ki, ni, bi) = (i32_of(m, "m")?, i32_of(k, "k")?, i32_of(n, "n")?, i32_of(batch, "batch")?);
        let (lda, ldb) = (i32_of(a.ld, "lda")?, i32_of(b.ld, "ldb")?);
        let handle = cublas_for_matmul()?;
        let desc = || Some(gemm_strided_desc(&a, &b, stride_c, batch, m, k, n));
        if batch == 1 {
            return ferrum_core::gpu::record_op_desc(ferrum_core::gpu::GpuEvent::Cublas, "gemm", 0, desc, || {
                handle.sgemm(a.trans, b.trans, mi, ni, ki, 1.0, a.ptr, lda, b.ptr, ldb, 0.0, c, ni)
            })
            .map_err(|e| format!("cublasSgemm: {e}"));
        }
        let (sa, sb, sc) = (i64_of(a.batch_stride, "stride_a")?, i64_of(b.batch_stride, "stride_b")?, i64_of(stride_c, "stride_c")?);
        ferrum_core::gpu::record_op_desc(ferrum_core::gpu::GpuEvent::Cublas, "gemm_batched", 0, desc, || {
            handle.sgemm_strided_batched_ex(a.trans, b.trans, mi, ni, ki, 1.0, a.ptr, lda, sa, b.ptr, ldb, sb, 0.0, c, ni, sc, bi)
        })
        .map_err(|e| format!("cublasSgemmStridedBatched: {e}"))
    }

    fn binary_f32(
        &self,
        a: u64,
        b: u64,
        out: u64,
        dims: &[usize],
        a_strides: &[usize],
        b_strides: &[usize],
        op: GpuBinaryOp,
    ) -> Result<(), String> {
        // Contiguous same-shape inputs (both `Tensor::cuda_binary` and
        // `cuda_binary_inplace` come through here) take the flat kernel;
        // broadcast and strided views take the broadcast path (row, column
        // or general kernel after coalescing; the old strided kernel is its
        // fallback).
        if kernel_launch::flat_binary_applies(op as u32, dims, a_strides, b_strides) {
            return kernel_launch::launch_flat_binary(a, b, out, op as u32, dims, a_strides, b_strides)
                .map_err(|e| format!("flat_binary_kernel: {e}"));
        }
        kernel_launch::launch_broadcast_binary(a, b, out, op as u32, dims, a_strides, b_strides)
            .map_err(|e| format!("broadcast binary kernel: {e}"))
    }

    fn unary_f32(&self, input: u64, out: u64, n: usize, op: GpuUnaryOp) -> Result<(), String> {
        kernel_launch::launch_unary(input, out, op as u32, n as u32)
            .map_err(|e| format!("unary_kernel: {e}"))
    }

    fn scalar_f32(
        &self,
        input: u64,
        out: u64,
        n: usize,
        scalar: f32,
        op: GpuScalarOp,
    ) -> Result<(), String> {
        kernel_launch::launch_scalar(input, out, op as u32, scalar, n as u32)
            .map_err(|e| format!("scalar_kernel: {e}"))
    }

    fn reduce_sum_f32(&self, input: u64, out: u64, n: usize) -> Result<(), String> {
        kernel_launch::launch_reduce_sum(input, out, n as u32)
            .map_err(|e| format!("reduce_sum_kernel: {e}"))
    }

    fn reduce_sum_dim_f32(
        &self,
        input: u64,
        out: u64,
        pre: usize,
        axis: usize,
        post: usize,
    ) -> Result<(), String> {
        kernel_launch::launch_reduce_dim(input, out, pre as u32, axis as u32, post as u32)
            .map_err(|e| format!("reduce_dim_kernel: {e}"))
    }

    fn copy_strided_f32(
        &self,
        src: u64,
        dst: u64,
        dims: &[usize],
        src_strides: &[usize],
    ) -> Result<(), String> {
        kernel_launch::launch_strided_copy(src, dst, dims, src_strides)
            .map_err(|e| format!("strided_copy_kernel: {e}"))
    }

    fn softmax_f32(
        &self,
        input: u64,
        out: u64,
        outer: usize,
        dim: usize,
        inner: usize,
        log: bool,
    ) -> Result<(), String> {
        kernel_launch::launch_softmax(input, out, outer, dim, inner, log)
            .map_err(|e| format!("softmax_kernel: {e}"))
    }

    fn softmax_backward_f32(&self, y: u64, g: u64, dx: u64, rows: usize, len: usize) -> Result<(), String> {
        kernel_launch::launch_softmax_backward(y, g, dx, rows, len).map_err(|e| format!("softmax_backward: {e}"))
    }

    fn multi_sumsq_f32(
        &self,
        tab: u64,
        chunks: u64,
        nchunks: usize,
        partial: u64,
        out: u64,
        clip: u64,
        max_norm: f64,
        elements: u64,
    ) -> Result<(), String> {
        kernel_launch::launch_multi_sumsq(tab, chunks, nchunks, partial, out, clip, max_norm, elements)
            .map_err(|e| format!("multi_sumsq: {e}"))
    }

    fn multi_adamw_f32(
        &self,
        tab: u64,
        chunks: u64,
        nchunks: usize,
        clip: u64,
        s: ferrum_core::gpu::MtAdamwScalars,
        elements: u64,
    ) -> Result<(), String> {
        kernel_launch::launch_multi_adamw(tab, chunks, nchunks, clip, s, elements).map_err(|e| format!("multi_adamw: {e}"))
    }

    fn attn_softmax_f32(&self, x: u64, mask: u64, y: u64, rows: usize, len: usize, mask_rows: usize, scale: f32) -> Result<(), String> {
        kernel_launch::launch_attn_softmax(x, mask, y, rows, len, mask_rows, scale).map_err(|e| format!("attn_softmax: {e}"))
    }

    fn attn_softmax_backward_f32(&self, y: u64, g: u64, dx: u64, rows: usize, len: usize, scale: f32) -> Result<(), String> {
        kernel_launch::launch_attn_softmax_backward(y, g, dx, rows, len, scale).map_err(|e| format!("attn_softmax_backward: {e}"))
    }

    fn rope_f32(&self, x: u64, cos: u64, sin: u64, y: u64, dims: [usize; 4], strides: [i64; 4], backward: bool) -> Result<(), String> {
        kernel_launch::launch_rope(x, cos, sin, y, dims, strides, backward).map_err(|e| format!("rope: {e}"))
    }

    fn rms_norm_f32(&self, x: u64, w: u64, y: u64, rstd: u64, rows: usize, len: usize, eps: f32) -> Result<(), String> {
        kernel_launch::launch_rms_norm(x, w, y, rstd, rows, len, eps).map_err(|e| format!("rms_norm: {e}"))
    }

    fn rms_norm_backward_f32(
        &self,
        x: u64,
        w: u64,
        g: u64,
        rstd: u64,
        dx: u64,
        part: u64,
        dw: u64,
        rows: usize,
        len: usize,
    ) -> Result<(), String> {
        kernel_launch::launch_rms_norm_backward(x, w, g, rstd, dx, part, dw, rows, len)
            .map_err(|e| format!("rms_norm_backward: {e}"))
    }

    fn activation_f32(&self, input: u64, out: u64, deriv: u64, n: usize, op: GpuActivation) -> Result<(), String> {
        kernel_launch::launch_activation(input, out, deriv, op as u32, n)
            .map_err(|e| format!("activation_kernel: {e}"))
    }

    fn activation_backward_f32(&self, x: u64, grad: u64, out: u64, n: usize, op: GpuActivation) -> Result<(), String> {
        kernel_launch::launch_activation_backward(x, grad, out, op as u32, n)
            .map_err(|e| format!("activation_backward_kernel: {e}"))
    }

    fn relu_backward_f32(&self, x: u64, grad: u64, out: u64, n: usize) -> Result<(), String> {
        kernel_launch::launch_relu_backward(x, grad, out, n)
            .map_err(|e| format!("relu_backward_kernel: {e}"))
    }

    fn embedding_f32(
        &self,
        weight: u64,
        idx: u64,
        out: u64,
        rows: usize,
        num: usize,
        dim: usize,
        status: u64,
    ) -> Result<(), String> {
        kernel_launch::launch_embedding(weight, idx, out, rows, num, dim, status)
            .map_err(|e| format!("embedding_kernel: {e}"))
    }

    fn embedding_backward_f32(
        &self,
        grad: u64,
        idx: u64,
        out: u64,
        rows: usize,
        num: usize,
        dim: usize,
        padding: Option<usize>,
    ) -> Result<(), String> {
        let padding = padding.map_or(-1, |p| p as i64);
        kernel_launch::launch_embedding_backward(grad, idx, out, rows, num, dim, padding)
            .map_err(|e| format!("embedding_backward_kernel: {e}"))
    }
}

/// Install the CUDA compute backend as the process-wide GPU backend.
///
/// Returns true if this call installed it (false if one was already
/// registered). Safe to call multiple times.
pub fn register_gpu_backend() -> bool {
    ferrum_core::gpu::register_gpu_backend(Box::new(CudaComputeBackend))
}

/// Attribution of a [`GpuBackend::gemm_strided_f32`] call. Flags: the
/// transpose of each operand in row-major terms (`NN`, `NT`, `TN`, `TT`;
/// `T` = read as the transpose of its stored matrix), the leading dimensions
/// and, when batched, the batch strides of A, B and C in elements.
fn gemm_strided_desc(
    a: &ferrum_core::gpu::GemmOperand,
    b: &ferrum_core::gpu::GemmOperand,
    stride_c: usize,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> ferrum_core::gpu::LaunchDesc {
    let t = |x: bool| if x { 'T' } else { 'N' };
    let mut flags = format!("{}{},lda={},ldb={}", t(a.trans), t(b.trans), a.ld, b.ld);
    if batch > 1 {
        flags.push_str(&format!(",bs={}/{}/{}", a.batch_stride, b.batch_stride, stride_c));
    }
    ferrum_core::gpu::LaunchDesc { flags, ..gemm_desc(batch, m, k, n) }
}

/// Attribution description of `batch` row-major `[m,k] @ [k,n]` products:
/// reads both operands, writes the result.
fn gemm_desc(batch: usize, m: usize, k: usize, n: usize) -> ferrum_core::gpu::LaunchDesc {
    ferrum_core::gpu::LaunchDesc {
        sig: if batch == 1 { format!("[{m},{k}]@[{k},{n}]") } else { format!("{batch}x[{m},{k}]@[{k},{n}]") },
        flags: "contig".into(),
        bytes: 4 * batch as u64 * (m * k + k * n + m * n) as u64,
    }
}
