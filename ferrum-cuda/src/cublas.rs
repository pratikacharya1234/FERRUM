//! Real cuBLAS integration for high-performance matrix multiplication.
//!
//! This module provides:
//! - cuBLAS handle management (create/destroy)
//! - `cublasSgemm` for FP32 matrix multiplication
//! - `cublasGemmEx` for FP16/BF16 Tensor Core acceleration
//! - Stream-based async execution
//!
//! Performance: ~50-100x faster than naive Rust matmul.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use crate::cuda_device::CudaDevice;
use crate::error::{CudaError, CudaResult};
use crate::stream::CudaStream;

// ── cuBLAS Driver API Function Types ──────────────────────────────────

type CublasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasSetStreamFn = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type CublasSetMathModeFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;

// SGEMM: C = alpha * A * B + beta * C
type CublasSgemmFn = unsafe extern "C" fn(
    *mut c_void,           // handle
    i32, i32,              // transa, transb (0 = no transpose)
    i32, i32, i32,         // m, n, k
    *const f32,            // alpha
    *const f32, i32,       // A, lda
    *const f32, i32,       // B, ldb
    *const f32,            // beta
    *mut f32, i32,         // C, ldc
) -> i32;

// SGEMM over `batch` matrices at fixed strides (in elements), one call.
type CublasSgemmStridedBatchedFn = unsafe extern "C" fn(
    *mut c_void,           // handle
    i32, i32,              // transa, transb
    i32, i32, i32,         // m, n, k
    *const f32,            // alpha
    *const f32, i32, i64,  // A, lda, strideA
    *const f32, i32, i64,  // B, ldb, strideB
    *const f32,            // beta
    *mut f32, i32, i64,    // C, ldc, strideC
    i32,                   // batchCount
) -> i32;

// GemmEx: Generic matmul with type support (FP16, BF16, TF32)
type CublasGemmExFn = unsafe extern "C" fn(
    *mut c_void,           // handle
    i32, i32,              // transa, transb
    i32, i32, i32,         // m, n, k
    *const c_void,         // alpha
    *const c_void,         // A
    i32,                   // Atype (CUDA_R_16F = 2, CUDA_R_32F = 0)
    i32,                   // lda
    *const c_void,         // B
    i32,                   // Btype
    i32,                   // ldb
    *const c_void,         // beta
    *mut c_void,           // C
    i32,                   // Ctype
    i32,                   // ldc
    i32,                   // compute type (CUBLAS_COMPUTE_32F = 1)
    i32,                   // algo (CUBLAS_GEMM_DEFAULT = -1)
) -> i32;

struct CublasFns {
    create: CublasCreateFn,
    destroy: CublasDestroyFn,
    set_stream: CublasSetStreamFn,
    set_math_mode: CublasSetMathModeFn,
    sgemm: CublasSgemmFn,
    sgemm_strided_batched: CublasSgemmStridedBatchedFn,
    gemm_ex: CublasGemmExFn,
    hgemm: CublasHgemmFn,
}

type CublasHgemmFn = unsafe extern "C" fn(
    *mut c_void,           // handle
    i32, i32,              // transa, transb
    i32, i32, i32,         // m, n, k
    *const c_void,         // alpha (__half)
    *const c_void,         // A
    i32,                   // lda
    *const c_void,         // B
    i32,                   // ldb
    *const c_void,         // beta (__half)
    *mut c_void,           // C
    i32,                   // ldc
) -> i32;

static CUBLAS_FNS: OnceLock<CudaResult<CublasFns>> = OnceLock::new();

fn get_cublas_fns() -> CudaResult<&'static CublasFns> {
    CUBLAS_FNS.get_or_init(|| {
        let lib_names = ["libcublas.so", "libcublas.so.12", "libcublas.so.11"];
        let mut lib = std::ptr::null_mut();
        for name in &lib_names {
            let c = std::ffi::CString::new(*name).unwrap();
            unsafe {
                lib = libc::dlopen(c.as_ptr(), libc::RTLD_NOW);
                if !lib.is_null() { break; }
            }
        }
        if lib.is_null() {
            return Err(CudaError::NotAvailable);
        }

        macro_rules! res {
            ($name:expr, $t:ty) => {{
                let c = std::ffi::CString::new($name).unwrap();
                let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
                if p.is_null() {
                    return Err(CudaError::NotAvailable);
                }
                unsafe { std::mem::transmute(p) }
            }};
        }

        Ok(CublasFns {
            create: res!("cublasCreate_v2", CublasCreateFn),
            destroy: res!("cublasDestroy_v2", CublasDestroyFn),
            set_stream: res!("cublasSetStream_v2", CublasSetStreamFn),
            set_math_mode: res!("cublasSetMathMode", CublasSetMathModeFn),
            sgemm: res!("cublasSgemm_v2", CublasSgemmFn),
            sgemm_strided_batched: res!("cublasSgemmStridedBatched", CublasSgemmStridedBatchedFn),
            gemm_ex: res!("cublasGemmEx", CublasGemmExFn),
            hgemm: res!("cublasHgemm", CublasHgemmFn),
        })
    }).as_ref().map_err(|e| e.clone())
}

// ═══════════════════════════════════════════════════════════════════════
// cuBLAS Handle
// ═══════════════════════════════════════════════════════════════════════

/// A cuBLAS handle for high-performance matrix operations.
///
/// The handle wraps cuBLAS's internal state and must be used from
/// a thread where the CUDA context is current.
#[derive(Debug)]
pub struct CublasHandle {
    /// cuBLAS handle pointer.
    handle: *mut c_void,
    /// Device this handle belongs to.
    device: Arc<CudaDevice>,
}

// SAFETY: cuBLAS handles are thread-safe when used with the correct CUDA context.
unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

/// `cublasMath_t`: FP32 GEMM in full FP32.
pub const CUBLAS_DEFAULT_MATH: i32 = 0;
/// `cublasMath_t`: FP32 GEMM on TF32 Tensor Cores (compute capability 8.0+).
pub const CUBLAS_TF32_TENSOR_OP_MATH: i32 = 3;

impl CublasHandle {
    /// Create a new cuBLAS handle via `cublasCreate`.
    pub fn new(device: Arc<CudaDevice>) -> CudaResult<Self> {
        device.set_current()?;

        let fns = get_cublas_fns()?;
        let mut handle: *mut c_void = std::ptr::null_mut();

        let result = unsafe { (fns.create)(&mut handle) };

        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasCreate failed: {result}"),
            });
        }

        Ok(Self { handle, device })
    }

    /// Set the cuBLAS stream for async operations.
    pub fn set_stream(&self, stream: &CudaStream) -> CudaResult<()> {
        let fns = get_cublas_fns()?;
        let result = unsafe { (fns.set_stream)(self.handle, stream.handle()) };

        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasSetStream failed: {result}"),
            });
        }
        Ok(())
    }

    /// Use TF32 Tensor Cores for FP32 GEMM (`CUBLAS_TF32_TENSOR_OP_MATH`,
    /// compute capability 8.0+): inputs rounded to a 10-bit mantissa, FP32
    /// accumulation.
    ///
    /// In 0.5.0 this set math mode 1 (`CUBLAS_TENSOR_OP_MATH`), which is
    /// deprecated since CUDA 11 and lets cuBLAS run FP32 GEMM with FP16
    /// down-conversion, and it ignored errors.
    pub fn enable_tf32(&self) -> CudaResult<()> {
        self.set_math_mode(CUBLAS_TF32_TENSOR_OP_MATH)
    }

    /// Set the cuBLAS math mode (`cublasSetMathMode`) and return its error.
    ///
    /// [`CUBLAS_DEFAULT_MATH`] (0): FP32 GEMM in full FP32.
    /// [`CUBLAS_TF32_TENSOR_OP_MATH`] (3): FP32 GEMM on TF32 Tensor Cores,
    /// compute capability 8.0+.
    pub fn set_math_mode(&self, mode: i32) -> CudaResult<()> {
        let fns = get_cublas_fns()?;
        let result = unsafe { (fns.set_math_mode)(self.handle, mode) };
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasSetMathMode({mode}) failed: {result}"),
            });
        }
        Ok(())
    }

    /// Get the raw cuBLAS handle.
    pub fn handle(&self) -> *mut c_void {
        self.handle
    }

    /// Get the device.
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
    }

    /// FP32 matrix multiplication: C = alpha * A * B + beta * C
    ///
    /// # Arguments
    /// * `m` - Rows of A and C
    /// * `n` - Columns of B and C
    /// * `k` - Columns of A and rows of B
    /// * `alpha` - Scalar multiplier for A*B
    /// * `a_ptr` - Device pointer to A (row-major, m×k)
    /// * `lda` - Leading dimension of A
    /// * `b_ptr` - Device pointer to B (row-major, k×n)
    /// * `ldb` - Leading dimension of B
    /// * `beta` - Scalar multiplier for C
    /// * `c_ptr` - Device pointer to C (row-major, m×n)
    /// * `ldc` - Leading dimension of C
    pub fn sgemm(
        &self,
        transa: bool,
        transb: bool,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a_ptr: u64,
        lda: i32,
        b_ptr: u64,
        ldb: i32,
        beta: f32,
        c_ptr: u64,
        ldc: i32,
    ) -> CudaResult<()> {
        let fns = get_cublas_fns()?;

        let transa_cublas = if transb { 1 } else { 0 };
        let transb_cublas = if transa { 1 } else { 0 };

        let result = unsafe {
            (fns.sgemm)(
                self.handle,
                transa_cublas,
                transb_cublas,
                n,
                m,
                k,
                &alpha,
                b_ptr as *const f32,
                ldb,
                a_ptr as *const f32,
                lda,
                &beta,
                c_ptr as *mut f32,
                ldc,
            )
        };

        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasSgemm failed: {result}"),
            });
        }
        Ok(())
    }

    /// `batch` row-major SGEMMs in one call: for each `i`,
    /// `C_i = alpha * A_i @ B_i + beta * C_i` with `A_i = a_ptr + i * stride_a`
    /// (strides in elements), `A_i` `m×k`, `B_i` `k×n`, `C_i` `m×n`, no
    /// transposes. Same operand order as [`Self::sgemm`]: cuBLAS is
    /// column-major, so it computes `C_iᵀ = B_iᵀ A_iᵀ`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided_batched(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a_ptr: u64,
        stride_a: i64,
        b_ptr: u64,
        stride_b: i64,
        beta: f32,
        c_ptr: u64,
        stride_c: i64,
        batch: i32,
    ) -> CudaResult<()> {
        let fns = get_cublas_fns()?;
        let result = unsafe {
            (fns.sgemm_strided_batched)(
                self.handle,
                0,
                0,
                n,
                m,
                k,
                &alpha,
                b_ptr as *const f32,
                n,
                stride_b,
                a_ptr as *const f32,
                k,
                stride_a,
                &beta,
                c_ptr as *mut f32,
                n,
                stride_c,
                batch,
            )
        };
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasSgemmStridedBatched failed: {result}"),
            });
        }
        Ok(())
    }

    /// [`Self::sgemm_strided_batched`] with transposes and leading dimensions,
    /// in the same row-major convention as [`Self::sgemm`]: `transa` means A
    /// (`m×k`) is stored as a row-major `k×m` matrix with row stride `lda`
    /// (so `lda >= m`), otherwise `m×k` with row stride `lda >= k`; likewise
    /// `transb` / `ldb` for B (`k×n`). C is row-major `m×n`, row stride `ldc`.
    /// Batch strides are in elements; 0 repeats the same matrix.
    ///
    /// Row-major to column-major: cuBLAS reads a buffer holding row-major
    /// `X[r×c]` (row stride `ld`) as the column-major `c×r` matrix `Xᵀ` with
    /// the same `ld`. The row-major product `C = op(A)·op(B)` is, transposed,
    /// `Cᵀ = op(B)ᵀ·op(A)ᵀ`, and `Cᵀ` (`n×m`, column-major, `ld = ldc`) is
    /// exactly the buffer of row-major C. So cuBLAS is called with the
    /// operands swapped (B first, then A), `m` and `n` swapped, and each
    /// operand's flag unchanged: a non-transposed A is seen as `Aᵀ` already
    /// (flag N), a transposed one (stored `k×m`) is seen as `A` and needs
    /// flag T to give `Aᵀ`; the same for B.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided_batched_ex(
        &self,
        transa: bool,
        transb: bool,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a_ptr: u64,
        lda: i32,
        stride_a: i64,
        b_ptr: u64,
        ldb: i32,
        stride_b: i64,
        beta: f32,
        c_ptr: u64,
        ldc: i32,
        stride_c: i64,
        batch: i32,
    ) -> CudaResult<()> {
        let fns = get_cublas_fns()?;
        let result = unsafe {
            (fns.sgemm_strided_batched)(
                self.handle,
                transb as i32,
                transa as i32,
                n,
                m,
                k,
                &alpha,
                b_ptr as *const f32,
                ldb,
                stride_b,
                a_ptr as *const f32,
                lda,
                stride_a,
                &beta,
                c_ptr as *mut f32,
                ldc,
                stride_c,
                batch,
            )
        };
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasSgemmStridedBatched failed: {result}"),
            });
        }
        Ok(())
    }

    /// Generic matrix multiplication with type support.
    ///
    /// Supports FP32, FP16, BF16 via Tensor Cores.
    ///
    /// # Type Constants
    /// * `CUDA_R_32F = 0` - FP32
    /// * `CUDA_R_16F = 2` - FP16
    /// * `CUDA_R_16BF = 6` - BF16 (CUDA 11+)
    /// * `CUBLAS_COMPUTE_32F = 68` - FP32 accumulation
    /// * `CUBLAS_COMPUTE_32F_FAST_16F = 74` - FP32 accumulation, FP16 Tensor Core math
    ///
    /// Row-major, like [`Self::sgemm`]: A is `m×k` (`lda`), B is `k×n`
    /// (`ldb`), C is `m×n` (`ldc`). cuBLAS is column-major, so this computes
    /// `Cᵀ = Bᵀ·Aᵀ` (B and A swapped, `n` and `m` swapped). In 0.5.0 it
    /// passed the operands unswapped: square shapes gave `B·A`, and
    /// 128×3072×256 was rejected (`ldb` = 256 < `k` = 3072).
    ///
    /// The algorithm is fixed to `CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99`
    /// (deprecated in CUDA 12, still accepted). An earlier note here said it
    /// beat `CUBLAS_GEMM_DEFAULT` on an A100; that has not been reproduced.
    pub fn gemm_ex(
        &self,
        transa: bool,
        transb: bool,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a_ptr: u64,
        a_type: i32,
        lda: i32,
        b_ptr: u64,
        b_type: i32,
        ldb: i32,
        beta: *const c_void,
        c_ptr: u64,
        c_type: i32,
        ldc: i32,
        compute_type: i32,
    ) -> CudaResult<()> {
        let fns = get_cublas_fns()?;

        let transa_cublas = if transb { 1 } else { 0 };
        let transb_cublas = if transa { 1 } else { 0 };

        let result = unsafe {
            (fns.gemm_ex)(
                self.handle,
                transa_cublas,
                transb_cublas,
                n,
                m,
                k,
                alpha,
                b_ptr as *const c_void,
                b_type,
                ldb,
                a_ptr as *const c_void,
                a_type,
                lda,
                beta,
                c_ptr as *mut c_void,
                c_type,
                ldc,
                compute_type,
                99, // CUBLAS_GEMM_DEFAULT_TENSOR_OP — best observed on A100
            )
        };

        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasGemmEx failed: {result}"),
            });
        }
        Ok(())
    }

    /// FP16 matmul using Tensor Cores.
    ///
    /// Row-major (see [`Self::gemm_ex`]). FP16 inputs and output, FP32
    /// accumulation (`CUBLAS_COMPUTE_32F`), on Tensor Cores where available.
    ///
    /// In 0.5.0 this used `CUBLAS_COMPUTE_32F_FAST_16F`, which cuBLAS
    /// documents for FP32 inputs only.
    pub fn gemm_f16(
        &self,
        transa: bool,
        transb: bool,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a_ptr: u64,
        lda: i32,
        b_ptr: u64,
        ldb: i32,
        beta: f32,
        c_ptr: u64,
        ldc: i32,
    ) -> CudaResult<()> {
        self.gemm_ex(
            transa,
            transb,
            m,
            n,
            k,
            &alpha as *const f32 as *const c_void,
            a_ptr,
            2, // CUDA_R_16F
            lda,
            b_ptr,
            2, // CUDA_R_16F
            ldb,
            &beta as *const f32 as *const c_void,
            c_ptr,
            2, // CUDA_R_16F (output in FP16, matching what callers allocate)
            ldc,
            68, // CUBLAS_COMPUTE_32F: FP32 accumulation
        )
    }

    /// FP16 matmul using cublasHgemm (simpler API, FP16 in → FP16 out).
    ///
    /// Row-major (see [`Self::gemm_ex`]). Half-precision alpha/beta and
    /// output, half-precision accumulation.
    pub fn hgemm(
        &self,
        transa: bool,
        transb: bool,
        m: i32,
        n: i32,
        k: i32,
        alpha: u16,          // half-precision alpha as raw bits
        a_ptr: u64,
        lda: i32,
        b_ptr: u64,
        ldb: i32,
        beta: u16,           // half-precision beta as raw bits
        c_ptr: u64,
        ldc: i32,
    ) -> CudaResult<()> {
        let fns = get_cublas_fns()?;

        let transa_cublas = if transb { 1 } else { 0 };
        let transb_cublas = if transa { 1 } else { 0 };

        let result = unsafe {
            (fns.hgemm)(
                self.handle,
                transa_cublas,
                transb_cublas,
                n,
                m,
                k,
                &alpha as *const u16 as *const c_void,
                b_ptr as *const c_void,
                ldb,
                a_ptr as *const c_void,
                lda,
                &beta as *const u16 as *const c_void,
                c_ptr as *mut c_void,
                ldc,
            )
        };

        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cublasHgemm failed: {result}"),
            });
        }
        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if self.device.set_current().is_ok() {
                if let Ok(fns) = get_cublas_fns() {
                    unsafe { (fns.destroy)(self.handle); };
                }
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Convenience Functions
// ═══════════════════════════════════════════════════════════════════════

/// High-performance FP32 matmul using cuBLAS.
///
/// Computes C = A * B where A is (m×k) and B is (k×n), result C is (m×n).
/// All matrices are row-major.
pub fn cublas_matmul_f32(
    device: &Arc<CudaDevice>,
    a_ptr: u64,
    b_ptr: u64,
    c_ptr: u64,
    m: i32,
    n: i32,
    k: i32,
    stream: Option<&CudaStream>,
) -> CudaResult<()> {
    let handle = CublasHandle::new(device.clone())?;

    if let Some(s) = stream {
        handle.set_stream(s)?;
    }

    // TF32 on compute capability 8.0+; older GPUs keep full FP32.
    let _ = handle.enable_tf32();

    handle.sgemm(
        false, false,
        m, n, k,
        1.0,    // alpha
        a_ptr, k, // A is m×k, lda = k
        b_ptr, n, // B is k×n, ldb = n
        0.0,    // beta
        c_ptr, n, // C is m×n, ldc = n
    )
}

/// High-performance FP16 matmul using Tensor Cores.
pub fn cublas_matmul_f16(
    device: &Arc<CudaDevice>,
    a_ptr: u64,
    b_ptr: u64,
    c_ptr: u64,
    m: i32,
    n: i32,
    k: i32,
    stream: Option<&CudaStream>,
) -> CudaResult<()> {
    let handle = CublasHandle::new(device.clone())?;

    if let Some(s) = stream {
        handle.set_stream(s)?;
    }

    handle.gemm_f16(
        false, false,
        m, n, k,
        1.0,
        a_ptr, k,
        b_ptr, n,
        0.0,
        c_ptr, n,
    )
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_memory::CudaBuffer;
    use std::sync::Arc;

    #[test]
    fn test_cublas_handle_creation() {
        let Some(device) = crate::cuda_device::test_gpu::device() else { return };
        let device = Arc::new(device);
        let handle = CublasHandle::new(device).unwrap();
        assert!(!handle.handle().is_null());
    }

    #[test]
    fn test_cublas_sgemm_when_gpu_available() {
        let Some(device) = crate::cuda_device::test_gpu::device() else { return };
        let device = Arc::new(device);

        // A = [1, 2; 3, 4] (2×2)
        let a_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        // B = [5, 6; 7, 8] (2×2)
        let b_data: Vec<f32> = vec![5.0, 6.0, 7.0, 8.0];
        // Expected C = A*B = [19, 22; 43, 50]

        let mut a_buf = CudaBuffer::new(device.clone(), 4 * 4).unwrap();
        let mut b_buf = CudaBuffer::new(device.clone(), 4 * 4).unwrap();
        let c_buf = CudaBuffer::new(device.clone(), 4 * 4).unwrap();

        // Convert f32 to bytes for copy
        let a_bytes: Vec<u8> = a_data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_data.iter().flat_map(|x| x.to_le_bytes()).collect();
        a_buf.copy_from_host(&a_bytes).unwrap();
        b_buf.copy_from_host(&b_bytes).unwrap();

        let handle = CublasHandle::new(device.clone()).unwrap();
        handle.sgemm(
            false, false,
            2, 2, 2,
            1.0,
            a_buf.ptr(), 2,
            b_buf.ptr(), 2,
            0.0,
            c_buf.ptr(), 2,
        ).unwrap();

        let mut c_bytes = vec![0u8; 16];
        c_buf.copy_to_host(&mut c_bytes).unwrap();
        let mut c_data = Vec::with_capacity(4);
        for i in 0..4 {
            let bytes = [c_bytes[i*4], c_bytes[i*4+1], c_bytes[i*4+2], c_bytes[i*4+3]];
            c_data.push(f32::from_le_bytes(bytes));
        }

        assert!((c_data[0] - 19.0).abs() < 0.01);
        assert!((c_data[1] - 22.0).abs() < 0.01);
        assert!((c_data[2] - 43.0).abs() < 0.01);
        assert!((c_data[3] - 50.0).abs() < 0.01);
    }
}
