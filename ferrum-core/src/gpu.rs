//! GPU compute backend interface.
//!
//! `ferrum-core` cannot depend on `ferrum-cuda` (which depends on this
//! crate), so GPU compute is reached through a registered trait object:
//! `ferrum-cuda` implements [`GpuBackend`] and installs it with
//! [`register_gpu_backend`] at startup. Tensor ops on `Device::Cuda`
//! dispatch through [`backend`]; if no backend is registered the op
//! returns a loud error instead of silently computing on the CPU.
//!
//! Contract for all methods:
//! - f32 elements only; `dtype` gating happens in the tensor layer.
//! - Pointers are CUDA device addresses with any element offset already
//!   applied by the caller.
//! - Output buffers are contiguous and sized for the full result.
//! - Strided inputs describe (dims, strides) in *elements*; a stride of 0
//!   broadcasts that dimension.
//! - Errors are strings; the tensor layer wraps them in `FerrumError`.

use std::sync::OnceLock;

/// Element-wise binary op codes (match the CUDA kernel's switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuBinaryOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
}

/// Element-wise unary op codes (match the CUDA kernel's switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuUnaryOp {
    Neg = 0,
    Exp = 1,
    Log = 2,
    Sqrt = 3,
    Abs = 4,
    Relu = 5,
    Sigmoid = 6,
    Tanh = 7,
}

/// Scalar broadcast op codes (match the CUDA kernel's switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuScalarOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Pow = 4,
}

/// Activations with a fused derivative (match the CUDA kernel's switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuActivation {
    /// Exact (erf) GELU.
    Gelu = 0,
    Silu = 1,
}

/// Compute backend for `Device::Cuda` tensors.
pub trait GpuBackend: Send + Sync {
    /// Row-major matmul: `c[m,n] = a[m,k] @ b[k,n]`, all contiguous.
    /// `batch` contiguous row-major matmuls: matrix `i` of `a` (`m×k`), `b`
    /// (`k×n`) and `c` (`m×n`) starts `i·m·k`, `i·k·n`, `i·m·n` elements in.
    /// The default runs [`Self::matmul_f32`] per matrix; a backend should
    /// override it with one batched call.
    #[allow(clippy::too_many_arguments)]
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
        for i in 0..batch as u64 {
            self.matmul_f32(
                a + i * (m * k * 4) as u64,
                b + i * (k * n * 4) as u64,
                c + i * (m * n * 4) as u64,
                m,
                k,
                n,
            )?;
        }
        Ok(())
    }

    fn matmul_f32(
        &self,
        a: u64,
        b: u64,
        c: u64,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String>;

    /// Strided/broadcast element-wise binary op into a contiguous output
    /// of shape `dims`.
    fn binary_f32(
        &self,
        a: u64,
        b: u64,
        out: u64,
        dims: &[usize],
        a_strides: &[usize],
        b_strides: &[usize],
        op: GpuBinaryOp,
    ) -> Result<(), String>;

    /// Element-wise unary op over `n` contiguous elements.
    fn unary_f32(&self, input: u64, out: u64, n: usize, op: GpuUnaryOp) -> Result<(), String>;

    /// Element-wise op with a scalar over `n` contiguous elements.
    fn scalar_f32(
        &self,
        input: u64,
        out: u64,
        n: usize,
        scalar: f32,
        op: GpuScalarOp,
    ) -> Result<(), String>;

    /// Sum of `n` contiguous elements into a single f32 at `out`.
    fn reduce_sum_f32(&self, input: u64, out: u64, n: usize) -> Result<(), String>;

    /// Sum along the middle axis of a contiguous `[pre, axis, post]` view:
    /// `out[pre, post] = sum_axis(input)`.
    fn reduce_sum_dim_f32(
        &self,
        input: u64,
        out: u64,
        pre: usize,
        axis: usize,
        post: usize,
    ) -> Result<(), String>;

    /// Materialize a strided view (`dims` + `src_strides`, in elements)
    /// into a contiguous buffer of shape `dims`.
    fn copy_strided_f32(
        &self,
        src: u64,
        dst: u64,
        dims: &[usize],
        src_strides: &[usize],
    ) -> Result<(), String>;

    /// Softmax (or log-softmax when `log`) along the middle axis of a
    /// contiguous `[outer, dim, inner]` input.
    fn softmax_f32(
        &self,
        input: u64,
        out: u64,
        outer: usize,
        dim: usize,
        inner: usize,
        log: bool,
    ) -> Result<(), String>;

    /// `op` over `n` contiguous elements into `out`, and its local
    /// derivative into `deriv` unless `deriv` is 0.
    fn activation_f32(&self, input: u64, out: u64, deriv: u64, n: usize, op: GpuActivation) -> Result<(), String>;

    /// ReLU backward over `n` contiguous elements: `out = x > 0 ? grad : 0`.
    fn relu_backward_f32(&self, x: u64, grad: u64, out: u64, n: usize) -> Result<(), String>;

    /// Embedding lookup: `out[r, :] = weight[idx[r], :]` for `rows` I64
    /// indices into a contiguous `[num, dim]` weight. An index outside
    /// `0..num` writes a zero row and, unless `status` is 0, sets the u32 at
    /// `status` to 1.
    #[allow(clippy::too_many_arguments)]
    fn embedding_f32(
        &self,
        weight: u64,
        idx: u64,
        out: u64,
        rows: usize,
        num: usize,
        dim: usize,
        status: u64,
    ) -> Result<(), String>;

    /// Embedding weight gradient: `out` (`[num, dim]`) is overwritten with
    /// the `[rows, dim]` gradient scatter-added by index. The `padding` row
    /// (if any) and out-of-range indices get no gradient.
    #[allow(clippy::too_many_arguments)]
    fn embedding_backward_f32(
        &self,
        grad: u64,
        idx: u64,
        out: u64,
        rows: usize,
        num: usize,
        dim: usize,
        padding: Option<usize>,
    ) -> Result<(), String>;
}

static GPU_BACKEND: OnceLock<Box<dyn GpuBackend>> = OnceLock::new();

/// Install the process-wide GPU backend. The first registration wins;
/// later calls are ignored (returns false).
pub fn register_gpu_backend(backend: Box<dyn GpuBackend>) -> bool {
    GPU_BACKEND.set(backend).is_ok()
}

/// The registered GPU backend, if any.
pub fn backend() -> Option<&'static dyn GpuBackend> {
    GPU_BACKEND.get().map(|b| b.as_ref())
}

// ── Call counters and the profiling mode ──────────────────────────────

/// A kind of CUDA call counted by [`stats`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuEvent {
    /// `cuLaunchKernel` (an NVRTC kernel: elementwise, softmax, embedding...).
    Launch = 0,
    /// A cuBLAS GEMM call.
    Cublas = 1,
    /// `cuMemAlloc` (a new device buffer from the driver).
    Alloc = 2,
    /// `cuMemFree`. The driver may synchronize the device here.
    Free = 3,
    /// `cuMemcpyHtoD`.
    HostToDevice = 4,
    /// `cuMemcpyDtoH`. Blocks the host until the device has finished.
    DeviceToHost = 5,
    /// `cuMemcpyDtoD`.
    DeviceToDevice = 6,
    /// `cuMemset`.
    Memset = 7,
    /// An explicit `cuCtxSynchronize`/`cuStreamSynchronize`.
    Sync = 8,
    /// A `dlopen`+`dlsym` made to find a driver function for one call.
    SymbolLookup = 9,
    /// An allocation served from the caching allocator (no `cuMemAlloc`).
    CachedAlloc = 10,
}

/// Number of [`GpuEvent`] kinds.
pub const N_EVENTS: usize = 11;
/// Display names, indexed by `GpuEvent as usize`.
pub const EVENT_NAMES: [&str; N_EVENTS] = [
    "kernel launches", "cuBLAS calls", "cuMemAlloc", "cuMemFree", "copies H2D", "copies D2H",
    "copies D2D", "memsets", "explicit syncs", "dlopen/dlsym lookups", "cached allocs",
];

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static COUNTS: [AtomicU64; N_EVENTS] = [ZERO; N_EVENTS];
static BYTES: [AtomicU64; N_EVENTS] = [ZERO; N_EVENTS];
static NANOS: [AtomicU64; N_EVENTS] = [ZERO; N_EVENTS];
/// 0: read `FERRUM_GPU_PROFILE` on first use, 1: off, 2: on.
static PROFILING: AtomicU8 = AtomicU8::new(0);
static IN_TIMED: AtomicBool = AtomicBool::new(false);

/// Turn the profiling mode on or off. In profiling mode every counted call
/// synchronizes the device before and after itself, so the time recorded for
/// it includes the GPU work it queued (like `CUDA_LAUNCH_BLOCKING=1`). That
/// makes the program slower; use it to attribute time, not to measure speed.
/// Also enabled by `FERRUM_GPU_PROFILE=1`.
pub fn set_profiling(on: bool) {
    PROFILING.store(if on { 2 } else { 1 }, Relaxed);
}

/// Whether the profiling mode is on.
pub fn profiling() -> bool {
    match PROFILING.load(Relaxed) {
        0 => {
            let on = std::env::var("FERRUM_GPU_PROFILE").as_deref() == Ok("1");
            let _ = PROFILING.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed);
            PROFILING.load(Relaxed) == 2
        }
        v => v == 2,
    }
}

/// Count one `event` moving `bytes`, without running anything.
pub fn note(event: GpuEvent, bytes: usize) {
    COUNTS[event as usize].fetch_add(1, Relaxed);
    BYTES[event as usize].fetch_add(bytes as u64, Relaxed);
}

/// Count one `event` and run `call`, the CUDA call it stands for. In
/// profiling mode, also synchronize around it and add the elapsed time to the
/// event's total. A call made while another is being timed is counted but
/// not timed twice.
pub fn record<R>(event: GpuEvent, bytes: usize, call: impl FnOnce() -> R) -> R {
    note(event, bytes);
    if !profiling() || IN_TIMED.swap(true, Relaxed) {
        return call();
    }
    #[cfg(feature = "cuda")]
    crate::storage::cuda_synchronize();
    let start = std::time::Instant::now();
    let out = call();
    #[cfg(feature = "cuda")]
    crate::storage::cuda_synchronize();
    NANOS[event as usize].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    IN_TIMED.store(false, Relaxed);
    out
}

/// Totals of every [`GpuEvent`] since the process started. Subtract two
/// snapshots to get the calls made in between.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuStats {
    /// Calls per event, indexed by `GpuEvent as usize`.
    pub counts: [u64; N_EVENTS],
    /// Bytes per event (copies, allocations, memsets).
    pub bytes: [u64; N_EVENTS],
    /// Nanoseconds per event; nonzero only in profiling mode.
    pub nanos: [u64; N_EVENTS],
}

impl GpuStats {
    /// Calls of `event`.
    pub fn count(&self, event: GpuEvent) -> u64 {
        self.counts[event as usize]
    }
    /// Bytes moved or allocated by `event`.
    pub fn bytes(&self, event: GpuEvent) -> u64 {
        self.bytes[event as usize]
    }
    /// Time spent in `event` calls, in seconds (profiling mode only).
    pub fn seconds(&self, event: GpuEvent) -> f64 {
        self.nanos[event as usize] as f64 * 1e-9
    }
}

impl std::ops::Sub for GpuStats {
    type Output = GpuStats;
    fn sub(self, rhs: GpuStats) -> GpuStats {
        GpuStats {
            counts: std::array::from_fn(|i| self.counts[i].saturating_sub(rhs.counts[i])),
            bytes: std::array::from_fn(|i| self.bytes[i].saturating_sub(rhs.bytes[i])),
            nanos: std::array::from_fn(|i| self.nanos[i].saturating_sub(rhs.nanos[i])),
        }
    }
}

/// Snapshot of the counters.
pub fn stats() -> GpuStats {
    GpuStats {
        counts: std::array::from_fn(|i| COUNTS[i].load(Relaxed)),
        bytes: std::array::from_fn(|i| BYTES[i].load(Relaxed)),
        nanos: std::array::from_fn(|i| NANOS[i].load(Relaxed)),
    }
}

/// `(copies, bytes)` read from CUDA memory to the host so far, process-wide.
/// Take the difference around an op to see whether it left the device:
/// `gpu_smoke` does this to check that GPU ops make no host round trip.
pub fn device_to_host_transfers() -> (u64, u64) {
    let s = stats();
    (s.count(GpuEvent::DeviceToHost), s.bytes(GpuEvent::DeviceToHost))
}

/// Return every block held by the CUDA caching allocator to the driver
/// (`cuMemFree`); returns the bytes released. Tensors still alive keep their
/// memory. Without the `cuda` feature this does nothing.
pub fn empty_cache() -> u64 {
    #[cfg(feature = "cuda")]
    {
        crate::storage::cuda_empty_cache()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// Bytes of device memory parked in the CUDA caching allocator (freed by
/// tensors, kept for reuse).
pub fn cached_bytes() -> u64 {
    #[cfg(feature = "cuda")]
    {
        crate::storage::cuda_cache::cached_bytes()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// True once a GPU compute backend has been registered.
pub fn backend_registered() -> bool {
    GPU_BACKEND.get().is_some()
}
