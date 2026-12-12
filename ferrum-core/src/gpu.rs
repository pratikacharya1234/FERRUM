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

/// One operand of [`GpuBackend::gemm_strided_f32`]: a batch of row-major
/// `rows×cols` matrices (`rows×cols` is `m×k` for `a`, `k×n` for `b`) read
/// from device memory without a copy.
///
/// - `trans == false`: element `(i, j)` of matrix `t` is at
///   `ptr + (t·batch_stride + i·ld + j)·4`; needs `ld >= cols`.
/// - `trans == true`: the matrix is the transpose of a stored row-major
///   `cols×rows` one: `(i, j)` is at `ptr + (t·batch_stride + j·ld + i)·4`;
///   needs `ld >= rows`.
///
/// `ptr` already includes the view offset. `batch_stride` may be 0 (the
/// same matrix for every batch entry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmOperand {
    pub ptr: u64,
    pub trans: bool,
    pub ld: usize,
    pub batch_stride: usize,
}

/// Compute backend for `Device::Cuda` tensors.
pub trait GpuBackend: Send + Sync {
    /// Whether [`Self::gemm_strided_f32`] is implemented. When false, matmul
    /// makes its operands contiguous and calls [`Self::matmul_f32`] /
    /// [`Self::matmul_batched_f32`].
    fn supports_gemm_strided(&self) -> bool {
        false
    }

    /// `batch` row-major products `C_t[m,n] = A_t[m,k] @ B_t[k,n]` with each
    /// operand read through its own layout ([`GemmOperand`]); `C_t` is
    /// contiguous `m×n` at `c + t·stride_c·4`. One cuBLAS call.
    #[allow(clippy::too_many_arguments)]
    fn gemm_strided_f32(
        &self,
        a: GemmOperand,
        b: GemmOperand,
        c: u64,
        stride_c: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let _ = (a, b, c, stride_c, batch, m, k, n);
        Err("gemm_strided_f32 is not implemented by this backend".into())
    }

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

    /// Softmax backward over the last axis of contiguous `[rows, len]`
    /// tensors in one call: `dx = y * (g - sum(g * y))` per row, from the
    /// softmax output `y` and the output gradient `g`. A backend without it
    /// returns an error and the caller composes the primitive ops.
    fn softmax_backward_f32(&self, y: u64, g: u64, dx: u64, rows: usize, len: usize) -> Result<(), String> {
        let _ = (y, g, dx, rows, len);
        Err("softmax_backward_f32 not implemented by this backend".into())
    }

    /// Fused attention softmax over the last axis of contiguous `[rows,
    /// len]` `x`, one launch: `y = softmax(x * scale + mask)` per row, the
    /// product and the sum each rounded to f32 (no FMA), then the reductions
    /// of [`Self::softmax_f32`] on the last axis. `mask` 0 means no mask;
    /// otherwise a contiguous `[mask_rows, len]` table, row `r` of `x` using
    /// mask row `r % mask_rows`.
    #[allow(clippy::too_many_arguments)]
    fn attn_softmax_f32(&self, x: u64, mask: u64, y: u64, rows: usize, len: usize, mask_rows: usize, scale: f32) -> Result<(), String> {
        let _ = (x, mask, y, rows, len, mask_rows, scale);
        Err("attn_softmax_f32 not implemented by this backend".into())
    }

    /// Backward of [`Self::attn_softmax_f32`], one launch:
    /// `dx = ((g - sum(g * y)) * y) * scale` per row of contiguous `[rows,
    /// len]` tensors (the lines of [`Self::softmax_backward_f32`], then the
    /// multiply by `scale`, rounded on its own).
    fn attn_softmax_backward_f32(&self, y: u64, g: u64, dx: u64, rows: usize, len: usize, scale: f32) -> Result<(), String> {
        let _ = (y, g, dx, rows, len, scale);
        Err("attn_softmax_backward_f32 not implemented by this backend".into())
    }

    /// Fused rotary embedding, one launch: `x` of shape `dims` = `[n0, n1,
    /// T, D]` (D even) read through `strides` (in elements), `cos` and `sin`
    /// contiguous `[T, D]`, `y` a contiguous output. Forward `y = x*cos +
    /// rot(x)*sin`; with `backward`, `x` is dy and `y` gets `dy*cos +
    /// rot^T(dy*sin)`. Every product and sum rounded to f32 on its own.
    #[allow(clippy::too_many_arguments)]
    fn rope_f32(&self, x: u64, cos: u64, sin: u64, y: u64, dims: [usize; 4], strides: [i64; 4], backward: bool) -> Result<(), String> {
        let _ = (x, cos, sin, y, dims, strides, backward);
        Err("rope_f32 not implemented by this backend".into())
    }

    /// Fused RMSNorm over the last axis of contiguous `[rows, len]` `x`
    /// with the `[len]` weight `w`: `y = (x * r) * w`,
    /// `r = 1 / sqrt(sum(x^2) / len + eps)` per row, and `rstd[row] = r`.
    /// A backend without it returns an error.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_f32(&self, x: u64, w: u64, y: u64, rstd: u64, rows: usize, len: usize, eps: f32) -> Result<(), String> {
        let _ = (x, w, y, rstd, rows, len, eps);
        Err("rms_norm_f32 not implemented by this backend".into())
    }

    /// Fused RMSNorm backward from `x`, `w`, the upstream gradient `g` and
    /// the forward's `rstd`. `dx` 0 skips dx, `dw` 0 skips dw; with dw,
    /// `part` is scratch of `rms_norm_dw_parts(rows, len).0 * len` floats.
    /// dw is summed in a fixed order (no atomics). A backend without it
    /// returns an error.
    #[allow(clippy::too_many_arguments)]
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
        let _ = (x, w, g, rstd, dx, part, dw, rows, len);
        Err("rms_norm_backward_f32 not implemented by this backend".into())
    }

    /// Multi-tensor sum of squares of the `g` of every entry of the table
    /// at `tab` (see [`MtEntry`]) over the `nchunks` chunks at `chunks`:
    /// per-chunk f64 partials into `partial` (`nchunks` f64), then their
    /// sum in chunk order into `out` (2 f64: sum, sqrt(sum)) and, unless
    /// `clip` is 0, the clip scale and flag for `max_norm` (2 f32). No
    /// atomics. A backend without it returns an error.
    #[allow(clippy::too_many_arguments)]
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
        let _ = (tab, chunks, nchunks, partial, out, clip, max_norm, elements);
        Err("multi_sumsq_f32 not implemented by this backend".into())
    }

    /// One AdamW update of every entry of the table (one launch); `clip`
    /// 0 means no clip scale. A backend without it returns an error.
    fn multi_adamw_f32(&self, tab: u64, chunks: u64, nchunks: usize, clip: u64, s: MtAdamwScalars, elements: u64) -> Result<(), String> {
        let _ = (tab, chunks, nchunks, clip, s, elements);
        Err("multi_adamw_f32 not implemented by this backend".into())
    }

    /// `op` over `n` contiguous elements into `out`, and its local
    /// derivative into `deriv` unless `deriv` is 0.
    fn activation_f32(&self, input: u64, out: u64, deriv: u64, n: usize, op: GpuActivation) -> Result<(), String>;

    /// Backward of [`Self::activation_f32`] over `n` contiguous elements:
    /// `out = grad * op'(x)`, the derivative rounded to f32 before the product.
    fn activation_backward_f32(&self, x: u64, grad: u64, out: u64, n: usize, op: GpuActivation) -> Result<(), String>;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;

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
    timed(event, bytes, call).0
}

/// [`record`] for a call that is one op: a kernel launch or a cuBLAS call
/// named `op` (`"mul"`, `"softmax"`, `"gemm"`...). When op attribution is on
/// ([`set_op_attribution`]), the call is also counted, and in profiling mode
/// timed, under `(event, phase, layer, op)` with the current
/// [`phase_scope`] and [`layer_scope`]; see [`op_stats`].
pub fn record_op<R>(event: GpuEvent, op: &'static str, bytes: usize, call: impl FnOnce() -> R) -> R {
    record_op_desc(event, op, bytes, || None, call)
}

/// [`record_op`] with a description of the call's operands, built by `desc`
/// only when op attribution is on. Attributed calls are also aggregated by
/// `(event, phase, layer, op, signature, flags)` in [`launch_stats`]; a call
/// with no description is aggregated under the signature `"?"`.
pub fn record_op_desc<R>(
    event: GpuEvent,
    op: &'static str,
    bytes: usize,
    desc: impl FnOnce() -> Option<LaunchDesc>,
    call: impl FnOnce() -> R,
) -> R {
    let (out, nanos) = timed(event, bytes, call);
    if op_attribution() {
        let (phase, layer) = (current_phase(), current_layer());
        {
            let key = OpKey { event, phase, layer, op };
            let mut m = OP_STATS.lock().unwrap_or_else(|e| e.into_inner());
            let e = m.entry(key).or_default();
            e.count += 1;
            e.nanos += nanos;
        }
        let d = desc().unwrap_or_else(|| LaunchDesc { sig: "?".into(), flags: String::new(), bytes: 0 });
        let key = LaunchKey { event, phase, layer, op, sig: d.sig, flags: d.flags };
        let mut m = LAUNCH_STATS.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry(key).or_default();
        e.count += 1;
        e.nanos += nanos;
        e.bytes += d.bytes;
    }
    out
}

/// What one launch worked on, for [`launch_stats`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaunchDesc {
    /// Operand shapes and strides, output shape and launch configuration,
    /// e.g. `out[256,4,128,128] a[..]{strides} b[..]{strides} grid=65536x256`.
    pub sig: String,
    /// Layout of each input: `contig`, `bcast` (a stride-0 dimension) or
    /// `strided` (any other non-contiguous view), e.g. `a=contig,b=bcast`.
    pub flags: String,
    /// Bytes the launch must read plus write at least: each input element
    /// it reads once, each output element once.
    pub bytes: u64,
}

/// Key of [`launch_stats`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaunchKey {
    pub event: GpuEvent,
    pub phase: &'static str,
    pub layer: &'static str,
    pub op: &'static str,
    pub sig: String,
    pub flags: String,
}

/// Calls, nanoseconds (profiling mode only) and bytes under one [`LaunchKey`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchStat {
    pub count: u64,
    pub nanos: u64,
    pub bytes: u64,
}

static LAUNCH_STATS: Mutex<BTreeMap<LaunchKey, LaunchStat>> = Mutex::new(BTreeMap::new());

/// Snapshot of the per-launch totals since the last [`reset_op_stats`].
pub fn launch_stats() -> BTreeMap<LaunchKey, LaunchStat> {
    LAUNCH_STATS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Count `event`, run `call`, and in profiling mode time it; returns the
/// result and the nanoseconds recorded (0 when not timed).
fn timed<R>(event: GpuEvent, bytes: usize, call: impl FnOnce() -> R) -> (R, u64) {
    note(event, bytes);
    if !profiling() || IN_TIMED.swap(true, Relaxed) {
        return (call(), 0);
    }
    #[cfg(feature = "cuda")]
    crate::storage::cuda_synchronize();
    let start = std::time::Instant::now();
    let out = call();
    #[cfg(feature = "cuda")]
    crate::storage::cuda_synchronize();
    let nanos = start.elapsed().as_nanos() as u64;
    NANOS[event as usize].fetch_add(nanos, Relaxed);
    IN_TIMED.store(false, Relaxed);
    (out, nanos)
}

// ── Per-op attribution ────────────────────────────────────────────────
//
// Measurement only: with attribution on, every kernel launch and cuBLAS call
// is counted (and, in profiling mode, timed) under the op it runs, the phase
// of the training step (`phase_scope`: forward, backward, optimizer) and the
// layer that asked for it (`layer_scope`: embedding, attention, ...). The
// autograd graph stores the layer that was current when each op was recorded
// and restores it while that op's backward runs, so backward launches are
// attributed to the layer whose forward created them.

thread_local! {
    static PHASE: Cell<&'static str> = const { Cell::new("") };
    static LAYER: Cell<&'static str> = const { Cell::new("") };
}
static ATTRIBUTION: AtomicBool = AtomicBool::new(false);
static OP_STATS: Mutex<BTreeMap<OpKey, OpCount>> = Mutex::new(BTreeMap::new());

/// Turn per-op attribution on or off (off by default). Costs a lock per
/// kernel launch while on; counts and timings of [`stats`] are unaffected.
/// While off, `record_op`, `phase_scope`, `layer_scope` and the autograd
/// graph's layer capture each do one relaxed load of this flag and nothing
/// else. Turn it on between steps: scopes opened while it was off stay inert.
pub fn set_op_attribution(on: bool) {
    ATTRIBUTION.store(on, Relaxed);
}

/// Whether per-op attribution is on.
pub fn op_attribution() -> bool {
    ATTRIBUTION.load(Relaxed)
}

/// Where one attributed call came from. An empty `phase` or `layer` means
/// no scope was set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OpKey {
    /// [`GpuEvent::Launch`] or [`GpuEvent::Cublas`].
    pub event: GpuEvent,
    pub phase: &'static str,
    pub layer: &'static str,
    pub op: &'static str,
}

/// Calls and (profiling mode only) nanoseconds under one [`OpKey`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpCount {
    pub count: u64,
    pub nanos: u64,
}

/// Snapshot of the per-op totals since the last [`reset_op_stats`].
pub fn op_stats() -> BTreeMap<OpKey, OpCount> {
    OP_STATS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Clear the per-op totals.
pub fn reset_op_stats() {
    OP_STATS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    OP_SHAPES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    LAUNCH_STATS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Shapes seen by an attributed op: `(op, description)` -> `(calls, bytes)`.
static OP_SHAPES: Mutex<BTreeMap<(&'static str, String), (u64, u64)>> = Mutex::new(BTreeMap::new());

/// With op attribution on, note that op `op` (named as in [`record_op`]) ran
/// on a tensor described by `desc` (shape, dtype, dim) and must read plus
/// write at least `bytes` bytes of device memory. Does nothing while
/// attribution is off; `desc` is built only by the closure, so a caller
/// pays nothing then.
pub fn note_op_shape(op: &'static str, bytes: u64, desc: impl FnOnce() -> String) {
    if !op_attribution() {
        return;
    }
    let mut m = OP_SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.entry((op, desc())).or_default();
    e.0 += 1;
    e.1 += bytes;
}

/// Snapshot of [`note_op_shape`] totals: `(op, description)` -> `(calls, bytes)`.
pub fn op_shapes() -> BTreeMap<(&'static str, String), (u64, u64)> {
    OP_SHAPES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Restores the previous phase or layer when dropped. Inert (sets and
/// restores nothing) when made while op attribution was off.
#[must_use = "the scope ends when the guard is dropped"]
pub struct ScopeGuard {
    /// `(is_layer, previous value)`, or `None` when inert.
    saved: Option<(bool, &'static str)>,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        if let Some((layer, prev)) = self.saved {
            let slot = if layer { &LAYER } else { &PHASE };
            slot.with(|c| c.set(prev));
        }
    }
}

/// Attribute calls on this thread to training-step phase `name` until the
/// guard is dropped. With op attribution off this only checks the flag.
pub fn phase_scope(name: &'static str) -> ScopeGuard {
    if !op_attribution() {
        return ScopeGuard { saved: None };
    }
    ScopeGuard { saved: Some((false, PHASE.with(|c| c.replace(name)))) }
}

/// Attribute calls on this thread to layer `name` until the guard is
/// dropped. With op attribution off this only checks the flag.
pub fn layer_scope(name: &'static str) -> ScopeGuard {
    if !op_attribution() {
        return ScopeGuard { saved: None };
    }
    ScopeGuard { saved: Some((true, LAYER.with(|c| c.replace(name)))) }
}

/// The current phase (`""` outside any [`phase_scope`]).
pub fn current_phase() -> &'static str {
    PHASE.with(|c| c.get())
}

/// The current layer (`""` outside any [`layer_scope`]).
pub fn current_layer() -> &'static str {
    LAYER.with(|c| c.get())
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

/// Device memory of this process's tensors, in bytes, counted at every
/// allocation and release (so a peak cannot fall between two samples). The
/// CUDA context and libraries are not included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Held by live tensors.
    pub allocated: u64,
    pub peak_allocated: u64,
    /// `allocated` plus the blocks the caching allocator keeps for reuse.
    pub reserved: u64,
    pub peak_reserved: u64,
}

/// The current [`MemoryStats`], over all CUDA devices; zeros without the
/// `cuda` feature.
pub fn memory_stats() -> MemoryStats {
    #[cfg(feature = "cuda")]
    {
        crate::storage::cuda_cache::memory_stats()
    }
    #[cfg(not(feature = "cuda"))]
    {
        MemoryStats::default()
    }
}

/// True once a GPU compute backend has been registered.
pub fn backend_registered() -> bool {
    GPU_BACKEND.get().is_some()
}

/// Elements per chunk of the multi-tensor optimizer kernels: each chunk
/// (one CUDA block of [`MT_THREADS`] threads) covers this many elements of
/// one tensor, fewer at its end.
pub const MT_CHUNK: usize = 4096;
/// Threads per block of the multi-tensor optimizer kernels.
pub const MT_THREADS: usize = 256;

/// One tensor of a multi-tensor optimizer table, as the kernels read it
/// (8 u64): device pointers of the parameter `p`, its gradient `g`, the
/// moments read (`m_in`, `v_in`) and written (`m_out`, `v_out`), the element
/// count `n`, and `flags` (bit 0: m_in and v_in hold state). Pointers a
/// kernel does not use may be 0.
#[derive(Clone, Copy, Debug, Default)]
pub struct MtEntry {
    pub p: u64,
    pub g: u64,
    pub m_in: u64,
    pub v_in: u64,
    pub m_out: u64,
    pub v_out: u64,
    pub n: u64,
    pub flags: u64,
}

impl MtEntry {
    /// The table as the kernels read it, followed by the chunk list (2 u64
    /// per chunk: tensor index, first element), and the number of chunks.
    /// Chunks run in table order, then element order; the split depends
    /// only on the element counts.
    pub fn table_and_chunks(entries: &[MtEntry]) -> (Vec<u64>, usize) {
        let mut words = Vec::with_capacity(entries.len() * 8);
        let mut chunks = Vec::new();
        for (i, e) in entries.iter().enumerate() {
            words.extend_from_slice(&[e.p, e.g, e.m_in, e.v_in, e.m_out, e.v_out, e.n, e.flags]);
            let mut start = 0u64;
            while start < e.n {
                chunks.extend_from_slice(&[i as u64, start]);
                start += MT_CHUNK as u64;
            }
        }
        let nchunks = chunks.len() / 2;
        words.extend_from_slice(&chunks);
        (words, nchunks)
    }
}

/// The scalars of one AdamW update, rounded to f32 exactly as the
/// per-tensor path rounds them (`ferrum_optim::Adam::step`): `decay` =
/// f32(lr * weight_decay), `omb1` = f32(1 - beta1), `ibc1` = f32(1 / (1 -
/// beta1^t)), and so on. `has_wd` false skips the decay, as the per-tensor
/// path does when weight_decay is 0.
#[derive(Clone, Copy, Debug)]
pub struct MtAdamwScalars {
    pub decay: f32,
    pub b1: f32,
    pub omb1: f32,
    pub b2: f32,
    pub omb2: f32,
    pub ibc1: f32,
    pub ibc2: f32,
    pub eps: f32,
    pub lr: f32,
    pub has_wd: bool,
}

/// Longest RMSNorm row the fused CUDA kernels handle one warp per row;
/// longer rows get a block per row.
pub const RMS_NORM_WARP_MAX_LEN: usize = 1024;

/// How the fused RMSNorm backward splits `rows` rows of `len` for the
/// weight gradient: `(parts, rows_per_part)`. Each part (a CUDA block)
/// sums its `rows_per_part` consecutive rows into one partial row; a second
/// kernel adds the `parts` partial rows in order. At most 256 parts, and at
/// least 8 rows per part for warp-per-row lengths (one row per warp of an
/// 8-warp block). Depends only on the shape, so the summation order, and
/// with it the bits of dw, is the same on every run.
pub fn rms_norm_dw_parts(rows: usize, len: usize) -> (usize, usize) {
    if rows == 0 {
        return (0, 1);
    }
    let min_per_part = if len <= RMS_NORM_WARP_MAX_LEN { 8 } else { 1 };
    let per_part = rows.div_ceil(256).max(min_per_part);
    (rows.div_ceil(per_part), per_part)
}

#[cfg(test)]
mod attribution_tests {
    use super::*;

    #[test]
    fn mt_chunks_cover_every_element_once() {
        let ns = [1u64, 3, 127, 128, 4096, 4097, 8192, 0, 1_000_000];
        let entries: Vec<MtEntry> = ns.iter().map(|&n| MtEntry { n, ..Default::default() }).collect();
        let (words, nchunks) = MtEntry::table_and_chunks(&entries);
        assert_eq!(words.len(), 8 * ns.len() + 2 * nchunks);
        let chunks = &words[8 * ns.len()..];
        let mut covered = vec![0u64; ns.len()];
        for c in chunks.chunks(2) {
            let (t, start) = (c[0] as usize, c[1]);
            assert_eq!(start, covered[t], "chunks of tensor {t} in order, no gap");
            covered[t] += (ns[t] - start).min(MT_CHUNK as u64);
        }
        assert_eq!(covered, ns.to_vec());
    }

    #[test]
    fn rms_norm_dw_parts_cover_every_row_once() {
        for len in [1usize, 344, 1024, 1025, 4097] {
            for rows in [1usize, 5, 7, 8, 9, 255, 256, 257, 1000, 2048, 16384, 100_000] {
                let (parts, per) = rms_norm_dw_parts(rows, len);
                assert!(parts >= 1 && parts <= 256, "rows {rows} len {len}: {parts} parts");
                assert!(parts * per >= rows && (parts - 1) * per < rows, "rows {rows} len {len}: {parts} x {per}");
                if len <= RMS_NORM_WARP_MAX_LEN {
                    assert!(per >= 8);
                }
            }
        }
        assert_eq!(rms_norm_dw_parts(0, 8), (0, 1));
    }


    #[test]
    fn record_op_attributes_to_phase_layer_and_op() {
        // Other tests may record ops on other threads; count only this key.
        let key = |op| OpKey { event: GpuEvent::Launch, phase: "test_phase", layer: "test_layer", op };
        set_op_attribution(true);
        {
            let _p = phase_scope("test_phase");
            let _l = layer_scope("outer");
            {
                let _l = layer_scope("test_layer");
                assert_eq!(current_layer(), "test_layer");
                record_op(GpuEvent::Launch, "attr_test_op", 0, || ());
                record_op(GpuEvent::Launch, "attr_test_op", 0, || ());
                let d = || Some(LaunchDesc { sig: "[4]".into(), flags: "a=bcast".into(), bytes: 48 });
                record_op_desc(GpuEvent::Launch, "attr_test_desc", 0, d, || ());
                record_op_desc(GpuEvent::Launch, "attr_test_desc", 0, d, || ());
            }
            assert_eq!(current_layer(), "outer");
        }
        assert_eq!(current_phase(), "");
        assert_eq!(current_layer(), "");
        let s = op_stats();
        assert_eq!(s.get(&key("attr_test_op")).map(|c| c.count), Some(2));
        assert_eq!(s.get(&key("attr_test_desc")).map(|c| c.count), Some(2));
        let l = launch_stats();
        let lk = |op: &'static str, sig: &str, flags: &str| LaunchKey {
            event: GpuEvent::Launch,
            phase: "test_phase",
            layer: "test_layer",
            op,
            sig: sig.into(),
            flags: flags.into(),
        };
        let st = l.get(&lk("attr_test_desc", "[4]", "a=bcast")).copied().unwrap_or_default();
        assert_eq!((st.count, st.bytes), (2, 96));
        // A call without a description is still a launch group: the sum
        // check against the launch counter must hold.
        assert_eq!(l.get(&lk("attr_test_op", "?", "")).map(|c| c.count), Some(2));
        set_op_attribution(false);
        record_op(GpuEvent::Launch, "attr_test_off", 0, || ());
        record_op_desc(GpuEvent::Launch, "attr_test_off", 0, || -> Option<LaunchDesc> { panic!("desc built with attribution off") }, || ());
        assert!(!op_stats().keys().any(|k| k.op == "attr_test_off"));
        assert!(!launch_stats().keys().any(|k| k.op == "attr_test_off"));
    }

    #[test]
    fn scopes_are_inert_with_attribution_off() {
        // Runs on its own thread: the flag is process-wide, the scopes are
        // per thread, and the other test turns the flag on and off.
        std::thread::spawn(|| {
            if op_attribution() {
                return; // the other test is running; nothing to check here
            }
            let _p = phase_scope("p");
            let _l = layer_scope("l");
            assert_eq!(current_phase(), "");
            assert_eq!(current_layer(), "");
        })
        .join()
        .unwrap();
    }
}

