//! CUDA kernel launch infrastructure.
//!
//! Element-wise and reduction kernels are written as CUDA C and compiled
//! at runtime with NVRTC (the same approach as `fusion::compiler`).
//! NVRTC emits PTX matched to the installed toolkit and the driver
//! JIT-compiles it for whatever GPU is present, so no hardcoded
//! `.target` / `.version` directives are needed and new architectures
//! (A100, H100, ...) work without recompiling FERRUM.
//!
//! Compiled `CUfunction` handles are cached per kernel name for the
//! lifetime of the process.

use std::collections::HashMap;
use std::ffi::{c_void, CString};

use lazy_static::lazy_static;
use parking_lot::Mutex;

use crate::cuda_device::init_cuda;
use crate::error::{CudaError, CudaResult};
use crate::fusion::compiler::resolve_nvrtc_symbol;

// ── CUDA C Kernel Sources ─────────────────────────────────────────────

const SCALAR_KERNEL: &str = "scalar_kernel";
const BINARY_KERNEL: &str = "binary_kernel";
const UNARY_KERNEL: &str = "unary_kernel";
const REDUCE_SUM_KERNEL: &str = "reduce_sum_kernel";
const STRIDED_BINARY_KERNEL: &str = "strided_binary_kernel";
const STRIDED_COPY_KERNEL: &str = "strided_copy_kernel";
const FLAT_BINARY_KERNEL: &str = "flat_binary_kernel";
/// Broadcast/strided binary kernels (one NVRTC source, `SRC_BCAST_BINARY`):
/// row broadcast, column broadcast and a general kernel per rank, each with
/// 32-bit and 64-bit indexing.
const BCAST_ROW_KERNELS: [&str; 2] = ["bcast_row_u32", "bcast_row_u64"];
const BCAST_COL_KERNELS: [&str; 2] = ["bcast_col_u32", "bcast_col_u64"];
const ND_BINARY_KERNELS: [[&str; 2]; MAX_STRIDED_DIMS] = [
    ["nd_binary_r1_u32", "nd_binary_r1_u64"],
    ["nd_binary_r2_u32", "nd_binary_r2_u64"],
    ["nd_binary_r3_u32", "nd_binary_r3_u64"],
    ["nd_binary_r4_u32", "nd_binary_r4_u64"],
    ["nd_binary_r5_u32", "nd_binary_r5_u64"],
    ["nd_binary_r6_u32", "nd_binary_r6_u64"],
];
const REDUCE_DIM_KERNEL: &str = "reduce_dim_kernel";
const SOFTMAX_KERNEL: &str = "softmax_kernel";
const SOFTMAX_ROWS_WARP_KERNEL: &str = "softmax_rows_warp_kernel";
const SOFTMAX_ROWS_BLOCK_KERNEL: &str = "softmax_rows_block_kernel";
const SOFTMAX_BACKWARD_ROWS_WARP_KERNEL: &str = "softmax_backward_rows_warp_kernel";
const SOFTMAX_BACKWARD_ROWS_BLOCK_KERNEL: &str = "softmax_backward_rows_block_kernel";
/// Fused attention softmax `softmax(x * scale + mask)` and its backward
/// (in `SRC_SOFTMAX_ROWS`).
const ATTN_SOFTMAX_WARP_KERNEL: &str = "attn_softmax_warp_kernel";
const ATTN_SOFTMAX_BLOCK_KERNEL: &str = "attn_softmax_block_kernel";
const ATTN_SOFTMAX_BACKWARD_WARP_KERNEL: &str = "attn_softmax_backward_warp_kernel";
const ATTN_SOFTMAX_BACKWARD_BLOCK_KERNEL: &str = "attn_softmax_backward_block_kernel";
/// Fused RMSNorm (one NVRTC source, `SRC_RMS_NORM`).
const RMS_NORM_WARP_KERNEL: &str = "rms_norm_warp_kernel";
const RMS_NORM_BLOCK_KERNEL: &str = "rms_norm_block_kernel";
const RMS_NORM_BACKWARD_WARP_KERNEL: &str = "rms_norm_backward_warp_kernel";
const RMS_NORM_BACKWARD_BLOCK_KERNEL: &str = "rms_norm_backward_block_kernel";
const RMS_NORM_DW_KERNEL: &str = "rms_norm_dw_kernel";
/// Multi-tensor optimizer kernels (one NVRTC source, `SRC_MULTI_TENSOR`).
const MULTI_SUMSQ_KERNEL: &str = "multi_sumsq_kernel";
const MULTI_SUMSQ_FINAL_KERNEL: &str = "multi_sumsq_final_kernel";
const MULTI_ADAMW_KERNEL: &str = "multi_adamw_kernel";
const ACTIVATION_KERNEL: &str = "activation_kernel";
const ACTIVATION_BACKWARD_KERNEL: &str = "activation_backward_kernel";
const RELU_BACKWARD_KERNEL: &str = "relu_backward_kernel";
const EMBEDDING_KERNEL: &str = "embedding_kernel";
const EMBEDDING_BACKWARD_KERNEL: &str = "embedding_backward_kernel";
const EMBEDDING_BACKWARD_ORDERED_KERNEL: &str = "embedding_backward_ordered_kernel";
const FILL_KERNEL: &str = "fill_kernel";
/// Fused rotary embedding, forward and backward (`SRC_ROPE`).
const ROPE_KERNEL: &str = "rope_kernel";

/// Maximum tensor rank supported by the strided kernels. Matches
/// `MAX_INLINE_DIMS` in ferrum-core.
pub const MAX_STRIDED_DIMS: usize = 6;

/// Element-wise scalar broadcast operation: `out[i] = a[i] OP scalar`
/// Op codes match `kernels::ScalarOp`.
const SRC_SCALAR: &str = r#"
extern "C" __global__ void scalar_kernel(
    const float* __restrict__ a,
    float* __restrict__ out,
    unsigned int op_code,
    float scalar,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float r;
    switch (op_code) {
        case 0:  r = x + scalar; break;
        case 1:  r = x - scalar; break;
        case 2:  r = x * scalar; break;
        case 3:  r = x / scalar; break;
        // Special-case the exponents training actually uses: x*x must
        // work for negative x (Adam squares gradients), and sqrt is the
        // other optimizer hot path.
        case 4:  r = (scalar == 2.0f) ? x * x
                   : (scalar == 0.5f) ? sqrtf(x)
                   : (scalar == 1.0f) ? x
                   : powf(x, scalar); break;
        default: r = x; break;
    }
    out[i] = r;
}
"#;

/// Element-wise binary operation: `out[i] = a[i] OP b[i]`
/// Op codes match `kernels::BinaryOp`.
const SRC_BINARY: &str = r#"
extern "C" __global__ void binary_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned int op_code,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    float r;
    switch (op_code) {
        case 0:  r = x + y; break;
        case 1:  r = x - y; break;
        case 2:  r = x * y; break;
        case 3:  r = x / y; break;
        case 4:  r = powf(x, y); break;
        case 5:  r = fmaxf(x, y); break;
        case 6:  r = fminf(x, y); break;
        default: r = x; break;
    }
    out[i] = r;
}
"#;

/// Element-wise unary operation: `out[i] = OP(in[i])`
/// Op codes match `kernels::UnaryOp`.
const SRC_UNARY: &str = r#"
extern "C" __global__ void unary_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    unsigned int op_code,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    float r;
    switch (op_code) {
        case 0:  r = -x; break;
        case 1:  r = expf(x); break;
        case 2:  r = logf(x); break;
        case 3:  r = sqrtf(x); break;
        case 4:  r = fabsf(x); break;
        case 5:  r = fmaxf(x, 0.0f); break;
        case 6:  r = 1.0f / (1.0f + expf(-x)); break;
        case 7:  r = tanhf(x); break;
        case 8:  r = x > 0.0f ? x : 0.01f * x; break;
        case 9:  r = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); break;
        case 10: r = x / (1.0f + expf(-x)); break;
        case 11: r = sinf(x); break;
        case 12: r = cosf(x); break;
        default: r = x; break;
    }
    out[i] = r;
}
"#;

/// Parallel sum-reduction. Launched as a single block of 256 threads;
/// each thread accumulates a grid-stride partial sum, then the block
/// reduces in shared memory, so any `n` is handled correctly.
const SRC_REDUCE_SUM: &str = r#"
extern "C" __global__ void reduce_sum_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    unsigned int n
) {
    __shared__ float smem[256];
    unsigned int tid = threadIdx.x;

    float acc = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        acc += in[i];
    }
    smem[tid] = acc;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[0] = smem[0];
    }
}
"#;

/// Element-wise binary op over strided (possibly broadcast) inputs into a
/// contiguous output. `dims`/strides are passed as fixed-arity scalars
/// (rank <= MAX_STRIDED_DIMS, padded with dim=1/stride=0). A stride of 0
/// broadcasts that dimension. Op codes match `kernels::BinaryOp`.
const SRC_STRIDED_BINARY: &str = r#"
extern "C" __global__ void strided_binary_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned int op_code,
    unsigned int n,
    unsigned int ndim,
    unsigned int d0, unsigned int d1, unsigned int d2,
    unsigned int d3, unsigned int d4, unsigned int d5,
    unsigned int as0, unsigned int as1, unsigned int as2,
    unsigned int as3, unsigned int as4, unsigned int as5,
    unsigned int bs0, unsigned int bs1, unsigned int bs2,
    unsigned int bs3, unsigned int bs4, unsigned int bs5
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int dims[6] = {d0, d1, d2, d3, d4, d5};
    unsigned int astr[6] = {as0, as1, as2, as3, as4, as5};
    unsigned int bstr[6] = {bs0, bs1, bs2, bs3, bs4, bs5};

    unsigned int rem = idx;
    unsigned int a_off = 0;
    unsigned int b_off = 0;
    for (int i = (int)ndim - 1; i >= 0; --i) {
        unsigned int c = rem % dims[i];
        rem /= dims[i];
        a_off += c * astr[i];
        b_off += c * bstr[i];
    }

    float x = a[a_off];
    float y = b[b_off];
    float r;
    switch (op_code) {
        case 0:  r = x + y; break;
        case 1:  r = x - y; break;
        case 2:  r = x * y; break;
        case 3:  r = x / y; break;
        default: r = x; break;
    }
    out[idx] = r;
}
"#;

/// Element-wise add, sub, mul or div over `n` contiguous elements:
/// `out[i] = a[i] OP b[i]` (op codes 0-3 of `kernels::BinaryOp`). For
/// inputs and output with identical shapes and no broadcast or stride
/// tricks; everything else goes to `strided_binary_kernel`.
///
/// Grid-stride loop over `size_t` indices. When all three pointers are
/// 16-byte aligned the body moves float4 vectors and the last `n % 4`
/// elements go through the scalar loop; otherwise every element does.
/// No `__restrict__`: in-place ops pass `out == a`, and `a == b` is legal.
const SRC_FLAT_BINARY: &str = r#"
__device__ __forceinline__ float flat_binop(unsigned int op, float x, float y) {
    switch (op) {
        case 0:  return x + y;
        case 1:  return x - y;
        case 2:  return x * y;
        case 3:  return x / y;
        default: return x;
    }
}

extern "C" __global__ void flat_binary_kernel(
    const float* a,
    const float* b,
    float* out,
    unsigned int op_code,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)gridDim.x * blockDim.x;
    size_t head = 0;
    if ((((size_t)a | (size_t)b | (size_t)out) & 15) == 0) {
        size_t nv = n / 4;
        const float4* a4 = (const float4*)a;
        const float4* b4 = (const float4*)b;
        float4* o4 = (float4*)out;
        for (size_t v = i; v < nv; v += step) {
            float4 x = a4[v];
            float4 y = b4[v];
            float4 r;
            r.x = flat_binop(op_code, x.x, y.x);
            r.y = flat_binop(op_code, x.y, y.y);
            r.z = flat_binop(op_code, x.z, y.z);
            r.w = flat_binop(op_code, x.w, y.w);
            o4[v] = r;
        }
        head = nv * 4;
    }
    for (size_t k = head + i; k < n; k += step) {
        out[k] = flat_binop(op_code, a[k], b[k]);
    }
}
"#;

/// Element-wise add, sub, mul or div (op codes 0-3 of `kernels::BinaryOp`)
/// into a contiguous output, for operands that broadcast or are strided.
/// The host coalesces the dimensions first (size-1 dimensions dropped,
/// adjacent dimensions merged where both operands allow), then picks:
///
/// - `bcast_row_*`: `out[r,c] = full[r,c] OP vec[c]` (or `vec[c] OP
///   full[r,c]` when `vec_first`): one operand is `[R,C]` contiguous, the
///   other a row `[1,C]` broadcast over the rows.
/// - `bcast_col_*`: the same with a column `[R,1]`: `vec[r]`.
/// - `nd_binary_rN_*`: any strides, rank N after coalescing. Dims and
///   strides arrive in a struct parameter and the per-dimension loop is
///   unrolled, so they stay in registers / parameter space (no local arrays).
///
/// `_u32` index with 32-bit arithmetic and is used only when every element
/// index and operand offset is below 2^31; `_u64` uses 64-bit indices.
/// `vec4` (row and column kernels): float4 loads and stores along C; the
/// host sets it only when C % 4 == 0 and the pointers involved are
/// 16-byte aligned. No `__restrict__`: in-place ops pass `out == a`.
const SRC_BCAST_BINARY: &str = r#"
__device__ __forceinline__ float bcast_binop(unsigned int op, float x, float y) {
    switch (op) {
        case 0:  return x + y;
        case 1:  return x - y;
        case 2:  return x * y;
        case 3:  return x / y;
        default: return x;
    }
}

__device__ __forceinline__ float4 bcast_binop4(unsigned int op, float4 x, float4 y) {
    float4 r;
    r.x = bcast_binop(op, x.x, y.x);
    r.y = bcast_binop(op, x.y, y.y);
    r.z = bcast_binop(op, x.z, y.z);
    r.w = bcast_binop(op, x.w, y.w);
    return r;
}

template <typename I>
__device__ __forceinline__ void bcast_row_body(
    const float* full, const float* vec, float* out, unsigned int op,
    unsigned int vec_first, unsigned int vec4, I n, I C
) {
    I i = (I)blockIdx.x * blockDim.x + threadIdx.x;
    I step = (I)gridDim.x * blockDim.x;
    if (vec4) {
        I nv = n / 4, cv = C / 4;
        const float4* f4 = (const float4*)full;
        const float4* v4 = (const float4*)vec;
        float4* o4 = (float4*)out;
        for (I k = i; k < nv; k += step) {
            float4 x = f4[k];
            float4 y = v4[k % cv];
            o4[k] = vec_first ? bcast_binop4(op, y, x) : bcast_binop4(op, x, y);
        }
    } else {
        for (I k = i; k < n; k += step) {
            float x = full[k];
            float y = vec[k % C];
            out[k] = vec_first ? bcast_binop(op, y, x) : bcast_binop(op, x, y);
        }
    }
}

template <typename I>
__device__ __forceinline__ void bcast_col_body(
    const float* full, const float* vec, float* out, unsigned int op,
    unsigned int vec_first, unsigned int vec4, I n, I C
) {
    I i = (I)blockIdx.x * blockDim.x + threadIdx.x;
    I step = (I)gridDim.x * blockDim.x;
    if (vec4) {
        I nv = n / 4, cv = C / 4;
        const float4* f4 = (const float4*)full;
        float4* o4 = (float4*)out;
        for (I k = i; k < nv; k += step) {
            float4 x = f4[k];
            float s = vec[k / cv];
            float4 y = make_float4(s, s, s, s);
            o4[k] = vec_first ? bcast_binop4(op, y, x) : bcast_binop4(op, x, y);
        }
    } else {
        for (I k = i; k < n; k += step) {
            float x = full[k];
            float y = vec[k / C];
            out[k] = vec_first ? bcast_binop(op, y, x) : bcast_binop(op, x, y);
        }
    }
}

extern "C" __global__ void bcast_row_u32(const float* full, const float* vec, float* out, unsigned int op,
    unsigned int vec_first, unsigned int vec4, unsigned int n, unsigned int C) {
    bcast_row_body<unsigned int>(full, vec, out, op, vec_first, vec4, n, C);
}
extern "C" __global__ void bcast_row_u64(const float* full, const float* vec, float* out, unsigned int op,
    unsigned int vec_first, unsigned int vec4, unsigned long long n, unsigned long long C) {
    bcast_row_body<unsigned long long>(full, vec, out, op, vec_first, vec4, n, C);
}
extern "C" __global__ void bcast_col_u32(const float* full, const float* vec, float* out, unsigned int op,
    unsigned int vec_first, unsigned int vec4, unsigned int n, unsigned int C) {
    bcast_col_body<unsigned int>(full, vec, out, op, vec_first, vec4, n, C);
}
extern "C" __global__ void bcast_col_u64(const float* full, const float* vec, float* out, unsigned int op,
    unsigned int vec_first, unsigned int vec4, unsigned long long n, unsigned long long C) {
    bcast_col_body<unsigned long long>(full, vec, out, op, vec_first, vec4, n, C);
}

// Dims and strides of the coalesced view, innermost last; entries past
// the rank are unused. Passed by value as a kernel parameter.
template <typename I>
struct NdArgs {
    I d[6];
    I sa[6];
    I sb[6];
};

template <int R, typename I>
__device__ __forceinline__ void nd_body(const float* a, const float* b, float* out, unsigned int op,
    I n, NdArgs<I> p) {
    I step = (I)gridDim.x * blockDim.x;
    for (I i = (I)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        I rem = i, ao = 0, bo = 0;
#pragma unroll
        for (int k = R - 1; k > 0; --k) {
            I c = rem % p.d[k];
            rem /= p.d[k];
            ao += c * p.sa[k];
            bo += c * p.sb[k];
        }
        ao += rem * p.sa[0];
        bo += rem * p.sb[0];
        out[i] = bcast_binop(op, a[ao], b[bo]);
    }
}

#define ND_KERNEL(R, NAME, I) \
    extern "C" __global__ void NAME(const float* a, const float* b, float* out, unsigned int op, \
        I n, NdArgs<I> p) { nd_body<R, I>(a, b, out, op, n, p); }
ND_KERNEL(1, nd_binary_r1_u32, unsigned int)
ND_KERNEL(2, nd_binary_r2_u32, unsigned int)
ND_KERNEL(3, nd_binary_r3_u32, unsigned int)
ND_KERNEL(4, nd_binary_r4_u32, unsigned int)
ND_KERNEL(5, nd_binary_r5_u32, unsigned int)
ND_KERNEL(6, nd_binary_r6_u32, unsigned int)
ND_KERNEL(1, nd_binary_r1_u64, unsigned long long)
ND_KERNEL(2, nd_binary_r2_u64, unsigned long long)
ND_KERNEL(3, nd_binary_r3_u64, unsigned long long)
ND_KERNEL(4, nd_binary_r4_u64, unsigned long long)
ND_KERNEL(5, nd_binary_r5_u64, unsigned long long)
ND_KERNEL(6, nd_binary_r6_u64, unsigned long long)
"#;

/// Materialize a strided view into a contiguous buffer.
const SRC_STRIDED_COPY: &str = r#"
extern "C" __global__ void strided_copy_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n,
    unsigned int ndim,
    unsigned int d0, unsigned int d1, unsigned int d2,
    unsigned int d3, unsigned int d4, unsigned int d5,
    unsigned int s0, unsigned int s1, unsigned int s2,
    unsigned int s3, unsigned int s4, unsigned int s5
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int dims[6] = {d0, d1, d2, d3, d4, d5};
    unsigned int str[6] = {s0, s1, s2, s3, s4, s5};

    unsigned int rem = idx;
    unsigned int off = 0;
    for (int i = (int)ndim - 1; i >= 0; --i) {
        unsigned int c = rem % dims[i];
        rem /= dims[i];
        off += c * str[i];
    }
    dst[idx] = src[off];
}
"#;

/// Sum a contiguous `[pre, axis, post]` tensor along the middle axis:
/// `out[p, q] = sum_a in[p, a, q]`. One thread per output element.
const SRC_REDUCE_DIM: &str = r#"
extern "C" __global__ void reduce_dim_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    unsigned int pre,
    unsigned int axis,
    unsigned int post
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = pre * post;
    if (idx >= total) return;

    unsigned int p = idx / post;
    unsigned int q = idx % post;

    float acc = 0.0f;
    for (unsigned int a = 0; a < axis; ++a) {
        acc += in[(p * axis + a) * post + q];
    }
    out[idx] = acc;
}
"#;

/// Softmax or log-softmax of a contiguous `[outer, dim, inner]` tensor along
/// the middle axis. One thread per `(outer, inner)` row; the row max is
/// subtracted before `exp`, as on the CPU. A row that is all `-inf` gives
/// NaN, as on the CPU.
const SRC_SOFTMAX: &str = r#"
extern "C" __global__ void softmax_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    unsigned int outer,
    unsigned int dim,
    unsigned int inner,
    unsigned int log_out
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outer * inner) return;
    unsigned int o = row / inner;
    unsigned int i = row % inner;
    const float* x = in + (size_t)o * dim * inner + i;
    float* y = out + (size_t)o * dim * inner + i;
    float m = __int_as_float(0xff800000);  // -inf
    for (unsigned int d = 0; d < dim; ++d) m = fmaxf(m, x[(size_t)d * inner]);
    float s = 0.0f;
    for (unsigned int d = 0; d < dim; ++d) s += expf(x[(size_t)d * inner] - m);
    if (log_out) {
        float ls = logf(s);
        for (unsigned int d = 0; d < dim; ++d) y[(size_t)d * inner] = x[(size_t)d * inner] - m - ls;
    } else {
        for (unsigned int d = 0; d < dim; ++d) y[(size_t)d * inner] = expf(x[(size_t)d * inner] - m) / s;
    }
}
"#;

/// Row-parallel softmax / log-softmax over the last axis of a contiguous
/// `[rows, len]` input, and the fused softmax backward
/// `dx = y * (g - sum(g * y))` over the same layout.
///
/// `*_warp_kernel`: one 32-thread warp per row (8 rows per 256-thread
/// block), for rows of up to `SOFTMAX_WARP_MAX_LEN` elements. `*_block_kernel`:
/// one 256-thread block per row, for longer rows. Lanes read consecutive
/// elements (coalesced); reductions are warp shuffles, then shared memory
/// across the warps of a block. Max-subtracted, so large inputs do not
/// overflow; a row whose values are all equal gives `1 / len` everywhere.
/// Same formulas as `softmax_kernel`: `y = exp(x - m) / s` and
/// `log y = x - m - log(s)`.
const SRC_SOFTMAX_ROWS: &str = r#"
#define FULL_MASK 0xffffffffu
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}
// Block-wide max / sum for blockDim.x a multiple of 32, at most 1024.
// Every thread gets the result. `red` holds 32 floats.
__device__ float block_max(float v, float* red) {
    unsigned int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();  // a previous reduction may still be reading red[0]
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = warp_max(lane < nw ? red[lane] : NEG_INF);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}
__device__ float block_sum(float v, float* red) {
    unsigned int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = warp_sum(lane < nw ? red[lane] : 0.0f);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

extern "C" __global__ void softmax_rows_warp_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    unsigned int rows, unsigned int len, unsigned int log_out
) {
    size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31;
    if (row >= rows) return;  // whole warp: row is the same for all 32 lanes
    const float* x = in + row * len;
    float* y = out + row * len;
    float m = NEG_INF;
    for (unsigned int j = lane; j < len; j += 32) m = fmaxf(m, x[j]);
    m = warp_max(m);
    float s = 0.0f;
    for (unsigned int j = lane; j < len; j += 32) s += expf(x[j] - m);
    s = warp_sum(s);
    if (log_out) {
        float ls = logf(s);
        for (unsigned int j = lane; j < len; j += 32) y[j] = x[j] - m - ls;
    } else {
        for (unsigned int j = lane; j < len; j += 32) y[j] = expf(x[j] - m) / s;
    }
}

extern "C" __global__ void softmax_rows_block_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    unsigned int rows, unsigned int len, unsigned int log_out
) {
    __shared__ float red[32];
    size_t row = blockIdx.x;
    if (row >= rows) return;  // whole block
    const float* x = in + row * len;
    float* y = out + row * len;
    float m = NEG_INF;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) m = fmaxf(m, x[j]);
    m = block_max(m, red);
    float s = 0.0f;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) s += expf(x[j] - m);
    s = block_sum(s, red);
    if (log_out) {
        float ls = logf(s);
        for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) y[j] = x[j] - m - ls;
    } else {
        for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) y[j] = expf(x[j] - m) / s;
    }
}

extern "C" __global__ void softmax_backward_rows_warp_kernel(
    const float* __restrict__ y, const float* __restrict__ g, float* __restrict__ dx,
    unsigned int rows, unsigned int len
) {
    size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* yr = y + row * len;
    const float* gr = g + row * len;
    float* d = dx + row * len;
    float dot = 0.0f;
    for (unsigned int j = lane; j < len; j += 32) dot += gr[j] * yr[j];
    dot = warp_sum(dot);
    for (unsigned int j = lane; j < len; j += 32) d[j] = (gr[j] - dot) * yr[j];
}

extern "C" __global__ void softmax_backward_rows_block_kernel(
    const float* __restrict__ y, const float* __restrict__ g, float* __restrict__ dx,
    unsigned int rows, unsigned int len
) {
    __shared__ float red[32];
    size_t row = blockIdx.x;
    if (row >= rows) return;
    const float* yr = y + row * len;
    const float* gr = g + row * len;
    float* d = dx + row * len;
    float dot = 0.0f;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) dot += gr[j] * yr[j];
    dot = block_sum(dot, red);
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) d[j] = (gr[j] - dot) * yr[j];
}

// Fused attention softmax, forward: y = softmax(x * scale + mask) per row,
// the kernels above with the input of element j computed as
// attn_in(j) = __fadd_rn(__fmul_rn(x[j], scale), mk[j]) (no mask: only the
// product), each rounded to f32 on its own (no FMA): the values the
// composed mul_scalar and add_row kernels store. The reductions and the
// output formula are the lines of softmax_rows_*_kernel, so the result is
// the composed one bit for bit. mask, when not null, is a contiguous
// [mask_rows, len] table; row r of x uses mask row r % mask_rows.
__device__ __forceinline__ float attn_in(const float* x, const float* mk, unsigned int j, float scale) {
    float v = __fmul_rn(x[j], scale);
    return mk ? __fadd_rn(v, mk[j]) : v;
}

extern "C" __global__ void attn_softmax_warp_kernel(
    const float* __restrict__ in, const float* __restrict__ mask, float* __restrict__ out,
    unsigned int rows, unsigned int len, unsigned int mask_rows, float scale
) {
    size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31;
    if (row >= rows) return;  // whole warp: row is the same for all 32 lanes
    const float* x = in + row * len;
    const float* mk = mask ? mask + (size_t)(row % mask_rows) * len : 0;
    float* y = out + row * len;
    float m = NEG_INF;
    for (unsigned int j = lane; j < len; j += 32) m = fmaxf(m, attn_in(x, mk, j, scale));
    m = warp_max(m);
    float s = 0.0f;
    for (unsigned int j = lane; j < len; j += 32) s += expf(attn_in(x, mk, j, scale) - m);
    s = warp_sum(s);
    for (unsigned int j = lane; j < len; j += 32) y[j] = expf(attn_in(x, mk, j, scale) - m) / s;
}

extern "C" __global__ void attn_softmax_block_kernel(
    const float* __restrict__ in, const float* __restrict__ mask, float* __restrict__ out,
    unsigned int rows, unsigned int len, unsigned int mask_rows, float scale
) {
    __shared__ float red[32];
    size_t row = blockIdx.x;
    if (row >= rows) return;  // whole block
    const float* x = in + row * len;
    const float* mk = mask ? mask + (size_t)(row % mask_rows) * len : 0;
    float* y = out + row * len;
    float m = NEG_INF;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) m = fmaxf(m, attn_in(x, mk, j, scale));
    m = block_max(m, red);
    float s = 0.0f;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) s += expf(attn_in(x, mk, j, scale) - m);
    s = block_sum(s, red);
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) y[j] = expf(attn_in(x, mk, j, scale) - m) / s;
}

// Fused attention softmax, backward: dx = ((g - dot) * y) * scale per row,
// dot = sum(g * y). The lines of softmax_backward_rows_*_kernel (the same
// expressions, so the same contraction of g * y into the sum), then the
// composed mul_scalar's multiply, rounded on its own (__fmul_rn).
extern "C" __global__ void attn_softmax_backward_warp_kernel(
    const float* __restrict__ y, const float* __restrict__ g, float* __restrict__ dx,
    unsigned int rows, unsigned int len, float scale
) {
    size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* yr = y + row * len;
    const float* gr = g + row * len;
    float* d = dx + row * len;
    float dot = 0.0f;
    for (unsigned int j = lane; j < len; j += 32) dot += gr[j] * yr[j];
    dot = warp_sum(dot);
    for (unsigned int j = lane; j < len; j += 32) {
        float v = (gr[j] - dot) * yr[j];
        d[j] = __fmul_rn(v, scale);
    }
}

extern "C" __global__ void attn_softmax_backward_block_kernel(
    const float* __restrict__ y, const float* __restrict__ g, float* __restrict__ dx,
    unsigned int rows, unsigned int len, float scale
) {
    __shared__ float red[32];
    size_t row = blockIdx.x;
    if (row >= rows) return;
    const float* yr = y + row * len;
    const float* gr = g + row * len;
    float* d = dx + row * len;
    float dot = 0.0f;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) dot += gr[j] * yr[j];
    dot = block_sum(dot, red);
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) {
        float v = (gr[j] - dot) * yr[j];
        d[j] = __fmul_rn(v, scale);
    }
}
"#;

/// Fused RMSNorm over the last axis of a contiguous `[rows, len]` input,
/// with a `[len]` weight `w`. Computes the function of the composed
/// `RMSNorm::forward` (ferrum-nn/src/norm.rs), per row:
///
///   ss = sum_j x[j]^2             (f32; summation order differs from the
///                                  composed sum_dim, which adds in order)
///   r  = 1 / sqrtf(ss * inv_len + eps)   (inv_len = (float)(1/len))
///   y[j] = (x[j] * r) * w[j]
///
/// and saves `rstd[row] = r` for the backward. The composed path computes
/// r as powf(v, -0.5f); IEEE sqrtf and division here, so r can differ in
/// the last bit. A row whose sum of squares overflows f32 gets r = 0 and
/// y = 0 (as in the composed path).
///
/// `*_warp_kernel`: one 32-thread warp per row, 8 rows per 256-thread
/// block, for rows of up to `RMS_NORM_WARP_MAX_LEN`; `vec4` reads x and w
/// and writes y as float4 (the caller sets it only when len % 4 == 0 and
/// x, w, y are 16-byte aligned). `*_block_kernel`: one 256-thread block per
/// row for longer rows.
///
/// Backward, from the upstream gradient g:
///
///   dot   = sum_j (g[j] * w[j]) * x[j]
///   c     = r * (r * (r * (dot * inv_len)))   (r^3 dot / len, in this
///                                              order so r^3 cannot underflow
///                                              for large x)
///   dx[j] = r * (g[j] * w[j]) - x[j] * c
///   dw[j] = sum over rows of g[j] * (x[j] * r)
///
/// dw in a fixed order, without atomics, so it is the same bits run to
/// run: the backward kernel gives each block of `rows_per_part` consecutive
/// rows one partial row `part[block, 0..len]`; inside a block, warp k of 8
/// handles rows k, k+8, ... and keeps its own sums in shared memory, then
/// the 8 are added in warp order (warp kernel), or the block walks its rows
/// in order (block kernel, sums kept in `part`, each column owned by one
/// thread). `rms_norm_dw_kernel` then adds the partial rows in block order,
/// one thread per column. A null `dx` skips dx (and dot); a null `part`
/// skips dw.
const SRC_RMS_NORM: &str = r#"
#define FULL_MASK 0xffffffffu

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}
// Block-wide sum for blockDim.x a multiple of 32, at most 1024; every
// thread gets the result. `red` holds 32 floats.
__device__ float block_sum(float v, float* red) {
    unsigned int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();  // a previous reduction may still be reading red[0]
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = warp_sum(lane < nw ? red[lane] : 0.0f);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float rms_rstd(float ss, float inv_len, float eps) {
    // Rounded steps, as the composed ops: ms = ss * inv_len, v = ms + eps.
    return 1.0f / sqrtf(__fadd_rn(__fmul_rn(ss, inv_len), eps));
}

extern "C" __global__ void rms_norm_warp_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, float* __restrict__ rstd,
    unsigned int rows, unsigned int len, float inv_len, float eps, unsigned int vec4
) {
    size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31;
    if (row >= rows) return;  // whole warp: row is the same for all 32 lanes
    const float* xr = x + row * len;
    float* yr = y + row * len;
    float ss = 0.0f;
    if (vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (unsigned int j = lane; j < (len >> 2); j += 32) {
            float4 a = x4[j];
            ss += a.x * a.x; ss += a.y * a.y; ss += a.z * a.z; ss += a.w * a.w;
        }
    } else {
        for (unsigned int j = lane; j < len; j += 32) { float a = xr[j]; ss += a * a; }
    }
    ss = warp_sum(ss);
    float r = rms_rstd(ss, inv_len, eps);
    if (lane == 0) rstd[row] = r;
    if (vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (unsigned int j = lane; j < (len >> 2); j += 32) {
            float4 a = x4[j], b = w4[j];
            y4[j] = make_float4((a.x * r) * b.x, (a.y * r) * b.y, (a.z * r) * b.z, (a.w * r) * b.w);
        }
    } else {
        for (unsigned int j = lane; j < len; j += 32) yr[j] = (xr[j] * r) * w[j];
    }
}

extern "C" __global__ void rms_norm_block_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, float* __restrict__ rstd,
    unsigned int rows, unsigned int len, float inv_len, float eps, unsigned int vec4
) {
    __shared__ float red[32];
    size_t row = blockIdx.x;
    if (row >= rows) return;  // whole block
    const float* xr = x + row * len;
    float* yr = y + row * len;
    float ss = 0.0f;
    if (vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (unsigned int j = threadIdx.x; j < (len >> 2); j += blockDim.x) {
            float4 a = x4[j];
            ss += a.x * a.x; ss += a.y * a.y; ss += a.z * a.z; ss += a.w * a.w;
        }
    } else {
        for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) { float a = xr[j]; ss += a * a; }
    }
    ss = block_sum(ss, red);
    float r = rms_rstd(ss, inv_len, eps);
    if (threadIdx.x == 0) rstd[row] = r;
    if (vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (unsigned int j = threadIdx.x; j < (len >> 2); j += blockDim.x) {
            float4 a = x4[j], b = w4[j];
            y4[j] = make_float4((a.x * r) * b.x, (a.y * r) * b.y, (a.z * r) * b.z, (a.w * r) * b.w);
        }
    } else {
        for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) yr[j] = (xr[j] * r) * w[j];
    }
}

// Rows [blockIdx.x * rows_per_part, + rows_per_part) of block blockIdx.x;
// warp k handles rows k, k + 8, ... of them. Dynamic shared memory: 8 * len
// floats when part is not null.
extern "C" __global__ void rms_norm_backward_warp_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ g,
    const float* __restrict__ rstd, float* __restrict__ dx, float* __restrict__ part,
    unsigned int rows, unsigned int len, float inv_len, unsigned int rows_per_part
) {
    extern __shared__ float acc[];
    unsigned int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float* mine = acc + (size_t)wid * len;
    if (part) for (unsigned int j = lane; j < len; j += 32) mine[j] = 0.0f;
    size_t start = (size_t)blockIdx.x * rows_per_part;
    size_t end = start + rows_per_part < rows ? start + rows_per_part : rows;
    for (size_t row = start + wid; row < end; row += nw) {
        const float* xr = x + row * len;
        const float* gr = g + row * len;
        float r = rstd[row];
        if (dx) {
            float dot = 0.0f;
            for (unsigned int j = lane; j < len; j += 32) dot += (gr[j] * w[j]) * xr[j];
            dot = warp_sum(dot);
            float c = r * (r * (r * (dot * inv_len)));
            float* d = dx + row * len;
            for (unsigned int j = lane; j < len; j += 32) d[j] = r * (gr[j] * w[j]) - xr[j] * c;
        }
        if (part) for (unsigned int j = lane; j < len; j += 32) mine[j] += gr[j] * (xr[j] * r);
    }
    if (!part) return;
    __syncthreads();
    float* out = part + (size_t)blockIdx.x * len;
    for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) {
        float s = acc[j];
        for (unsigned int k = 1; k < nw; ++k) s += acc[(size_t)k * len + j];
        out[j] = s;
    }
}

// One block walks its rows in order; thread t owns columns t, t + blockDim,
// ... of its partial row, which it keeps in `part` itself.
extern "C" __global__ void rms_norm_backward_block_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ g,
    const float* __restrict__ rstd, float* __restrict__ dx, float* __restrict__ part,
    unsigned int rows, unsigned int len, float inv_len, unsigned int rows_per_part
) {
    __shared__ float red[32];
    float* out = part ? part + (size_t)blockIdx.x * len : 0;
    if (out) for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) out[j] = 0.0f;
    size_t start = (size_t)blockIdx.x * rows_per_part;
    size_t end = start + rows_per_part < rows ? start + rows_per_part : rows;
    for (size_t row = start; row < end; ++row) {
        const float* xr = x + row * len;
        const float* gr = g + row * len;
        float r = rstd[row];
        if (dx) {
            float dot = 0.0f;
            for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) dot += (gr[j] * w[j]) * xr[j];
            dot = block_sum(dot, red);
            float c = r * (r * (r * (dot * inv_len)));
            float* d = dx + row * len;
            for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) d[j] = r * (gr[j] * w[j]) - xr[j] * c;
        }
        if (out) for (unsigned int j = threadIdx.x; j < len; j += blockDim.x) out[j] += gr[j] * (xr[j] * r);
    }
}

// dw[j] = part[0, j] + part[1, j] + ... + part[nparts - 1, j], in that order.
extern "C" __global__ void rms_norm_dw_kernel(
    const float* __restrict__ part, float* __restrict__ dw, unsigned int nparts, unsigned int len
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= len) return;
    float s = 0.0f;
    for (unsigned int b = 0; b < nparts; ++b) s += part[(size_t)b * len + j];
    dw[j] = s;
}
"#;

/// GELU (exact, erf form; op 0) or SiLU (op 1) over `n` elements, and the
/// local derivative into `deriv` unless it is null. Same formulas as the
/// CPU path in `ferrum_nn::activation`.
const SRC_ACTIVATION: &str = r#"
extern "C" __global__ void activation_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    float* __restrict__ deriv,
    unsigned int op,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    float y, d;
    if (op == 0) {
        // Phi(x) = erfc(-x / sqrt 2) / 2 keeps its precision for large negative x.
        float cdf = 0.5f * erfcf(-x * 0.70710678118654752f);
        y = x * cdf;
        d = cdf + x * 0.39894228040143268f * expf(-0.5f * x * x);
    } else {
        float s = 1.0f / (1.0f + expf(-x));
        y = x * s;
        d = s * (1.0f + x * (1.0f - s));
    }
    out[i] = y;
    if (deriv) deriv[i] = d;
}
"#;

/// GELU / SiLU backward from the forward input: `out = g * d`, with `d` the
/// derivative exactly as `activation_kernel` computes it, rounded to f32
/// before the product, so the result is bitwise that kernel's derivative
/// followed by a separate multiply.
const SRC_ACTIVATION_BACKWARD: &str = r#"
extern "C" __global__ void activation_backward_kernel(
    const float* __restrict__ in,
    const float* __restrict__ g,
    float* __restrict__ out,
    unsigned int op,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    float d;
    if (op == 0) {
        float cdf = 0.5f * erfcf(-x * 0.70710678118654752f);
        // Explicit fma: with `cdf` used only here the compiler may fuse its
        // product instead, which rounds differently from activation_kernel.
        d = fmaf(x * 0.39894228040143268f, expf(-0.5f * x * x), cdf);
    } else {
        float s = 1.0f / (1.0f + expf(-x));
        d = s * (1.0f + x * (1.0f - s));
    }
    out[i] = g[i] * d;
}
"#;

/// ReLU backward: the upstream gradient where the input is positive, else 0.
const SRC_RELU_BACKWARD: &str = r#"
extern "C" __global__ void relu_backward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ g,
    float* __restrict__ out,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] > 0.0f ? g[i] : 0.0f;
}
"#;

/// Embedding lookup: `out[r, :] = weight[idx[r], :]` for I64 indices. An
/// out-of-range index writes zeros and sets `*status = 1` (when `status`
/// is not null) instead of reading out of bounds.
const SRC_EMBEDDING: &str = r#"
extern "C" __global__ void embedding_kernel(
    const float* __restrict__ w,
    const long long* __restrict__ idx,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int num,
    unsigned int dim,
    unsigned int* status
) {
    unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * dim) return;
    unsigned int r = t / dim;
    unsigned int c = t % dim;
    long long k = idx[r];
    if (k < 0 || k >= (long long)num) {
        out[t] = 0.0f;
        if (status) *status = 1u;
        return;
    }
    out[t] = w[(size_t)k * dim + c];
}
"#;

/// Embedding backward: scatter-add each gradient row into the weight row it
/// was looked up from (`gw` must start zeroed). The padding row (when
/// `padding >= 0`) and out-of-range indices get nothing. Repeated indices
/// add up through `atomicAdd`, so the summation order is not fixed.
const SRC_EMBEDDING_BACKWARD: &str = r#"
extern "C" __global__ void embedding_backward_kernel(
    const float* __restrict__ g,
    const long long* __restrict__ idx,
    float* gw,
    unsigned int rows,
    unsigned int num,
    unsigned int dim,
    long long padding
) {
    unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * dim) return;
    unsigned int r = t / dim;
    unsigned int c = t % dim;
    long long k = idx[r];
    if (k < 0 || k >= (long long)num || k == padding) return;
    atomicAdd(&gw[(size_t)k * dim + c], g[t]);
}
"#;

/// Multi-tensor optimizer kernels over a table of tensors
/// (`ferrum_core::gpu::MtEntry`, 8 u64 each) and a chunk list (2 u64 each:
/// tensor index, first element). Every chunk is MT_CHUNK elements of one
/// tensor (fewer at a tensor's end) and is one block of MT_THREADS threads.
///
/// multi_sumsq_kernel: per chunk, thread k adds the f64 values of the f32
///   squares g*g of elements k, k + 256, ... in that order; the 256 sums
///   are then added in a fixed tree (shared memory, halves each round).
///   One f64 partial per chunk. No atomics.
/// multi_sumsq_final_kernel: one block; the same scheme over the partials
///   in chunk order. out[0] = sum, out[1] = sqrt(sum) (f64). With
///   max_norm > 0 and a finite norm: coef = max_norm / (norm + 1e-6) in
///   f64, and clip[0] = (float)coef, clip[1] = 1 when coef < 1 (otherwise
///   clip = {1, 0}): the same f64 arithmetic as clip_grad_norm_ on the host.
/// multi_adamw_kernel: the per-element update of Adam::step (adam.rs), the
///   same f32 operations in the same order, each rounded on its own
///   (__f*_rn: no contraction into fused multiply-adds). The gradient is
///   multiplied by clip[0] first when clip is given and clip[1] != 0. m and
///   v are read from m_in, v_in (flag bit 0: state present; otherwise the
///   first-update formulas) and written to m_out, v_out; p in place.
const SRC_MULTI_TENSOR: &str = r#"
#define MT_CHUNK 4096
#define MT_THREADS 256
struct MtEntry {
    unsigned long long p, g, m_in, v_in, m_out, v_out, n, flags;
};

__device__ __forceinline__ unsigned long long mt_chunk_len(const MtEntry& e, unsigned long long start) {
    unsigned long long len = e.n - start;
    return len > MT_CHUNK ? MT_CHUNK : len;
}

__device__ __forceinline__ double mt_block_sum(double* sh, double acc) {
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int s = MT_THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = sh[threadIdx.x] + sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}

extern "C" __global__ void multi_sumsq_kernel(
    const MtEntry* __restrict__ tab,
    const unsigned long long* __restrict__ chunks,
    double* __restrict__ partial
) {
    __shared__ double sh[MT_THREADS];
    const MtEntry e = tab[chunks[2 * blockIdx.x]];
    const unsigned long long start = chunks[2 * blockIdx.x + 1];
    const unsigned long long len = mt_chunk_len(e, start);
    const float* g = (const float*)e.g + start;
    double acc = 0.0;
    for (unsigned long long k = threadIdx.x; k < len; k += MT_THREADS) {
        float x = g[k];
        acc = acc + (double)__fmul_rn(x, x);
    }
    double total = mt_block_sum(sh, acc);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
}

extern "C" __global__ void multi_sumsq_final_kernel(
    const double* __restrict__ partial,
    unsigned int nparts,
    double max_norm,
    double* __restrict__ out,
    float* __restrict__ clip
) {
    __shared__ double sh[MT_THREADS];
    double acc = 0.0;
    for (unsigned int k = threadIdx.x; k < nparts; k += MT_THREADS) acc = acc + partial[k];
    double sum = mt_block_sum(sh, acc);
    if (threadIdx.x == 0) {
        double norm = sqrt(sum);
        out[0] = sum;
        out[1] = norm;
        float scale = 1.0f, clipped = 0.0f;
        if (max_norm > 0.0 && isfinite(norm)) {
            double coef = max_norm / (norm + 1e-6);
            if (coef < 1.0) {
                scale = (float)coef;
                clipped = 1.0f;
            }
        }
        if (clip) {
            clip[0] = scale;
            clip[1] = clipped;
        }
    }
}

extern "C" __global__ void multi_adamw_kernel(
    const MtEntry* __restrict__ tab,
    const unsigned long long* __restrict__ chunks,
    const float* __restrict__ clip,
    float decay, float b1, float omb1, float b2, float omb2,
    float ibc1, float ibc2, float eps, float lr,
    unsigned int has_wd
) {
    const MtEntry e = tab[chunks[2 * blockIdx.x]];
    const unsigned long long start = chunks[2 * blockIdx.x + 1];
    const unsigned long long len = mt_chunk_len(e, start);
    float* p = (float*)e.p + start;
    const float* g = (const float*)e.g + start;
    const bool st = (e.flags & 1ull) != 0;
    const float* mi = st ? (const float*)e.m_in + start : 0;
    const float* vi = st ? (const float*)e.v_in + start : 0;
    float* mo = (float*)e.m_out + start;
    float* vo = (float*)e.v_out + start;
    const bool clipped = clip != 0 && clip[1] != 0.0f;
    const float scale = clip != 0 ? clip[0] : 1.0f;
    for (unsigned long long k = threadIdx.x; k < len; k += MT_THREADS) {
        float pk = p[k];
        float gk = g[k];
        if (has_wd) pk = __fsub_rn(pk, __fmul_rn(pk, decay));
        if (clipped) gk = __fmul_rn(gk, scale);
        float m = st ? __fadd_rn(__fmul_rn(mi[k], b1), __fmul_rn(gk, omb1)) : __fmul_rn(gk, omb1);
        float q = __fmul_rn(gk, gk);
        float v = st ? __fadd_rn(__fmul_rn(vi[k], b2), __fmul_rn(q, omb2)) : __fmul_rn(q, omb2);
        mo[k] = m;
        vo[k] = v;
        float mh = __fmul_rn(m, ibc1);
        float vh = __fmul_rn(v, ibc2);
        float u = __fdiv_rn(mh, __fadd_rn(__fsqrt_rn(vh), eps));
        p[k] = __fsub_rn(pk, __fmul_rn(u, lr));
    }
}
"#;

/// Rotary embedding in the rotate-half layout, one thread per output
/// element. `x` is read through its strides (shape `[n0, n1, T, D]`, unit
/// dims padded in front); `cs`, `sn` are the contiguous `[T, D]` tables and
/// `y` is contiguous. With `half = D / 2`, `lo = d < half` and partner
/// `pd = d +- half`:
///   forward   y = x*cos + rot(x)*sin,     rot(x)[d]   = lo ? -x[pd] : x[pd]
///   backward  y = x*cos + rotT(x*sin),    rotT(v)[d]  = lo ? v[pd] : -v[pd]
/// (backward: `x` is dy, `y` is dx). Each product and the sum are rounded to
/// f32 on their own (__fmul_rn, __fadd_rn: no FMA), in the order of the
/// composed ops; the matmul by the +-1 matrix there is exact for finite
/// inputs, and negation is exact.
const SRC_ROPE: &str = r#"
extern "C" __global__ void rope_kernel(
    const float* __restrict__ x, const float* __restrict__ cs, const float* __restrict__ sn,
    float* __restrict__ y, unsigned int n1, unsigned int T, unsigned int D,
    long long s0, long long s1, long long sT, long long sD, unsigned int n, unsigned int backward)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int d = i % D;
    unsigned int q = i / D;
    unsigned int t = q % T;
    q /= T;
    unsigned int i1 = q % n1;
    unsigned int i0 = q / n1;
    long long base = (long long)i0 * s0 + (long long)i1 * s1 + (long long)t * sT;
    unsigned int half = D / 2;
    bool lo = d < half;
    unsigned int pd = lo ? d + half : d - half;
    float xv = x[base + (long long)d * sD];
    float xp = x[base + (long long)pd * sD];
    unsigned int tr = t * D;
    float a = __fmul_rn(xv, cs[tr + d]);
    float b;
    if (backward) {
        float m = __fmul_rn(xp, sn[tr + pd]);
        b = lo ? m : -m;
    } else {
        b = __fmul_rn(lo ? -xp : xp, sn[tr + d]);
    }
    y[i] = __fadd_rn(a, b);
}
"#;

/// Diagnostic embedding backward with a fixed summation order (selected by
/// `FERRUM_DETERMINISTIC_EMBEDDING=1`): one thread per weight element
/// `(k, c)` adds `g[r, c]` over the rows `r` with `idx[r] == k`, in
/// increasing `r`, and writes the sum (0 for unused rows and the padding
/// row). No atomics, so the result is the same on every run. Each thread
/// reads every index: `num * rows` index reads, fine for a diagnostic.
const SRC_EMBEDDING_BACKWARD_ORDERED: &str = r#"
extern "C" __global__ void embedding_backward_ordered_kernel(
    const float* __restrict__ g,
    const long long* __restrict__ idx,
    float* __restrict__ gw,
    unsigned int rows,
    unsigned int num,
    unsigned int dim,
    long long padding
) {
    unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num * dim) return;
    unsigned int k = t / dim;
    unsigned int c = t % dim;
    float acc = 0.0f;
    if ((long long)k != padding) {
        for (unsigned int r = 0; r < rows; ++r) {
            if (idx[r] == (long long)k) acc += g[(size_t)r * dim + c];
        }
    }
    gw[t] = acc;
}
"#;

/// `out[i] = value` over `n` elements.
const SRC_FILL: &str = r#"
extern "C" __global__ void fill_kernel(float* __restrict__ out, float value, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = value;
}
"#;

fn kernel_source(name: &str) -> &'static str {
    match name {
        SCALAR_KERNEL => SRC_SCALAR,
        BINARY_KERNEL => SRC_BINARY,
        UNARY_KERNEL => SRC_UNARY,
        REDUCE_SUM_KERNEL => SRC_REDUCE_SUM,
        STRIDED_BINARY_KERNEL => SRC_STRIDED_BINARY,
        STRIDED_COPY_KERNEL => SRC_STRIDED_COPY,
        FLAT_BINARY_KERNEL => SRC_FLAT_BINARY,
        EMBEDDING_BACKWARD_ORDERED_KERNEL => SRC_EMBEDDING_BACKWARD_ORDERED,
        n if n.starts_with("bcast_row_") || n.starts_with("bcast_col_") || n.starts_with("nd_binary_r") => {
            SRC_BCAST_BINARY
        }
        REDUCE_DIM_KERNEL => SRC_REDUCE_DIM,
        SOFTMAX_KERNEL => SRC_SOFTMAX,
        SOFTMAX_ROWS_WARP_KERNEL
        | SOFTMAX_ROWS_BLOCK_KERNEL
        | SOFTMAX_BACKWARD_ROWS_WARP_KERNEL
        | SOFTMAX_BACKWARD_ROWS_BLOCK_KERNEL
        | ATTN_SOFTMAX_WARP_KERNEL
        | ATTN_SOFTMAX_BLOCK_KERNEL
        | ATTN_SOFTMAX_BACKWARD_WARP_KERNEL
        | ATTN_SOFTMAX_BACKWARD_BLOCK_KERNEL => SRC_SOFTMAX_ROWS,
        RMS_NORM_WARP_KERNEL
        | RMS_NORM_BLOCK_KERNEL
        | RMS_NORM_BACKWARD_WARP_KERNEL
        | RMS_NORM_BACKWARD_BLOCK_KERNEL
        | RMS_NORM_DW_KERNEL => SRC_RMS_NORM,
        MULTI_SUMSQ_KERNEL | MULTI_SUMSQ_FINAL_KERNEL | MULTI_ADAMW_KERNEL => SRC_MULTI_TENSOR,
        ACTIVATION_KERNEL => SRC_ACTIVATION,
        // Diagnostic: the gelu derivative as 047aaa4 wrote it ("plain"), or
        // with one of its two possible fusions written out.
        ACTIVATION_BACKWARD_KERNEL => match std::env::var("FERRUM_GELU_VARIANT") {
            Ok(v) => {
                let fixed = "d = fmaf(x * 0.39894228040143268f, expf(-0.5f * x * x), cdf);";
                assert!(SRC_ACTIVATION_BACKWARD.contains(fixed));
                let new = match v.as_str() {
                    "plain" => "d = cdf + x * 0.39894228040143268f * expf(-0.5f * x * x);",
                    "fuse_cdf" => "d = fmaf(0.5f, erfcf(-x * 0.70710678118654752f), x * 0.39894228040143268f * expf(-0.5f * x * x));",
                    "fuse_exp" => fixed,
                    _ => panic!("FERRUM_GELU_VARIANT={v}"),
                };
                Box::leak(SRC_ACTIVATION_BACKWARD.replace(fixed, new).into_boxed_str())
            }
            Err(_) => SRC_ACTIVATION_BACKWARD,
        },
        RELU_BACKWARD_KERNEL => SRC_RELU_BACKWARD,
        EMBEDDING_KERNEL => SRC_EMBEDDING,
        EMBEDDING_BACKWARD_KERNEL => SRC_EMBEDDING_BACKWARD,
        FILL_KERNEL => SRC_FILL,
        ROPE_KERNEL => SRC_ROPE,
        _ => unreachable!("unknown kernel: {name}"),
    }
}

// ── NVRTC / Driver FFI ────────────────────────────────────────────────

type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i8,
    *const i8,
    i32,
    *const *const i8,
    *const *const i8,
) -> i32;
type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type NvrtcCompileProgramFn = unsafe extern "C" fn(*mut c_void, i32, *const *const i8) -> i32;
type NvrtcGetPTXSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetPTXFn = unsafe extern "C" fn(*mut c_void, *mut i8) -> i32;
type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetProgramLogFn = unsafe extern "C" fn(*mut c_void, *mut i8) -> i32;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const i8) -> i32;

const NVRTC_SUCCESS: i32 = 0;

/// Compile CUDA C source to NUL-terminated PTX with NVRTC.
///
/// No architecture flag is passed: NVRTC's baseline PTX target is
/// forward-compatible, and the driver JIT-compiles it for the GPU
/// actually present at `cuModuleLoadData` time.
fn nvrtc_compile_source(source: &str, name: &str) -> CudaResult<Vec<u8>> {
    unsafe {
        let create_fn: NvrtcCreateProgramFn = resolve_nvrtc_symbol("nvrtcCreateProgram")?;
        let compile_fn: NvrtcCompileProgramFn = resolve_nvrtc_symbol("nvrtcCompileProgram")?;
        let destroy_fn: NvrtcDestroyProgramFn = resolve_nvrtc_symbol("nvrtcDestroyProgram")?;

        let c_source = CString::new(source).unwrap();
        let c_name = CString::new(name).unwrap();

        let mut prog: *mut c_void = std::ptr::null_mut();
        let result = (create_fn)(
            &mut prog,
            c_source.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        if result != NVRTC_SUCCESS {
            return Err(CudaError::DriverError {
                message: format!("nvrtcCreateProgram ({name}) failed: {result}"),
            });
        }

        // No --use_fast_math: fast-math powf(x, y) is exp2(y*log2(x)),
        // which is NaN for negative x — and Adam squares gradients
        // (pow(x, 2.0)) that are routinely negative. These element-wise
        // kernels are bandwidth-bound, so precise math costs ~nothing.
        let result = (compile_fn)(prog, 0, std::ptr::null());
        if result != NVRTC_SUCCESS {
            let mut log = String::new();
            if let (Ok(log_size_fn), Ok(log_fn)) = (
                resolve_nvrtc_symbol::<NvrtcGetProgramLogSizeFn>("nvrtcGetProgramLogSize"),
                resolve_nvrtc_symbol::<NvrtcGetProgramLogFn>("nvrtcGetProgramLog"),
            ) {
                let mut log_size: usize = 0;
                (log_size_fn)(prog, &mut log_size);
                let mut buf = vec![0u8; log_size];
                (log_fn)(prog, buf.as_mut_ptr() as *mut i8);
                log = crate::fusion::compiler::nvrtc_log_text(&buf);
            }
            (destroy_fn)(&mut prog);
            return Err(CudaError::DriverError {
                message: format!("nvrtcCompileProgram ({name}) failed: {log}"),
            });
        }

        let ptx_size_fn: NvrtcGetPTXSizeFn = resolve_nvrtc_symbol("nvrtcGetPTXSize")?;
        let ptx_fn: NvrtcGetPTXFn = resolve_nvrtc_symbol("nvrtcGetPTX")?;

        let mut ptx_size: usize = 0;
        (ptx_size_fn)(prog, &mut ptx_size);
        let mut ptx = vec![0u8; ptx_size];
        (ptx_fn)(prog, ptx.as_mut_ptr() as *mut i8);
        (destroy_fn)(&mut prog);

        // cuModuleLoadData requires a NUL terminator; nvrtcGetPTXSize
        // includes one, but guarantee it regardless.
        if ptx.last() != Some(&0) {
            ptx.push(0);
        }
        Ok(ptx)
    }
}

/// Load PTX into the current CUDA context and resolve the kernel function.
fn load_kernel_function(ptx: &[u8], name: &str) -> CudaResult<(*mut c_void, *mut c_void)> {
    unsafe {
        let load_fn: CuModuleLoadDataFn = resolve_nvrtc_symbol("cuModuleLoadData")?;
        let get_fn: CuModuleGetFunctionFn = resolve_nvrtc_symbol("cuModuleGetFunction")?;

        let mut module: *mut c_void = std::ptr::null_mut();
        let result = (load_fn)(&mut module, ptx.as_ptr() as *const c_void);
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cuModuleLoadData ({name}) failed: {result}"),
            });
        }

        let c_name = CString::new(name).unwrap();
        let mut function: *mut c_void = std::ptr::null_mut();
        let result = (get_fn)(&mut function, module, c_name.as_ptr());
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cuModuleGetFunction ({name}) failed: {result}"),
            });
        }

        Ok((module, function))
    }
}

// ── Kernel Cache ──────────────────────────────────────────────────────

/// A loaded kernel function. The module is kept alive for the lifetime
/// of the process (never unloaded), so the function pointer stays valid.
#[derive(Clone, Copy)]
struct CachedKernel {
    function: *mut c_void,
    _module: *mut c_void,
}

// SAFETY: kernel handles are valid within the CUDA context and are only
// dereferenced by the driver.
unsafe impl Send for CachedKernel {}
unsafe impl Sync for CachedKernel {}

lazy_static! {
    /// NVRTC compilation results per kernel (compile once per process;
    /// failures are cached too — NVRTC availability doesn't change).
    static ref PTX_CACHE: Mutex<HashMap<&'static str, CudaResult<Vec<u8>>>> =
        Mutex::new(HashMap::new());
    /// Loaded `CUfunction` handles per kernel name. Only successes are
    /// cached: a module load can fail transiently (e.g. no current
    /// context yet) and is retried on the next call.
    static ref KERNEL_CACHE: Mutex<HashMap<&'static str, CachedKernel>> =
        Mutex::new(HashMap::new());
}

/// Get (compiling and loading on first use) the function handle for a kernel.
fn get_kernel(name: &'static str) -> CudaResult<*mut c_void> {
    init_cuda()?;

    if let Some(k) = KERNEL_CACHE.lock().get(name) {
        return Ok(k.function);
    }

    let ptx = {
        let mut cache = PTX_CACHE.lock();
        cache
            .entry(name)
            .or_insert_with(|| nvrtc_compile_source(kernel_source(name), name))
            .clone()
    }?;

    let (module, function) = load_kernel_function(&ptx, name)?;
    KERNEL_CACHE.lock().insert(
        name,
        CachedKernel {
            function,
            _module: module,
        },
    );
    Ok(function)
}

// ── Public Launch API ─────────────────────────────────────────────────

/// `cuLaunchKernel` on the default stream, counted as an unnamed op
/// (`"kernel"`). FERRUM's own launchers use [`cuda_launch_kernel_op`].
pub fn cuda_launch_kernel(
    f: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem: u32,
    args: &mut [*mut c_void],
) -> CudaResult<()> {
    cuda_launch_kernel_op("kernel", f, grid, block, shared_mem, args)
}

/// `cuLaunchKernel` on the default stream, attributed to op `op` in
/// `ferrum_core::gpu::op_stats` when op attribution is on.
pub fn cuda_launch_kernel_op(
    op: &'static str,
    f: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem: u32,
    args: &mut [*mut c_void],
) -> CudaResult<()> {
    cuda_launch_kernel_desc(op, || LaunchDesc { sig: "?".into(), flags: String::new(), bytes: 0 }, f, grid, block, shared_mem, args)
}

/// [`cuda_launch_kernel_op`] with a description of the operands for
/// `ferrum_core::gpu::launch_stats`. `desc` runs only when op attribution
/// is on; the grid and block sizes are appended to its signature.
pub fn cuda_launch_kernel_desc(
    op: &'static str,
    desc: impl FnOnce() -> LaunchDesc,
    f: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem: u32,
    args: &mut [*mut c_void],
) -> CudaResult<()> {
    let resolve = |name: &str| -> CudaResult<unsafe extern "C" fn(
        *mut c_void,
        u32, u32, u32,
        u32, u32, u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32> {
        let c_name = CString::new(name).unwrap();
        let lib_name = CString::new("libcuda.so.1").unwrap();
        unsafe {
            let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err(CudaError::NotAvailable);
            }
            let ptr = libc::dlsym(lib, c_name.as_ptr());
            libc::dlclose(lib);
            if ptr.is_null() {
                return Err(CudaError::NotAvailable);
            }
            Ok(std::mem::transmute(ptr))
        }
    };

    use ferrum_core::gpu::{note, record_op_desc, GpuEvent};
    note(GpuEvent::SymbolLookup, 0);
    let launch = resolve("cuLaunchKernel")?;
    let desc = || {
        let mut d = desc();
        d.sig = format!("{} grid={}x{}", d.sig, grid.0 as u64 * grid.1 as u64 * grid.2 as u64, block.0 * block.1 * block.2);
        Some(d)
    };
    let result = record_op_desc(GpuEvent::Launch, op, 0, desc, || unsafe {
        launch(
            f,
            grid.0, grid.1, grid.2,
            block.0, block.1, block.2,
            shared_mem,
            std::ptr::null_mut(), // stream (null = default stream)
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    });
    if result != 0 {
        return Err(CudaError::DriverError {
            message: format!("cuLaunchKernel failed: {result}"),
        });
    }
    Ok(())
}


// ── Launch descriptions for attribution (ferrum_core::gpu::launch_stats) ──
// Built only while op attribution is on.

use ferrum_core::gpu::LaunchDesc;

fn dims_str(d: &[usize]) -> String {
    format!("[{}]", d.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
}

/// One strided input over output `dims`: `([shape]{strides}`, layout flag,
/// distinct elements read)`. The shape shows broadcast (stride-0)
/// dimensions as 1. Layout: `contig` (row-major, dimensions of size 1
/// ignored), `bcast` (a stride-0 dimension of size > 1), else `strided`.
fn view_desc(dims: &[usize], strides: &[usize]) -> (String, &'static str, u64) {
    let shape: Vec<usize> = dims.iter().zip(strides).map(|(&d, &s)| if s == 0 && d > 1 { 1 } else { d }).collect();
    let distinct: u64 = shape.iter().map(|&d| d as u64).product();
    let bcast = dims.iter().zip(strides).any(|(&d, &s)| d > 1 && s == 0);
    let mut expect = 1usize;
    let mut contig = true;
    for (&d, &s) in dims.iter().zip(strides).rev() {
        if d > 1 && s != expect {
            contig = false;
        }
        expect *= d;
    }
    let flag = if bcast { "bcast" } else if contig { "contig" } else { "strided" };
    (format!("{}{}", dims_str(&shape), dims_str(strides).replace('[', "{").replace(']', "}")), flag, distinct)
}

/// A contiguous op over `n` elements reading `inputs` arrays and writing
/// `outputs`.
fn flat_desc(n: usize, inputs: u64, outputs: u64) -> LaunchDesc {
    LaunchDesc { sig: format!("[{n}]"), flags: "contig".into(), bytes: 4 * n as u64 * (inputs + outputs) }
}

// ── Op names for attribution (ferrum_core::gpu::op_stats) ─────────────

/// Name of a binary op code (`GpuBinaryOp`); `strided` for the
/// strided/broadcast kernel, which is what tensor ops use.
fn binary_op_name(code: u32, strided: bool) -> &'static str {
    match (code, strided) {
        (0, true) => "add",
        (1, true) => "sub",
        (2, true) => "mul",
        (3, true) => "div",
        (0, false) => "add_contig",
        (1, false) => "sub_contig",
        (2, false) => "mul_contig",
        (3, false) => "div_contig",
        _ => "binary_other",
    }
}

/// Name of a binary op code on `flat_binary_kernel`, the contiguous
/// same-shape path of tensor ops.
fn flat_binary_op_name(code: u32) -> &'static str {
    ["add_flat", "sub_flat", "mul_flat", "div_flat"].get(code as usize).copied().unwrap_or("binary_other")
}

/// Name of a unary op code (`GpuUnaryOp`).
fn unary_op_name(code: u32) -> &'static str {
    ["neg", "exp", "log", "sqrt", "abs", "relu", "sigmoid", "tanh"].get(code as usize).copied().unwrap_or("unary_other")
}

/// Name of a scalar op code (`GpuScalarOp`).
fn scalar_op_name(code: u32) -> &'static str {
    ["add_scalar", "sub_scalar", "mul_scalar", "div_scalar", "pow_scalar"]
        .get(code as usize)
        .copied()
        .unwrap_or("scalar_other")
}

/// Name of an activation op code (`GpuActivation`), with `+deriv` when the
/// launch also writes the derivative.
fn activation_op_name(code: u32, deriv: bool) -> &'static str {
    match (code, deriv) {
        (0, false) => "gelu",
        (0, true) => "gelu+deriv",
        (1, false) => "silu",
        (1, true) => "silu+deriv",
        _ => "activation_other",
    }
}

/// Launch the binary element-wise kernel on GPU.
pub fn launch_binary(
    a_ptr: u64,
    b_ptr: u64,
    out_ptr: u64,
    op_code: u32,
    n: u32,
) -> CudaResult<()> {
    assert!(a_ptr != 0, "null input pointer (a) in binary_kernel");
    assert!(b_ptr != 0, "null input pointer (b) in binary_kernel");
    assert!(out_ptr != 0, "null output pointer in binary_kernel");
    assert!(n > 0, "zero elements in binary_kernel");

    let f = get_kernel(BINARY_KERNEL)?;
    let block = 256u32;
    let grid = (n + block - 1) / block;
    assert!(grid > 0, "zero grid in binary_kernel");

    let mut a = a_ptr as *mut c_void;
    let mut b = b_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut op = op_code;
    let mut count = n;

    let mut args: [*mut c_void; 5] = [
        &mut a as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
    ];

    cuda_launch_kernel_desc(binary_op_name(op_code, false), || flat_desc(n as usize, 2, 1), f, (grid, 1, 1), (block, 1, 1), 0, &mut args)
}

/// Launch the unary element-wise kernel on GPU.
pub fn launch_unary(in_ptr: u64, out_ptr: u64, op_code: u32, n: u32) -> CudaResult<()> {
    assert!(in_ptr != 0, "null input pointer in unary_kernel");
    assert!(out_ptr != 0, "null output pointer in unary_kernel");
    assert!(n > 0, "zero elements in unary_kernel");

    let f = get_kernel(UNARY_KERNEL)?;
    let block = 256u32;
    let grid = (n + block - 1) / block;
    assert!(grid > 0, "zero grid in unary_kernel");

    let mut inp = in_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut op = op_code;
    let mut count = n;

    let mut args: [*mut c_void; 4] = [
        &mut inp as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
    ];

    cuda_launch_kernel_desc(unary_op_name(op_code), || flat_desc(n as usize, 1, 1), f, (grid, 1, 1), (block, 1, 1), 0, &mut args)
}

/// Launch the reduction kernel (sum) on GPU.
pub fn launch_reduce_sum(in_ptr: u64, out_ptr: u64, n: u32) -> CudaResult<()> {
    assert!(in_ptr != 0, "null input pointer in reduce_sum_kernel");
    assert!(out_ptr != 0, "null output pointer in reduce_sum_kernel");
    assert!(n > 0, "zero elements in reduce_sum_kernel");

    let f = get_kernel(REDUCE_SUM_KERNEL)?;

    let mut inp = in_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut count = n;

    let mut args: [*mut c_void; 3] = [
        &mut inp as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
    ];

    // Single block; the kernel grid-strides over the input and uses a
    // static __shared__ array, so no dynamic shared memory is needed.
    let desc = || LaunchDesc { sig: format!("[{n}]->[1]"), flags: "contig".into(), bytes: 4 * (n as u64 + 1) };
    cuda_launch_kernel_desc("sum", desc, f, (1, 1, 1), (256, 1, 1), 0, &mut args)
}

/// Launch the scalar broadcast kernel on GPU.
pub fn launch_scalar(a_ptr: u64, out_ptr: u64, op_code: u32, scalar: f32, n: u32) -> CudaResult<()> {
    assert!(a_ptr != 0, "null input pointer in scalar_kernel");
    assert!(out_ptr != 0, "null output pointer in scalar_kernel");
    assert!(n > 0, "zero elements in scalar_kernel");

    let f = get_kernel(SCALAR_KERNEL)?;
    let block = 256u32;
    let grid = (n + block - 1) / block;
    assert!(grid > 0, "zero grid in scalar_kernel");

    let mut a = a_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut op = op_code;
    let mut s = scalar;
    let mut count = n;

    let mut args: [*mut c_void; 5] = [
        &mut a as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut s as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
    ];

    cuda_launch_kernel_desc(scalar_op_name(op_code), || flat_desc(n as usize, 1, 1), f, (grid, 1, 1), (block, 1, 1), 0, &mut args)
}

/// Pad dims (with 1) and strides (with 0) to `MAX_STRIDED_DIMS`.
fn pad_dims_strides(dims: &[usize], strides: &[usize]) -> CudaResult<([u32; 6], [u32; 6], u32)> {
    if dims.len() > MAX_STRIDED_DIMS || strides.len() != dims.len() {
        return Err(CudaError::InvalidArgument {
            message: format!(
                "strided kernel supports rank <= {MAX_STRIDED_DIMS}, got dims {dims:?} / strides {strides:?}"
            ),
        });
    }
    let mut d = [1u32; 6];
    let mut s = [0u32; 6];
    for i in 0..dims.len() {
        d[i] = dims[i] as u32;
        s[i] = strides[i] as u32;
    }
    Ok((d, s, dims.len().max(1) as u32))
}

/// Launch the strided/broadcast binary kernel: contiguous `out[dims]` from
/// strided `a` and `b` (stride 0 = broadcast dimension).
pub fn launch_strided_binary(
    a_ptr: u64,
    b_ptr: u64,
    out_ptr: u64,
    op_code: u32,
    dims: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> CudaResult<()> {
    let n: usize = dims.iter().product::<usize>().max(1);
    let (d, astr, ndim) = pad_dims_strides(dims, a_strides)?;
    let (_, bstr, _) = pad_dims_strides(dims, b_strides)?;

    let f = get_kernel(STRIDED_BINARY_KERNEL)?;
    let block = 256u32;
    let grid = ((n as u32) + block - 1) / block;

    let mut a = a_ptr as *mut c_void;
    let mut b = b_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut op = op_code;
    let mut count = n as u32;
    let mut nd = ndim;
    let mut dv = d;
    let mut av = astr;
    let mut bv = bstr;

    let mut args: Vec<*mut c_void> = vec![
        &mut a as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
        &mut nd as *mut _ as *mut c_void,
    ];
    for i in 0..6 {
        args.push(&mut dv[i] as *mut _ as *mut c_void);
    }
    for i in 0..6 {
        args.push(&mut av[i] as *mut _ as *mut c_void);
    }
    for i in 0..6 {
        args.push(&mut bv[i] as *mut _ as *mut c_void);
    }

    let desc = || {
        let (sa, fa, na) = view_desc(dims, a_strides);
        let (sb, fb, nb) = view_desc(dims, b_strides);
        LaunchDesc {
            sig: format!("out{} a{sa} b{sb}", dims_str(dims)),
            flags: format!("a={fa},b={fb}"),
            bytes: 4 * (na + nb + n as u64),
        }
    };
    cuda_launch_kernel_desc(binary_op_name(op_code, true), desc, f, (grid, 1, 1), (block, 1, 1), 0, &mut args)
}

// ── Broadcast / strided binary path ────────────────────────────────

/// An element-wise binary op's iteration space after coalescing: `dims`
/// (innermost last) with the element strides of `a` and `b` over them. The
/// output is contiguous over `dims`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedBinary {
    pub dims: Vec<usize>,
    pub a: Vec<usize>,
    pub b: Vec<usize>,
}

/// Drop size-1 dimensions, then merge each dimension into the one outside
/// it wherever both operands step through the pair as through one
/// dimension (`stride[outer] == stride[inner] * dim[inner]`; broadcast
/// stride 0 on both qualifies). The contiguous output always merges. The
/// element order, and so each output index, is unchanged. Rank 0 becomes
/// `[1]`.
pub fn coalesce_binary(dims: &[usize], a_strides: &[usize], b_strides: &[usize]) -> CoalescedBinary {
    let mut c = CoalescedBinary { dims: Vec::new(), a: Vec::new(), b: Vec::new() };
    for i in 0..dims.len() {
        let (d, sa, sb) = (dims[i], a_strides[i], b_strides[i]);
        if d == 1 {
            continue;
        }
        if let (Some(pd), Some(pa), Some(pb)) = (c.dims.last().copied(), c.a.last().copied(), c.b.last().copied()) {
            if pa == sa.saturating_mul(d) && pb == sb.saturating_mul(d) {
                *c.dims.last_mut().unwrap() = pd * d;
                *c.a.last_mut().unwrap() = sa;
                *c.b.last_mut().unwrap() = sb;
                continue;
            }
        }
        c.dims.push(d);
        c.a.push(sa);
        c.b.push(sb);
    }
    if c.dims.is_empty() {
        c = CoalescedBinary { dims: vec![1], a: vec![0], b: vec![0] };
    }
    c
}

/// Which kernel a coalesced binary op runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcastKind {
    /// `[R,C]` and a row `[1,C]`; `vec_first` when `a` is the row.
    Row { vec_first: bool },
    /// `[R,C]` and a column `[R,1]`; `vec_first` when `a` is the column.
    Col { vec_first: bool },
    /// Anything else: the general kernel for this rank.
    Nd,
}

/// Row or column broadcast when the coalesced view is `[R,C]` with one
/// operand contiguous (`{C,1}`) and the other `{0,1}` (a row) or `{1,0}` (a
/// column); otherwise [`BcastKind::Nd`].
pub fn classify_binary(c: &CoalescedBinary) -> BcastKind {
    if c.dims.len() != 2 {
        return BcastKind::Nd;
    }
    let full = [c.dims[1], 1];
    let (a, b) = ([c.a[0], c.a[1]], [c.b[0], c.b[1]]);
    match (a == full, b == full) {
        (true, false) if b == [0, 1] => BcastKind::Row { vec_first: false },
        (false, true) if a == [0, 1] => BcastKind::Row { vec_first: true },
        (true, false) if b == [1, 0] => BcastKind::Col { vec_first: false },
        (false, true) if a == [1, 0] => BcastKind::Col { vec_first: true },
        _ => BcastKind::Nd,
    }
}

/// Largest value below which the `_u32` kernels index safely: every element
/// index and operand offset must be < 2^31.
const BCAST_U32_LIMIT: u128 = 1 << 31;

/// Whether the coalesced op needs the `_u64` kernels: `n` elements, or the
/// largest offset reached in `a` or `b` (sum of `(dim - 1) * stride`), at
/// or above 2^31. Pure arithmetic on the shape, so it is testable without
/// allocating anything.
pub fn bcast_needs_u64(c: &CoalescedBinary) -> bool {
    let n: u128 = c.dims.iter().map(|&d| d as u128).product();
    let reach = |s: &[usize]| -> u128 { c.dims.iter().zip(s).map(|(&d, &s)| (d as u128 - 1) * s as u128).sum() };
    n >= BCAST_U32_LIMIT || reach(&c.a) >= BCAST_U32_LIMIT || reach(&c.b) >= BCAST_U32_LIMIT
}

/// Test hook: when set, every broadcast/strided launch uses the `_u64`
/// kernels, so they can be checked against references on small tensors.
static BCAST_FORCE_U64: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Force the `_u64` broadcast kernels for every launch (`true`) or pick by
/// size again (`false`). For tests only (gpu_smoke); it is process-wide.
pub fn set_bcast_force_u64(on: bool) {
    BCAST_FORCE_U64.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Threads per block and most blocks of the broadcast kernels (grid-stride
/// beyond that).
const BCAST_BLOCK: u32 = 256;
const BCAST_MAX_BLOCKS: u64 = 4096;

fn bcast_grid(items: usize) -> u32 {
    (items as u64).div_ceil(BCAST_BLOCK as u64).clamp(1, BCAST_MAX_BLOCKS) as u32
}

/// Name of a binary op code on the broadcast kernels: `<op>_row`,
/// `<op>_col` or `<op>_nd`.
fn bcast_op_name(code: u32, kind: BcastKind) -> &'static str {
    const ROW: [&str; 4] = ["add_row", "sub_row", "mul_row", "div_row"];
    const COL: [&str; 4] = ["add_col", "sub_col", "mul_col", "div_col"];
    const ND: [&str; 4] = ["add_nd", "sub_nd", "mul_nd", "div_nd"];
    let names = match kind {
        BcastKind::Row { .. } => &ROW,
        BcastKind::Col { .. } => &COL,
        BcastKind::Nd => &ND,
    };
    names.get(code as usize).copied().unwrap_or("binary_other")
}

/// `#[repr(C)]` twins of the kernel's `NdArgs<I>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NdArgs32 {
    d: [u32; 6],
    sa: [u32; 6],
    sb: [u32; 6],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct NdArgs64 {
    d: [u64; 6],
    sa: [u64; 6],
    sb: [u64; 6],
}

/// Launch a broadcast or strided binary op: `out[dims] = a OP b` into a
/// contiguous output, with `a` and `b` described by element strides over
/// `dims` (stride 0 broadcasts). Coalesces the dimensions and runs the
/// row, column or general kernel ([`classify_binary`]); op codes other
/// than 0-3, or a rank above `MAX_STRIDED_DIMS`, go to
/// [`launch_strided_binary`].
pub fn launch_broadcast_binary(
    a_ptr: u64,
    b_ptr: u64,
    out_ptr: u64,
    op_code: u32,
    dims: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> CudaResult<()> {
    if op_code > 3
        || dims.len() > MAX_STRIDED_DIMS
        || a_strides.len() != dims.len()
        || b_strides.len() != dims.len()
        || dims.iter().product::<usize>() == 0
    {
        return launch_strided_binary(a_ptr, b_ptr, out_ptr, op_code, dims, a_strides, b_strides);
    }
    let c = coalesce_binary(dims, a_strides, b_strides);
    let n: usize = c.dims.iter().product();
    let wide = bcast_needs_u64(&c) || BCAST_FORCE_U64.load(std::sync::atomic::Ordering::Relaxed);
    let kind = classify_binary(&c);

    let mut a = a_ptr as *mut c_void;
    let mut b = b_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut op = op_code;

    // Description for attribution: the operands as given (so groups match
    // the strided kernel's), then the path, the coalesced dims and widths.
    let layout = |extra: String| {
        let c = &c;
        move || {
            let (sa, fa, na) = view_desc(dims, a_strides);
            let (sb, fb, nb) = view_desc(dims, b_strides);
            LaunchDesc {
                sig: format!("out{} a{sa} b{sb}", dims_str(dims)),
                flags: format!("a={fa},b={fb},{extra}{},{}", dims_str(&c.dims), if wide { "u64" } else { "u32" }),
                bytes: 4 * (na + nb + n as u64),
            }
        }
    };

    match kind {
        BcastKind::Row { vec_first } | BcastKind::Col { vec_first } => {
            let row = matches!(kind, BcastKind::Row { .. });
            let cols = c.dims[1];
            let (full_ptr, vec_ptr) = if vec_first { (b_ptr, a_ptr) } else { (a_ptr, b_ptr) };
            let aligned = (full_ptr | out_ptr | if row { vec_ptr } else { 0 }) & 15 == 0;
            let vec4 = cols % 4 == 0 && aligned;
            let mut full = full_ptr as *mut c_void;
            let mut vecp = vec_ptr as *mut c_void;
            let mut vf = vec_first as u32;
            let mut v4 = vec4 as u32;
            let (mut n32, mut c32, mut n64, mut c64) = (n as u32, cols as u32, n as u64, cols as u64);
            let mut args: Vec<*mut c_void> = vec![
                &mut full as *mut _ as *mut c_void,
                &mut vecp as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut vf as *mut _ as *mut c_void,
                &mut v4 as *mut _ as *mut c_void,
            ];
            if wide {
                args.push(&mut n64 as *mut _ as *mut c_void);
                args.push(&mut c64 as *mut _ as *mut c_void);
            } else {
                args.push(&mut n32 as *mut _ as *mut c_void);
                args.push(&mut c32 as *mut _ as *mut c_void);
            }
            let names = if row { BCAST_ROW_KERNELS } else { BCAST_COL_KERNELS };
            let f = get_kernel(names[wide as usize])?;
            let grid = bcast_grid(if vec4 { n / 4 } else { n });
            let extra = format!("{},{},", if row { "row" } else { "col" }, if vec4 { "vec4" } else { "scalar" });
            cuda_launch_kernel_desc(bcast_op_name(op_code, kind), layout(extra), f, (grid, 1, 1), (BCAST_BLOCK, 1, 1), 0, &mut args)
        }
        BcastKind::Nd => {
            let rank = c.dims.len();
            let mut p32 = NdArgs32 { d: [1; 6], sa: [0; 6], sb: [0; 6] };
            let mut p64 = NdArgs64 { d: [1; 6], sa: [0; 6], sb: [0; 6] };
            for i in 0..rank {
                (p32.d[i], p32.sa[i], p32.sb[i]) = (c.dims[i] as u32, c.a[i] as u32, c.b[i] as u32);
                (p64.d[i], p64.sa[i], p64.sb[i]) = (c.dims[i] as u64, c.a[i] as u64, c.b[i] as u64);
            }
            let (mut n32, mut n64) = (n as u32, n as u64);
            let mut args: Vec<*mut c_void> = vec![
                &mut a as *mut _ as *mut c_void,
                &mut b as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
            ];
            if wide {
                args.push(&mut n64 as *mut _ as *mut c_void);
                args.push(&mut p64 as *mut _ as *mut c_void);
            } else {
                args.push(&mut n32 as *mut _ as *mut c_void);
                args.push(&mut p32 as *mut _ as *mut c_void);
            }
            let f = get_kernel(ND_BINARY_KERNELS[rank - 1][wide as usize])?;
            let grid = bcast_grid(n);
            cuda_launch_kernel_desc(bcast_op_name(op_code, kind), layout(format!("nd{rank}")), f, (grid, 1, 1), (BCAST_BLOCK, 1, 1), 0, &mut args)
        }
    }
}

/// Threads per block of `flat_binary_kernel`.
const FLAT_BLOCK: u32 = 256;
/// Most blocks `flat_binary_kernel` is launched with; larger inputs loop
/// (grid-stride) instead of growing the grid.
const FLAT_MAX_BLOCKS: u64 = 4096;

/// Whether `launch_flat_binary` applies: op add, sub, mul or div (codes
/// 0-3), at least one element, rank within `MAX_STRIDED_DIMS` (as on the
/// strided path), and both inputs laid out row-major over `dims` with no
/// broadcast: every dimension of size > 1 has the row-major stride
/// (dimensions of size 1 do not move through memory, so their stride is
/// ignored). The output of `binary_f32` is always contiguous.
pub fn flat_binary_applies(op_code: u32, dims: &[usize], a_strides: &[usize], b_strides: &[usize]) -> bool {
    let row_major = |strides: &[usize]| {
        if strides.len() != dims.len() {
            return false;
        }
        let mut expect = 1usize;
        for (&d, &s) in dims.iter().zip(strides).rev() {
            if d > 1 && s != expect {
                return false;
            }
            expect = expect.saturating_mul(d);
        }
        true
    };
    op_code <= 3
        && dims.len() <= MAX_STRIDED_DIMS
        && dims.iter().product::<usize>() > 0
        && row_major(a_strides)
        && row_major(b_strides)
}

/// Grid size of `flat_binary_kernel` for `n` elements: one thread per
/// float4 when every pointer is 16-byte aligned (the `n % 4` tail is taken
/// by the first threads), one per element otherwise; at most
/// `FLAT_MAX_BLOCKS` blocks of `FLAT_BLOCK`.
fn flat_binary_grid(n: usize, aligned: bool) -> u32 {
    let items = if aligned { (n / 4).max(n % 4) } else { n } as u64;
    items.div_ceil(FLAT_BLOCK as u64).clamp(1, FLAT_MAX_BLOCKS) as u32
}

/// Launch `flat_binary_kernel`: `out = a OP b` over the contiguous
/// `dims`, for inputs that pass [`flat_binary_applies`] (`dims` and the
/// strides are checked again here and describe the launch).
pub fn launch_flat_binary(
    a_ptr: u64,
    b_ptr: u64,
    out_ptr: u64,
    op_code: u32,
    dims: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> CudaResult<()> {
    if !flat_binary_applies(op_code, dims, a_strides, b_strides) {
        return Err(CudaError::InvalidArgument {
            message: format!(
                "flat_binary_kernel: op {op_code} over {dims:?} with strides {a_strides:?} and {b_strides:?} is not contiguous same-shape add/sub/mul/div"
            ),
        });
    }
    assert!(a_ptr != 0 && b_ptr != 0 && out_ptr != 0, "null pointer in flat_binary_kernel");
    let n: usize = dims.iter().product();
    let aligned = (a_ptr | b_ptr | out_ptr) & 15 == 0;

    let f = get_kernel(FLAT_BINARY_KERNEL)?;
    let grid = flat_binary_grid(n, aligned);

    let mut a = a_ptr as *mut c_void;
    let mut b = b_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut op = op_code;
    let mut count = n;
    let mut args: [*mut c_void; 5] = [
        &mut a as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
    ];

    let desc = || {
        let (sa, _, _) = view_desc(dims, a_strides);
        let (sb, _, _) = view_desc(dims, b_strides);
        LaunchDesc {
            sig: format!("out{} a{sa} b{sb}", dims_str(dims)),
            flags: format!("a=contig,b=contig,{}", if aligned { "vec4" } else { "scalar" }),
            bytes: 4 * 3 * n as u64,
        }
    };
    cuda_launch_kernel_desc(flat_binary_op_name(op_code), desc, f, (grid, 1, 1), (FLAT_BLOCK, 1, 1), 0, &mut args)
}

/// Launch the strided copy kernel: contiguous `dst[dims]` from a strided view.
pub fn launch_strided_copy(
    src_ptr: u64,
    dst_ptr: u64,
    dims: &[usize],
    src_strides: &[usize],
) -> CudaResult<()> {
    let n: usize = dims.iter().product::<usize>().max(1);
    let (d, s, ndim) = pad_dims_strides(dims, src_strides)?;

    let f = get_kernel(STRIDED_COPY_KERNEL)?;
    let block = 256u32;
    let grid = ((n as u32) + block - 1) / block;

    let mut src = src_ptr as *mut c_void;
    let mut dst = dst_ptr as *mut c_void;
    let mut count = n as u32;
    let mut nd = ndim;
    let mut dv = d;
    let mut sv = s;

    let mut args: Vec<*mut c_void> = vec![
        &mut src as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut count as *mut _ as *mut c_void,
        &mut nd as *mut _ as *mut c_void,
    ];
    for i in 0..6 {
        args.push(&mut dv[i] as *mut _ as *mut c_void);
    }
    for i in 0..6 {
        args.push(&mut sv[i] as *mut _ as *mut c_void);
    }

    let desc = || {
        let (ss, fs, ns) = view_desc(dims, src_strides);
        LaunchDesc { sig: format!("out{} src{ss}", dims_str(dims)), flags: format!("src={fs}"), bytes: 4 * (ns + n as u64) }
    };
    cuda_launch_kernel_desc("copy_strided", desc, f, (grid, 1, 1), (block, 1, 1), 0, &mut args)
}

/// Launch the axis reduction kernel over a contiguous `[pre, axis, post]` input.
pub fn launch_reduce_dim(
    in_ptr: u64,
    out_ptr: u64,
    pre: u32,
    axis: u32,
    post: u32,
) -> CudaResult<()> {
    let f = get_kernel(REDUCE_DIM_KERNEL)?;
    let total = pre * post;
    let block = 256u32;
    let grid = (total + block - 1) / block;

    let mut inp = in_ptr as *mut c_void;
    let mut out = out_ptr as *mut c_void;
    let mut p = pre;
    let mut a = axis;
    let mut q = post;

    let mut args: [*mut c_void; 5] = [
        &mut inp as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut p as *mut _ as *mut c_void,
        &mut a as *mut _ as *mut c_void,
        &mut q as *mut _ as *mut c_void,
    ];

    let desc = || LaunchDesc {
        sig: format!("[{pre},{axis},{post}] sum axis 1 -> [{pre},{post}]"),
        flags: "contig".into(),
        bytes: 4 * (pre as u64 * axis as u64 * post as u64 + pre as u64 * post as u64),
    };
    cuda_launch_kernel_desc("sum_dim", desc, f, (grid, 1, 1), (block, 1, 1), 0, &mut args)
}

/// Grid of 256-thread blocks covering `n` threads (at least one block).
fn grid_for(n: u32) -> u32 {
    n.div_ceil(256).max(1)
}

/// `usize` to the `u32` the kernels index with, or an error.
fn to_u32(v: usize, what: &str) -> CudaResult<u32> {
    u32::try_from(v).map_err(|_| CudaError::InvalidArgument {
        message: format!("{what} = {v} does not fit the kernels' 32-bit indexing"),
    })
}

/// Pointers to each argument, in order, for `cuLaunchKernel`.
macro_rules! kernel_args {
    ($($a:ident),* $(,)?) => {
        [$(&mut $a as *mut _ as *mut c_void),*]
    };
}

/// Longest row handled one warp per row; longer rows get a block each.
pub const SOFTMAX_WARP_MAX_LEN: usize = 1024;
/// Longest RMSNorm row handled one warp per row; longer rows get a block.
/// Same value as `ferrum_core::gpu::RMS_NORM_WARP_MAX_LEN`.
const RMS_NORM_WARP_MAX_LEN: usize = ferrum_core::gpu::RMS_NORM_WARP_MAX_LEN;
/// Threads per block of the row-parallel softmax kernels.
const SOFTMAX_ROWS_BLOCK: u32 = 256;

/// Softmax (`log_out` false) or log-softmax along the middle axis of a
/// contiguous `[outer, dim, inner]` tensor. When `inner` is 1 (the last axis)
/// this runs the row-parallel kernels; otherwise `softmax_kernel`, one
/// thread per (outer, inner) pair.
pub fn launch_softmax(in_ptr: u64, out_ptr: u64, outer: usize, dim: usize, inner: usize, log_out: bool) -> CudaResult<()> {
    let rows = to_u32(outer * inner, "softmax rows")?;
    to_u32(outer * dim * inner, "softmax elements")?;
    if rows == 0 || dim == 0 {
        return Ok(());
    }
    let op = if log_out { "log_softmax" } else { "softmax" };
    if inner == 1 {
        let (f, grid) = softmax_rows_config(SOFTMAX_ROWS_WARP_KERNEL, SOFTMAX_ROWS_BLOCK_KERNEL, rows, dim)?;
        let (mut i, mut o) = (in_ptr as *mut c_void, out_ptr as *mut c_void);
        let (mut r, mut l, mut lg) = (rows, dim as u32, log_out as u32);
        let mut args = kernel_args!(i, o, r, l, lg);
        let desc = || LaunchDesc {
            sig: format!("[{rows},{dim}] last axis"),
            flags: "contig".into(),
            bytes: 8 * rows as u64 * dim as u64,
        };
        return cuda_launch_kernel_desc(op, desc, f, (grid, 1, 1), (SOFTMAX_ROWS_BLOCK, 1, 1), 0, &mut args);
    }
    let f = get_kernel(SOFTMAX_KERNEL)?;
    let (mut i, mut o) = (in_ptr as *mut c_void, out_ptr as *mut c_void);
    let (mut a, mut d, mut b, mut l) = (outer as u32, dim as u32, inner as u32, log_out as u32);
    let mut args = kernel_args!(i, o, a, d, b, l);
    let desc = || LaunchDesc {
        sig: format!("[{outer},{dim},{inner}] axis 1"),
        flags: "contig".into(),
        bytes: 8 * (outer * dim * inner) as u64,
    };
    cuda_launch_kernel_desc(op, desc, f, (grid_for(rows), 1, 1), (256, 1, 1), 0, &mut args)
}

/// Kernel and grid for `rows` rows of `len` elements: the warp kernel (8
/// rows per block) up to `SOFTMAX_WARP_MAX_LEN`, else the block kernel.
fn softmax_rows_config(warp: &'static str, block: &'static str, rows: u32, len: usize) -> CudaResult<(*mut c_void, u32)> {
    to_u32(len, "softmax row length")?;
    if len <= SOFTMAX_WARP_MAX_LEN {
        Ok((get_kernel(warp)?, rows.div_ceil(SOFTMAX_ROWS_BLOCK / 32)))
    } else {
        Ok((get_kernel(block)?, rows))
    }
}

/// Fused softmax backward over the last axis of contiguous `[rows, len]`
/// tensors: `dx = y * (g - sum(g * y))` per row, from the softmax output
/// `y` and the output gradient `g`. One launch.
pub fn launch_softmax_backward(y_ptr: u64, g_ptr: u64, dx_ptr: u64, rows: usize, len: usize) -> CudaResult<()> {
    let rows = to_u32(rows, "softmax rows")?;
    to_u32(rows as usize * len, "softmax elements")?;
    if rows == 0 || len == 0 {
        return Ok(());
    }
    let (f, grid) =
        softmax_rows_config(SOFTMAX_BACKWARD_ROWS_WARP_KERNEL, SOFTMAX_BACKWARD_ROWS_BLOCK_KERNEL, rows, len)?;
    let (mut y, mut g, mut d) = (y_ptr as *mut c_void, g_ptr as *mut c_void, dx_ptr as *mut c_void);
    let (mut r, mut l) = (rows, len as u32);
    let mut args = kernel_args!(y, g, d, r, l);
    let desc = || LaunchDesc { sig: format!("y,g,dx[{rows},{len}]"), flags: "contig".into(), bytes: 12 * rows as u64 * len as u64 };
    cuda_launch_kernel_desc("softmax_backward", desc, f, (grid, 1, 1), (SOFTMAX_ROWS_BLOCK, 1, 1), 0, &mut args)
}

/// Fused attention softmax over the last axis of a contiguous `[rows,
/// len]` input: `y = softmax(x * scale + mask)` per row (see
/// `attn_softmax_warp_kernel`). `mask_ptr` 0 means no mask; otherwise it is
/// a contiguous `[mask_rows, len]` table and row `r` uses mask row `r %
/// mask_rows`. Same kernel choice and grid as [`launch_softmax`] on the last
/// axis. One launch.
#[allow(clippy::too_many_arguments)]
pub fn launch_attn_softmax(x_ptr: u64, mask_ptr: u64, y_ptr: u64, rows: usize, len: usize, mask_rows: usize, scale: f32) -> CudaResult<()> {
    let rows = to_u32(rows, "attn_softmax rows")?;
    to_u32(rows as usize * len, "attn_softmax elements")?;
    if rows == 0 || len == 0 {
        return Ok(());
    }
    let mrows = if mask_ptr == 0 { 1 } else { to_u32(mask_rows, "attn_softmax mask rows")? };
    if mrows == 0 {
        return Err(CudaError::InvalidArgument { message: "attn_softmax: a mask with no rows".into() });
    }
    let (f, grid) = softmax_rows_config(ATTN_SOFTMAX_WARP_KERNEL, ATTN_SOFTMAX_BLOCK_KERNEL, rows, len)?;
    let (mut x, mut m, mut y) = (x_ptr as *mut c_void, mask_ptr as *mut c_void, y_ptr as *mut c_void);
    let (mut r, mut l, mut mr, mut sc) = (rows, len as u32, mrows, scale);
    let mut args = kernel_args!(x, m, y, r, l, mr, sc);
    let desc = || LaunchDesc {
        sig: if mask_ptr == 0 {
            format!("[{rows},{len}] last axis, no mask")
        } else {
            format!("[{rows},{len}] last axis, mask[{mrows},{len}]")
        },
        flags: "contig".into(),
        // read x, write y (and the mask once, when there is one)
        bytes: 8 * rows as u64 * len as u64 + if mask_ptr == 0 { 0 } else { 4 * mrows as u64 * len as u64 },
    };
    cuda_launch_kernel_desc("attn_softmax", desc, f, (grid, 1, 1), (SOFTMAX_ROWS_BLOCK, 1, 1), 0, &mut args)
}

/// Backward of [`launch_attn_softmax`] over contiguous `[rows, len]`
/// tensors: `dx = ((g - sum(g * y)) * y) * scale` per row, from the forward
/// output `y` and the output gradient `g`. One launch.
pub fn launch_attn_softmax_backward(y_ptr: u64, g_ptr: u64, dx_ptr: u64, rows: usize, len: usize, scale: f32) -> CudaResult<()> {
    let rows = to_u32(rows, "attn_softmax rows")?;
    to_u32(rows as usize * len, "attn_softmax elements")?;
    if rows == 0 || len == 0 {
        return Ok(());
    }
    let (f, grid) =
        softmax_rows_config(ATTN_SOFTMAX_BACKWARD_WARP_KERNEL, ATTN_SOFTMAX_BACKWARD_BLOCK_KERNEL, rows, len)?;
    let (mut y, mut g, mut d) = (y_ptr as *mut c_void, g_ptr as *mut c_void, dx_ptr as *mut c_void);
    let (mut r, mut l, mut sc) = (rows, len as u32, scale);
    let mut args = kernel_args!(y, g, d, r, l, sc);
    let desc = || LaunchDesc { sig: format!("y,g,dx[{rows},{len}]"), flags: "contig".into(), bytes: 12 * rows as u64 * len as u64 };
    cuda_launch_kernel_desc("attn_softmax_backward", desc, f, (grid, 1, 1), (SOFTMAX_ROWS_BLOCK, 1, 1), 0, &mut args)
}

/// Threads per block of the RMSNorm kernels (8 warps).
const RMS_NORM_BLOCK: u32 = 256;

/// `1/len` rounded to f32, the factor the composed RMSNorm multiplies by.
fn rms_inv_len(len: usize) -> f32 {
    (1.0f64 / len as f64) as f32
}

/// Fused RMSNorm forward over the last axis of contiguous `[rows, len]`
/// `x` with a `[len]` weight `w`: `y = (x * r) * w`,
/// `r = 1 / sqrt(sum(x^2) / len + eps)`, and `rstd[row] = r`. One launch:
/// one warp per row up to `RMS_NORM_WARP_MAX_LEN`, else one block per row;
/// float4 loads and stores when `len % 4 == 0` and x, w, y are 16-byte
/// aligned.
pub fn launch_rms_norm(x_ptr: u64, w_ptr: u64, y_ptr: u64, rstd_ptr: u64, rows: usize, len: usize, eps: f32) -> CudaResult<()> {
    let rows = to_u32(rows, "rms_norm rows")?;
    to_u32(rows as usize * len, "rms_norm elements")?;
    if rows == 0 || len == 0 {
        return Ok(());
    }
    let vec4 = len % 4 == 0 && (x_ptr | w_ptr | y_ptr) % 16 == 0;
    let warp = len <= RMS_NORM_WARP_MAX_LEN;
    let (f, grid) = if warp {
        (get_kernel(RMS_NORM_WARP_KERNEL)?, rows.div_ceil(RMS_NORM_BLOCK / 32))
    } else {
        (get_kernel(RMS_NORM_BLOCK_KERNEL)?, rows)
    };
    let (mut x, mut w, mut y, mut rs) = (x_ptr as *mut c_void, w_ptr as *mut c_void, y_ptr as *mut c_void, rstd_ptr as *mut c_void);
    let (mut r, mut l, mut il, mut e, mut v4) = (rows, len as u32, rms_inv_len(len), eps, vec4 as u32);
    let mut args = kernel_args!(x, w, y, rs, r, l, il, e, v4);
    let desc = || LaunchDesc {
        sig: format!("x[{rows},{len}] w[{len}] {}", if warp { "warp/row" } else { "block/row" }),
        flags: if vec4 { "contig,vec4".into() } else { "contig".into() },
        bytes: 8 * rows as u64 * len as u64 + 4 * len as u64 + 4 * rows as u64,
    };
    cuda_launch_kernel_desc("rms_norm", desc, f, (grid, 1, 1), (RMS_NORM_BLOCK, 1, 1), 0, &mut args)
}

/// Fused RMSNorm backward over contiguous `[rows, len]` `x` and upstream
/// gradient `g`, with the `[len]` weight `w` and the forward's `rstd`.
/// `dx_ptr` 0 skips dx; `dw_ptr` 0 skips dw. When dw is wanted, `part_ptr`
/// must hold `rms_norm_dw_parts(rows, len).0 * len` floats of scratch.
///
/// Launches: `rms_norm_backward` (dx, and the dw partial rows), then
/// `rms_norm_dw` (sums the partial rows in a fixed order) when dw is
/// wanted. No atomics: the same inputs give the same bits.
#[allow(clippy::too_many_arguments)]
pub fn launch_rms_norm_backward(
    x_ptr: u64,
    w_ptr: u64,
    g_ptr: u64,
    rstd_ptr: u64,
    dx_ptr: u64,
    part_ptr: u64,
    dw_ptr: u64,
    rows: usize,
    len: usize,
) -> CudaResult<()> {
    let rows_u = to_u32(rows, "rms_norm rows")?;
    to_u32(rows * len, "rms_norm elements")?;
    let len_u = to_u32(len, "rms_norm row length")?;
    if rows == 0 || len == 0 || (dx_ptr == 0 && dw_ptr == 0) {
        return Ok(());
    }
    if dw_ptr != 0 && part_ptr == 0 {
        return Err(CudaError::DriverError { message: "rms_norm backward: dw wanted without scratch".into() });
    }
    let (nparts, per_part) = ferrum_core::gpu::rms_norm_dw_parts(rows, len);
    let part_ptr = if dw_ptr != 0 { part_ptr } else { 0 };
    let warp = len <= RMS_NORM_WARP_MAX_LEN;
    let (f, shared) = if warp {
        let shared = if part_ptr != 0 { (RMS_NORM_BLOCK / 32) * len_u * 4 } else { 0 };
        (get_kernel(RMS_NORM_BACKWARD_WARP_KERNEL)?, shared)
    } else {
        (get_kernel(RMS_NORM_BACKWARD_BLOCK_KERNEL)?, 0)
    };
    let (mut x, mut w, mut g, mut rs, mut dx, mut pt) = (
        x_ptr as *mut c_void,
        w_ptr as *mut c_void,
        g_ptr as *mut c_void,
        rstd_ptr as *mut c_void,
        dx_ptr as *mut c_void,
        part_ptr as *mut c_void,
    );
    let (mut r, mut l, mut il, mut pp) = (rows_u, len_u, rms_inv_len(len), per_part as u32);
    let mut args = kernel_args!(x, w, g, rs, dx, pt, r, l, il, pp);
    let desc = || LaunchDesc {
        sig: format!(
            "x,g[{rows},{len}] {} {nparts} parts of {per_part} rows",
            if warp { "warp/row" } else { "block/rows" }
        ),
        flags: format!("contig{}{}", if dx_ptr != 0 { ",dx" } else { "" }, if part_ptr != 0 { ",dw" } else { "" }),
        bytes: 4 * rows as u64 * len as u64 * (2 + (dx_ptr != 0) as u64) + 4 * (nparts * len) as u64 * (part_ptr != 0) as u64,
    };
    cuda_launch_kernel_desc("rms_norm_backward", desc, f, (nparts as u32, 1, 1), (RMS_NORM_BLOCK, 1, 1), shared, &mut args)?;
    if dw_ptr == 0 {
        return Ok(());
    }
    let f = get_kernel(RMS_NORM_DW_KERNEL)?;
    let (mut pt, mut dw, mut np, mut l) = (part_ptr as *mut c_void, dw_ptr as *mut c_void, nparts as u32, len_u);
    let mut args = kernel_args!(pt, dw, np, l);
    let desc = || LaunchDesc {
        sig: format!("part[{nparts},{len}] -> dw[{len}]"),
        flags: "contig".into(),
        bytes: 4 * (nparts * len + len) as u64,
    };
    cuda_launch_kernel_desc("rms_norm_dw", desc, f, (len_u.div_ceil(RMS_NORM_BLOCK), 1, 1), (RMS_NORM_BLOCK, 1, 1), 0, &mut args)
}

/// GELU (`op` 0) or SiLU (`op` 1); `deriv_ptr` 0 skips the derivative.
pub fn launch_activation(in_ptr: u64, out_ptr: u64, deriv_ptr: u64, op: u32, n: usize) -> CudaResult<()> {
    let n = to_u32(n, "activation elements")?;
    if n == 0 {
        return Ok(());
    }
    let f = get_kernel(ACTIVATION_KERNEL)?;
    let (mut i, mut o, mut dv) = (in_ptr as *mut c_void, out_ptr as *mut c_void, deriv_ptr as *mut c_void);
    let (mut op, mut count) = (op, n);
    let mut args = kernel_args!(i, o, dv, op, count);
    let desc = || flat_desc(n as usize, 1, if deriv_ptr != 0 { 2 } else { 1 });
    cuda_launch_kernel_desc(activation_op_name(op, deriv_ptr != 0), desc, f, (grid_for(n), 1, 1), (256, 1, 1), 0, &mut args)
}

/// `out = g * op'(x)` over `n` elements, `op` as in [`launch_activation`].
pub fn launch_activation_backward(x_ptr: u64, g_ptr: u64, out_ptr: u64, op: u32, n: usize) -> CudaResult<()> {
    let n = to_u32(n, "activation_backward elements")?;
    if n == 0 {
        return Ok(());
    }
    let f = get_kernel(ACTIVATION_BACKWARD_KERNEL)?;
    let (mut x, mut g, mut o) = (x_ptr as *mut c_void, g_ptr as *mut c_void, out_ptr as *mut c_void);
    let (mut op, mut count) = (op, n);
    let mut args = kernel_args!(x, g, o, op, count);
    let name = if op == 0 { "gelu_backward" } else { "silu_backward" };
    cuda_launch_kernel_desc(name, || flat_desc(n as usize, 2, 1), f, (grid_for(n), 1, 1), (256, 1, 1), 0, &mut args)
}

/// `out = x > 0 ? g : 0` over `n` elements.
pub fn launch_relu_backward(x_ptr: u64, g_ptr: u64, out_ptr: u64, n: usize) -> CudaResult<()> {
    let n = to_u32(n, "relu_backward elements")?;
    if n == 0 {
        return Ok(());
    }
    let f = get_kernel(RELU_BACKWARD_KERNEL)?;
    let (mut x, mut g, mut o) = (x_ptr as *mut c_void, g_ptr as *mut c_void, out_ptr as *mut c_void);
    let mut count = n;
    let mut args = kernel_args!(x, g, o, count);
    cuda_launch_kernel_desc("relu_backward", || flat_desc(n as usize, 2, 1), f, (grid_for(n), 1, 1), (256, 1, 1), 0, &mut args)
}

/// Gather `rows` rows of `dim` floats by I64 index; `status_ptr` 0 skips
/// the out-of-range flag.
pub fn launch_embedding(
    w_ptr: u64,
    idx_ptr: u64,
    out_ptr: u64,
    rows: usize,
    num: usize,
    dim: usize,
    status_ptr: u64,
) -> CudaResult<()> {
    let total = to_u32(rows * dim, "embedding output elements")?;
    if total == 0 {
        return Ok(());
    }
    let f = get_kernel(EMBEDDING_KERNEL)?;
    let (mut w, mut ix, mut o, mut st) =
        (w_ptr as *mut c_void, idx_ptr as *mut c_void, out_ptr as *mut c_void, status_ptr as *mut c_void);
    let (mut r, mut nm, mut d) = (rows as u32, to_u32(num, "num_embeddings")?, dim as u32);
    let mut args = kernel_args!(w, ix, o, r, nm, d, st);
    let desc = || LaunchDesc {
        sig: format!("weight[{num},{dim}] idx[{rows}] -> [{rows},{dim}]"),
        flags: "contig".into(),
        bytes: 8 * rows as u64 * dim as u64 + 8 * rows as u64,
    };
    cuda_launch_kernel_desc("embedding", desc, f, (grid_for(total), 1, 1), (256, 1, 1), 0, &mut args)
}

/// Zero `[num, dim]` at `gw_ptr`, then scatter-add the `[rows, dim]`
/// gradient into it by index, skipping `padding` (negative: none).
pub fn launch_embedding_backward(
    g_ptr: u64,
    idx_ptr: u64,
    gw_ptr: u64,
    rows: usize,
    num: usize,
    dim: usize,
    padding: i64,
) -> CudaResult<()> {
    if embedding_backward_ordered() {
        return launch_embedding_backward_ordered(g_ptr, idx_ptr, gw_ptr, rows, num, dim, padding);
    }
    launch_fill(gw_ptr, 0.0, num * dim)?;
    let total = to_u32(rows * dim, "embedding gradient elements")?;
    if total == 0 {
        return Ok(());
    }
    let f = get_kernel(EMBEDDING_BACKWARD_KERNEL)?;
    let (mut g, mut ix, mut gw) = (g_ptr as *mut c_void, idx_ptr as *mut c_void, gw_ptr as *mut c_void);
    let (mut r, mut nm, mut d, mut pad) = (rows as u32, to_u32(num, "num_embeddings")?, dim as u32, padding);
    let mut args = kernel_args!(g, ix, gw, r, nm, d, pad);
    // Read the gradient and indices; read-modify-write a row per index.
    let desc = || LaunchDesc {
        sig: format!("grad[{rows},{dim}] idx[{rows}] -> [{num},{dim}]"),
        flags: "contig".into(),
        bytes: 12 * rows as u64 * dim as u64 + 8 * rows as u64,
    };
    cuda_launch_kernel_desc("embedding_backward", desc, f, (grid_for(total), 1, 1), (256, 1, 1), 0, &mut args)
}

/// Whether `FERRUM_DETERMINISTIC_EMBEDDING=1` asks for the fixed-order
/// embedding backward (read once per process). Diagnostic, off by default.
pub fn embedding_backward_ordered() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRUM_DETERMINISTIC_EMBEDDING").as_deref() == Ok("1"))
}

/// [`launch_embedding_backward`] in a fixed summation order
/// (`embedding_backward_ordered_kernel`); writes every element of `gw`.
fn launch_embedding_backward_ordered(
    g_ptr: u64,
    idx_ptr: u64,
    gw_ptr: u64,
    rows: usize,
    num: usize,
    dim: usize,
    padding: i64,
) -> CudaResult<()> {
    let total = to_u32(num * dim, "embedding weight elements")?;
    if total == 0 {
        return Ok(());
    }
    let f = get_kernel(EMBEDDING_BACKWARD_ORDERED_KERNEL)?;
    let (mut g, mut ix, mut gw) = (g_ptr as *mut c_void, idx_ptr as *mut c_void, gw_ptr as *mut c_void);
    let (mut r, mut nm, mut d, mut pad) = (to_u32(rows, "embedding rows")?, num as u32, dim as u32, padding);
    let mut args = kernel_args!(g, ix, gw, r, nm, d, pad);
    let desc = || LaunchDesc {
        sig: format!("grad[{rows},{dim}] idx[{rows}] -> [{num},{dim}]"),
        flags: "ordered".into(),
        bytes: 4 * (rows * dim + num * dim) as u64 + 8 * (rows * num) as u64,
    };
    cuda_launch_kernel_desc("embedding_backward_ordered", desc, f, (grid_for(total), 1, 1), (256, 1, 1), 0, &mut args)
}

/// `out[i] = value` over `n` floats.
pub fn launch_fill(out_ptr: u64, value: f32, n: usize) -> CudaResult<()> {
    let n = to_u32(n, "fill elements")?;
    if n == 0 {
        return Ok(());
    }
    let f = get_kernel(FILL_KERNEL)?;
    let mut o = out_ptr as *mut c_void;
    let (mut v, mut count) = (value, n);
    let mut args = kernel_args!(o, v, count);
    cuda_launch_kernel_desc("fill", || flat_desc(n as usize, 0, 1), f, (grid_for(n), 1, 1), (256, 1, 1), 0, &mut args)
}

/// Fused rotary embedding (see `SRC_ROPE`): `x` of shape `dims` = `[n0, n1,
/// T, D]` read through `strides` (elements), `cos`, `sin` contiguous `[T,
/// D]`, `y` contiguous. `backward` computes dx from dy (in `x`). One launch.
pub fn launch_rope(x: u64, cos: u64, sin: u64, y: u64, dims: [usize; 4], strides: [i64; 4], backward: bool) -> CudaResult<()> {
    let total = dims.iter().product::<usize>();
    let n = to_u32(total, "rope elements")?;
    if n == 0 {
        return Ok(());
    }
    let (mut n1, mut t, mut d) = (to_u32(dims[1], "rope dim 1")?, to_u32(dims[2], "rope seq")?, to_u32(dims[3], "rope dim")?);
    let f = get_kernel(ROPE_KERNEL)?;
    let (mut xp, mut cp, mut sp, mut yp) = (x as *mut c_void, cos as *mut c_void, sin as *mut c_void, y as *mut c_void);
    let (mut s0, mut s1, mut st, mut sd) = (strides[0], strides[1], strides[2], strides[3]);
    let (mut count, mut bw) = (n, backward as u32);
    let mut args = kernel_args!(xp, cp, sp, yp, n1, t, d, s0, s1, st, sd, count, bw);
    let desc = || LaunchDesc {
        sig: format!("out{dims:?} x{dims:?}{{{},{},{},{}}} tables[{},{}]", strides[0], strides[1], strides[2], strides[3], dims[2], dims[3]),
        flags: if strides == [dims[1] as i64 * dims[2] as i64 * dims[3] as i64, dims[2] as i64 * dims[3] as i64, dims[3] as i64, 1] {
            "contig".into()
        } else {
            "strided".into()
        },
        // read x (each element once; the partner read hits the same rows),
        // cos and sin; write y
        bytes: 8 * total as u64 + 8 * (dims[2] * dims[3]) as u64,
    };
    let name = if backward { "rope_backward" } else { "rope" };
    cuda_launch_kernel_desc(name, desc, f, (grid_for(n), 1, 1), (256, 1, 1), 0, &mut args)
}

/// Check whether GPU kernel launch is available.
pub fn kernel_launch_available() -> bool {
    get_kernel(BINARY_KERNEL).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use crate::cuda_memory::CudaBuffer;

    #[test]
    fn flat_binary_applies_only_to_contiguous_same_shape_add_sub_mul_div() {
        let d = [2usize, 3, 4];
        let c = [12usize, 4, 1];
        for op in 0..4 {
            assert!(flat_binary_applies(op, &d, &c, &c));
        }
        assert!(!flat_binary_applies(4, &d, &c, &c), "pow stays strided");
        assert!(!flat_binary_applies(0, &d, &c, &[0, 4, 1]), "broadcast b");
        assert!(!flat_binary_applies(0, &d, &[0, 0, 1], &c), "broadcast a");
        assert!(!flat_binary_applies(0, &[3, 4], &[1, 3], &[4, 1]), "transposed a");
        assert!(!flat_binary_applies(0, &[3, 4], &[4, 1], &[8, 2]), "step-2 view b");
        assert!(!flat_binary_applies(0, &[0, 4], &[4, 1], &[4, 1]), "no elements");
        assert!(!flat_binary_applies(0, &[1; 7], &[1; 7], &[1; 7]), "rank above MAX_STRIDED_DIMS");
        assert!(!flat_binary_applies(0, &d, &c[..2], &c), "stride count mismatch");
        // Size-1 dimensions do not move through memory: any stride is fine.
        assert!(flat_binary_applies(2, &[1, 128], &[0, 1], &[128, 1]));
        assert!(flat_binary_applies(2, &[4, 1, 3], &[3, 7, 1], &[3, 1, 1]));
        // Rank 0 (one element).
        assert!(flat_binary_applies(3, &[], &[], &[]));
    }

    fn co(dims: &[usize], a: &[usize], b: &[usize]) -> CoalescedBinary {
        coalesce_binary(dims, a, b)
    }
    fn cb(dims: &[usize], a: &[usize], b: &[usize]) -> CoalescedBinary {
        CoalescedBinary { dims: dims.to_vec(), a: a.to_vec(), b: b.to_vec() }
    }

    #[test]
    fn coalesce_reduces_the_t4_broadcast_groups() {
        // Attention mask: [256,4,128,128] + [1,1,128,128] -> row broadcast.
        let c = co(&[256, 4, 128, 128], &[65536, 16384, 128, 1], &[0, 0, 128, 1]);
        assert_eq!(c, cb(&[1024, 16384], &[16384, 1], &[0, 1]));
        assert_eq!(classify_binary(&c), BcastKind::Row { vec_first: false });
        // RoPE-style mul, contiguous a: [256,4,128,32] * [1,1,128,32].
        let c = co(&[256, 4, 128, 32], &[16384, 4096, 32, 1], &[0, 0, 32, 1]);
        assert_eq!(c, cb(&[1024, 4096], &[4096, 1], &[0, 1]));
        assert_eq!(classify_binary(&c), BcastKind::Row { vec_first: false });
        // Same mul with a transposed in its last two dims: rank 3, general.
        let c = co(&[256, 4, 128, 32], &[16384, 4096, 1, 128], &[0, 0, 32, 1]);
        assert_eq!(c, cb(&[1024, 128, 32], &[4096, 1, 128], &[0, 32, 1]));
        assert_eq!(classify_binary(&c), BcastKind::Nd);
        // a with heads and time swapped ({16384,32,128,1}): nothing merges.
        let c = co(&[256, 4, 128, 32], &[16384, 32, 128, 1], &[0, 0, 32, 1]);
        assert_eq!(c.dims.len(), 4);
        // RMSNorm: [256,128,128] * [256,128,1] -> column broadcast.
        let c = co(&[256, 128, 128], &[16384, 128, 1], &[128, 1, 0]);
        assert_eq!(c, cb(&[32768, 128], &[128, 1], &[1, 0]));
        assert_eq!(classify_binary(&c), BcastKind::Col { vec_first: false });
        // RMSNorm weight: [256,128,128] * [1,1,128] -> row broadcast.
        let c = co(&[256, 128, 128], &[16384, 128, 1], &[0, 0, 1]);
        assert_eq!(c, cb(&[32768, 128], &[128, 1], &[0, 1]));
        // Strided x strided: [256,4,128,32], a {..,4096,1,128}, b {..,32,128,1}.
        let c = co(&[256, 4, 128, 32], &[16384, 4096, 1, 128], &[16384, 32, 128, 1]);
        assert_eq!(c.dims.len(), 4);
        assert_eq!(classify_binary(&c), BcastKind::Nd);
    }

    #[test]
    fn coalesce_drops_size_one_dims_and_keeps_order() {
        // [6,1,7] op [6,1,1]: column broadcast either way round.
        let c = co(&[6, 1, 7], &[7, 7, 1], &[1, 1, 0]);
        assert_eq!(c, cb(&[6, 7], &[7, 1], &[1, 0]));
        assert_eq!(classify_binary(&c), BcastKind::Col { vec_first: false });
        let c = co(&[6, 1, 7], &[1, 1, 0], &[7, 7, 1]);
        assert_eq!(classify_binary(&c), BcastKind::Col { vec_first: true });
        // [N,1] op [1,D]: both broadcast, general rank 2.
        let c = co(&[5, 9], &[1, 0], &[0, 1]);
        assert_eq!(c, cb(&[5, 9], &[1, 0], &[0, 1]));
        assert_eq!(classify_binary(&c), BcastKind::Nd);
        // Row vector first.
        let c = co(&[5, 9], &[0, 1], &[9, 1]);
        assert_eq!(classify_binary(&c), BcastKind::Row { vec_first: true });
        // All size 1 (rank 0 or [1,1]): one element.
        assert_eq!(co(&[], &[], &[]), cb(&[1], &[0], &[0]));
        assert_eq!(co(&[1, 1], &[1, 1], &[0, 0]), cb(&[1], &[0], &[0]));
        // D = 1 row broadcast collapses to a column of the [N] operand.
        let c = co(&[7, 1], &[1, 1], &[0, 1]);
        assert_eq!(c, cb(&[7], &[1], &[0]));
    }

    #[test]
    fn gpu_smoke_coverage_shapes_reach_ranks_1_5_6() {
        // [1000] - [1]: rank 1, general kernel.
        let c = co(&[1000], &[1], &[0]);
        assert_eq!((c.dims.len(), classify_binary(&c)), (1, BcastKind::Nd));
        // Stored [2,3,4,5,6] with every axis reversed vs contiguous [6,5,4,3,2].
        let c = co(&[6, 5, 4, 3, 2], &[1, 6, 30, 120, 360], &[120, 24, 6, 2, 1]);
        assert_eq!(c.dims, vec![6, 5, 4, 3, 2]);
        // Stored [2,3,2,3,2,3] reversed vs contiguous [3,2,3,2,3,2].
        let c = co(&[3, 2, 3, 2, 3, 2], &[1, 3, 6, 18, 36, 108], &[72, 36, 12, 6, 2, 1]);
        assert_eq!(c.dims.len(), 6);
    }

    #[test]
    fn u64_guard_switches_at_2_pow_31_without_allocating() {
        // Just below: 46,340^2 = 2,147,395,600 elements.
        assert!(!bcast_needs_u64(&cb(&[46340, 46340], &[46340, 1], &[0, 1])));
        // 2^31 elements exactly.
        assert!(bcast_needs_u64(&cb(&[32768, 65536], &[65536, 1], &[0, 1])));
        // Few elements, but an operand offset reaches past 2^31.
        assert!(bcast_needs_u64(&cb(&[2, 4], &[1usize << 31, 1], &[0, 1])));
        assert!(!bcast_needs_u64(&cb(&[2, 4], &[(1usize << 30) - 1, 1], &[0, 1])));
        assert!(bcast_needs_u64(&cb(&[3], &[0], &[1usize << 30])));
        // The T4 shapes stay on 32-bit kernels.
        assert!(!bcast_needs_u64(&co(&[256, 4, 128, 128], &[65536, 16384, 128, 1], &[0, 0, 128, 1])));
    }

    #[test]
    fn bcast_names_and_kernel_sources() {
        assert_eq!(bcast_op_name(0, BcastKind::Row { vec_first: true }), "add_row");
        assert_eq!(bcast_op_name(3, BcastKind::Col { vec_first: false }), "div_col");
        assert_eq!(bcast_op_name(2, BcastKind::Nd), "mul_nd");
        for name in BCAST_ROW_KERNELS.iter().chain(&BCAST_COL_KERNELS).chain(ND_BINARY_KERNELS.iter().flatten()) {
            let src = kernel_source(name);
            assert!(src.contains(&format!(" {name}(")) || src.contains(&format!(", {name}, ")), "{name} not in its source");
        }
        assert_eq!(std::mem::size_of::<NdArgs32>(), 72);
        assert_eq!(std::mem::size_of::<NdArgs64>(), 144);
    }

    #[test]
    fn flat_binary_grid_counts_float4s_when_aligned() {
        assert_eq!(flat_binary_grid(1, true), 1);
        assert_eq!(flat_binary_grid(3, true), 1);
        assert_eq!(flat_binary_grid(1024, true), 1);
        assert_eq!(flat_binary_grid(1025, true), 1, "256 float4s; thread 0 takes the 1-element tail");
        assert_eq!(flat_binary_grid(1028, true), 2);
        assert_eq!(flat_binary_grid(1024, false), 4);
        assert_eq!(flat_binary_grid(1025, false), 5);
        // [256,128,344]: 2,818,048 float4s -> 11,008 blocks, capped.
        assert_eq!(flat_binary_grid(256 * 128 * 344, true), FLAT_MAX_BLOCKS as u32);
    }

    #[test]
    fn view_desc_flags_layout_and_counts_distinct_elements() {
        // Contiguous [256,128,128].
        let (sig, f, n) = view_desc(&[256, 128, 128], &[16384, 128, 1]);
        assert_eq!((sig.as_str(), f, n), ("[256,128,128]{16384,128,1}", "contig", 4_194_304));
        // RMSNorm's per-row scale [256,128,1] broadcast over the last axis.
        let (sig, f, n) = view_desc(&[256, 128, 128], &[128, 1, 0]);
        assert_eq!((sig.as_str(), f, n), ("[256,128,1]{128,1,0}", "bcast", 32_768));
        // A transposed view [B,T,H,D] -> [B,H,T,D].
        let (_, f, n) = view_desc(&[2, 4, 8, 32], &[1024, 32, 128, 1]);
        assert_eq!((f, n), ("strided", 2048));
        // Size-1 dimensions do not make a tensor non-contiguous.
        assert_eq!(view_desc(&[1, 5, 1, 3], &[99, 3, 7, 1]).1, "contig");
    }

    #[test]
    fn test_binary_kernel_when_gpu_available() {
        let Some(device) = crate::cuda_device::test_gpu::device() else { return };
        let device = Arc::new(device);
        if crate::cuda_device::test_gpu::ok_or_skip(get_kernel(BINARY_KERNEL), "NVRTC kernel compile").is_none() {
            return;
        }
        let n = 16u32;
        let size = (n * 4) as usize;

        let mut a_buf = CudaBuffer::new(device.clone(), size).unwrap();
        let mut b_buf = CudaBuffer::new(device.clone(), size).unwrap();
        let out_buf = CudaBuffer::new(device.clone(), size).unwrap();

        let a_data: Vec<f32> = (0..n).map(|i| i as f32 * 2.0).collect();
        let b_data: Vec<f32> = (0..n).map(|i| i as f32 * 3.0).collect();
        let a_bytes = unsafe {
            std::slice::from_raw_parts(a_data.as_ptr() as *const u8, size)
        };
        let b_bytes = unsafe {
            std::slice::from_raw_parts(b_data.as_ptr() as *const u8, size)
        };
        a_buf.copy_from_host(a_bytes).unwrap();
        b_buf.copy_from_host(b_bytes).unwrap();

        launch_binary(a_buf.ptr(), b_buf.ptr(), out_buf.ptr(), 0, n).unwrap();
        device.synchronize().unwrap();

        let mut result = vec![0u8; size];
        out_buf.copy_to_host(&mut result).unwrap();
        let result_f32 = unsafe {
            std::slice::from_raw_parts(result.as_ptr() as *const f32, n as usize)
        };

        for i in 0..n as usize {
            let expected = a_data[i] + b_data[i];
            assert!((result_f32[i] - expected).abs() < 0.01,
                "Element {i}: expected {expected}, got {}", result_f32[i]);
        }
    }

    #[test]
    fn test_reduce_sum_kernel_when_gpu_available() {
        let Some(device) = crate::cuda_device::test_gpu::device() else { return };
        let device = Arc::new(device);
        if crate::cuda_device::test_gpu::ok_or_skip(get_kernel(BINARY_KERNEL), "NVRTC kernel compile").is_none() {
            return;
        }
        // Deliberately larger than one block (256) to exercise the
        // grid-stride accumulation.
        let n = 1000u32;
        let size = (n * 4) as usize;

        let mut in_buf = CudaBuffer::new(device.clone(), size).unwrap();
        let out_buf = CudaBuffer::new(device.clone(), 4).unwrap();

        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, size)
        };
        in_buf.copy_from_host(bytes).unwrap();

        launch_reduce_sum(in_buf.ptr(), out_buf.ptr(), n).unwrap();
        device.synchronize().unwrap();

        let mut result = vec![0u8; 4];
        out_buf.copy_to_host(&mut result).unwrap();
        let sum = f32::from_le_bytes([result[0], result[1], result[2], result[3]]);

        let expected: f32 = data.iter().sum();
        assert!((sum - expected).abs() / expected < 1e-4,
            "expected {expected}, got {sum}");
    }
}

// ── Multi-tensor optimizer ────────────────────────────────────────────

/// Sum of squares of every tensor's `g` in the table `tab_ptr` (chunk
/// list `chunks_ptr`, `nchunks` chunks): `multi_sumsq` writes one f64
/// partial per chunk into `partial_ptr`, then `multi_sumsq_final` adds them
/// in chunk order into `out_ptr` (f64: sum, sqrt(sum)) and, when `clip_ptr`
/// is not 0, the clip scale and flag for `max_norm` (2 f32). Two launches,
/// no atomics.
#[allow(clippy::too_many_arguments)]
pub fn launch_multi_sumsq(
    tab_ptr: u64,
    chunks_ptr: u64,
    nchunks: usize,
    partial_ptr: u64,
    out_ptr: u64,
    clip_ptr: u64,
    max_norm: f64,
    elements: u64,
) -> CudaResult<()> {
    let n = to_u32(nchunks, "multi-tensor chunks")?;
    let threads = ferrum_core::gpu::MT_THREADS as u32;
    if n > 0 {
        let f = get_kernel(MULTI_SUMSQ_KERNEL)?;
        let (mut t, mut c, mut p) = (tab_ptr as *mut c_void, chunks_ptr as *mut c_void, partial_ptr as *mut c_void);
        let mut args = kernel_args!(t, c, p);
        let desc = || LaunchDesc { sig: format!("{elements} elements in {n} chunks"), flags: "multi".into(), bytes: 4 * elements + 8 * n as u64 };
        cuda_launch_kernel_desc("multi_sumsq", desc, f, (n, 1, 1), (threads, 1, 1), 0, &mut args)?;
    }
    let f = get_kernel(MULTI_SUMSQ_FINAL_KERNEL)?;
    let (mut p, mut np, mut mx, mut o, mut cl) = (partial_ptr as *mut c_void, n, max_norm, out_ptr as *mut c_void, clip_ptr as *mut c_void);
    let mut args = kernel_args!(p, np, mx, o, cl);
    let desc = || LaunchDesc { sig: format!("{n} partials"), flags: "multi".into(), bytes: 8 * n as u64 + 24 };
    cuda_launch_kernel_desc("multi_sumsq_final", desc, f, (1, 1, 1), (threads, 1, 1), 0, &mut args)
}

/// One AdamW update of every tensor in the table (`multi_adamw`, one
/// launch). `clip_ptr` 0: no clip scale.
pub fn launch_multi_adamw(
    tab_ptr: u64,
    chunks_ptr: u64,
    nchunks: usize,
    clip_ptr: u64,
    s: ferrum_core::gpu::MtAdamwScalars,
    elements: u64,
) -> CudaResult<()> {
    let n = to_u32(nchunks, "multi-tensor chunks")?;
    if n == 0 {
        return Ok(());
    }
    let f = get_kernel(MULTI_ADAMW_KERNEL)?;
    let (mut t, mut c, mut cl) = (tab_ptr as *mut c_void, chunks_ptr as *mut c_void, clip_ptr as *mut c_void);
    let (mut decay, mut b1, mut omb1, mut b2, mut omb2) = (s.decay, s.b1, s.omb1, s.b2, s.omb2);
    let (mut ibc1, mut ibc2, mut eps, mut lr, mut wd) = (s.ibc1, s.ibc2, s.eps, s.lr, s.has_wd as u32);
    let mut args = kernel_args!(t, c, cl, decay, b1, omb1, b2, omb2, ibc1, ibc2, eps, lr, wd);
    let desc = || LaunchDesc {
        sig: format!("{elements} elements in {n} chunks"),
        flags: if clip_ptr != 0 { "multi,clip".into() } else { "multi".into() },
        // read p, g, m, v; write p, m, v
        bytes: 28 * elements,
    };
    let threads = ferrum_core::gpu::MT_THREADS as u32;
    cuda_launch_kernel_desc("multi_adamw", desc, f, (n, 1, 1), (threads, 1, 1), 0, &mut args)
}
