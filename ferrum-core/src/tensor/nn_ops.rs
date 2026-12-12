//! Device kernels for the neural-network ops whose CPU versions are host
//! loops: softmax / log-softmax, GELU, SiLU, the embedding lookup and its
//! gradient, and the ReLU backward mask.
//!
//! On a CUDA tensor each of these runs as one kernel on the device: nothing
//! is read back to the host (the one exception, an embedding lookup with
//! indices already on the GPU, reads back a 4-byte bounds flag). The
//! callers in `ferrum-nn` and `autograd_ops` pick these on `Device::Cuda`
//! and keep their host loops for the CPU. None of these record autograd;
//! the callers do.

use super::*;
use crate::gpu::GpuActivation;

impl Tensor {
    /// The registered GPU backend, after checking that `self` is an F32 CUDA
    /// tensor.
    #[cfg(feature = "cuda")]
    fn cuda_f32_backend(&self, op: &'static str) -> Result<&'static dyn crate::gpu::GpuBackend> {
        if !self.device.is_cuda() {
            return Err(FerrumError::InternalError {
                message: format!("{op}: CUDA kernel called on a {:?} tensor", self.device),
            });
        }
        self.cuda_f32_only(op)?;
        Self::gpu_backend(op)
    }

    #[cfg(not(feature = "cuda"))]
    pub(super) fn no_cuda<T>(op: &str) -> Result<T> {
        Err(FerrumError::not_implemented(format!("{op}: ferrum-core was built without the `cuda` feature")))
    }

    /// Softmax (`log` false) or log-softmax of a CUDA F32 tensor along
    /// `dim` (non-negative, `< ndim`). Returns a new contiguous tensor on
    /// the same device.
    pub fn cuda_softmax(&self, dim: usize, log: bool) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("softmax")?;
            let shape = self.shape();
            if dim >= shape.len() {
                return Err(FerrumError::InvalidAxis { axis: dim as i64, ndim: shape.len() });
            }
            let outer: usize = shape[..dim].iter().product();
            let inner: usize = shape[dim + 1..].iter().product();
            let x = self.contiguous()?;
            let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            // Profile only: what the softmax runs on, and its memory floor
            // (read x once, write y once).
            crate::gpu::note_op_shape(if log { "log_softmax" } else { "softmax" }, 2 * 4 * self.numel() as u64, || {
                format!("{:?} {:?} dim={dim} rows={} row_len={} inner={inner}", shape, self.dtype, outer * inner, shape[dim])
            });
            backend
                .softmax_f32(x.cuda_elem_ptr(), out.cuda_elem_ptr(), outer, shape[dim], inner, log)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA softmax failed: {e}") })?;
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (dim, log);
            Self::no_cuda("softmax")
        }
    }

    /// Softmax backward along the last axis of CUDA F32 tensors in one
    /// kernel: `dx = y * (g - sum(g * y, -1))`, where `self` is the softmax
    /// output `y` and `grad` the gradient of the output. `grad` is made
    /// contiguous first if it is not.
    pub fn cuda_softmax_backward_last_dim(&self, grad: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("softmax_backward")?;
            grad.cuda_f32_backend("softmax_backward")?;
            if self.shape() != grad.shape() || self.shape().is_empty() {
                return Err(FerrumError::InvalidShape {
                    message: format!("softmax_backward: y {:?} and grad {:?}", self.shape(), grad.shape()),
                });
            }
            let len = *self.shape().last().unwrap();
            let rows = if len == 0 { 0 } else { self.numel() / len };
            let y = self.contiguous()?;
            let g = grad.contiguous()?;
            let dx = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            // Profile only: read y and g, write dx.
            crate::gpu::note_op_shape("softmax_backward", 3 * 4 * self.numel() as u64, || {
                format!("{:?} {:?} dim={} rows={rows} row_len={len} inner=1", self.shape(), self.dtype, self.shape().len() - 1)
            });
            backend
                .softmax_backward_f32(y.cuda_elem_ptr(), g.cuda_elem_ptr(), dx.cuda_elem_ptr(), rows, len)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA softmax backward failed: {e}") })?;
            Ok(dx)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = grad;
            Self::no_cuda("softmax_backward")
        }
    }

    /// Whether [`Self::cuda_attn_softmax`] takes `self` (any strides; a
    /// strided input is copied to a contiguous one first) with this mask:
    /// `self` F32 on CUDA, rank >= 1, not empty; the mask, if any, F32 on
    /// the same device, contiguous, of shape `[q, len]` equal to the last
    /// two dimensions of `self` (so rank >= 2), e.g. `[t, t]` for attention
    /// scores `[b, heads, t, t]`. Otherwise callers compose the scale, the
    /// mask and the softmax from primitive ops.
    pub fn cuda_attn_softmax_supported(&self, mask: Option<&Tensor>) -> bool {
        let s = self.shape();
        let r = s.len();
        cfg!(feature = "cuda")
            && self.device.is_cuda()
            && self.dtype == DType::F32
            && r >= 1
            && self.numel() > 0
            && mask.is_none_or(|m| {
                r >= 2 && m.device == self.device && m.dtype == DType::F32 && m.is_contiguous() && m.shape() == &s[r - 2..]
            })
    }

    /// Fused `softmax(self * scale + mask)` over the last axis of a CUDA F32
    /// tensor, one launch: each element is `self * f32(scale)` rounded to
    /// f32, plus the mask element (row `i` of the `[q, len]` mask for row
    /// `i` of every `[q, len]` slice) rounded to f32, then the last-axis
    /// softmax of [`Self::cuda_softmax`] with its reductions in the same
    /// order. That is the composed `mul_scalar`, `add`, `softmax` bit for
    /// bit. `scale` is rounded to f32 as `mul_scalar` rounds it. A strided
    /// `self` is copied to a contiguous tensor first (one more launch).
    /// Returns a new contiguous tensor. Requires
    /// [`Self::cuda_attn_softmax_supported`].
    pub fn cuda_attn_softmax(&self, scale: f64, mask: Option<&Tensor>) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("attn_softmax")?;
            if !self.cuda_attn_softmax_supported(mask) {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "attn_softmax: x {:?} {:?}, mask {:?} not supported by the fused kernel",
                        self.shape(),
                        self.dtype,
                        mask.map(|m| (m.shape().to_vec(), m.dtype, m.is_contiguous()))
                    ),
                });
            }
            let shape = self.shape();
            let len = shape[shape.len() - 1];
            let rows = self.numel() / len;
            let (mask_ptr, mask_rows) = match mask {
                Some(m) => (m.cuda_elem_ptr(), m.shape()[0]),
                None => (0, 1),
            };
            let x = self.contiguous()?;
            let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            // Profile only: read x, write y (the mask is small and cached).
            crate::gpu::note_op_shape("attn_softmax", 2 * 4 * self.numel() as u64, || {
                format!("{:?} {:?} rows={rows} row_len={len} mask={:?}", shape, self.dtype, mask.map(|m| m.shape().to_vec()))
            });
            backend
                .attn_softmax_f32(x.cuda_elem_ptr(), mask_ptr, out.cuda_elem_ptr(), rows, len, mask_rows, scale as f32)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA attn_softmax failed: {e}") })?;
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (scale, mask);
            Self::no_cuda("attn_softmax")
        }
    }

    /// Backward of [`Self::cuda_attn_softmax`] in one kernel, `self` the
    /// forward output `y` and `grad` the gradient of it: `dx = ((grad -
    /// sum(grad * y)) * y) * f32(scale)` per row of the last axis, i.e.
    /// [`Self::cuda_softmax_backward_last_dim`] followed by `mul_scalar`,
    /// bit for bit. `grad` is made contiguous first if it is not.
    pub fn cuda_attn_softmax_backward(&self, grad: &Tensor, scale: f64) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("attn_softmax_backward")?;
            grad.cuda_f32_backend("attn_softmax_backward")?;
            if self.shape() != grad.shape() || self.shape().is_empty() || grad.device != self.device {
                return Err(FerrumError::InvalidShape {
                    message: format!("attn_softmax_backward: y {:?} and grad {:?}", self.shape(), grad.shape()),
                });
            }
            let len = *self.shape().last().unwrap();
            let rows = if len == 0 { 0 } else { self.numel() / len };
            let y = self.contiguous()?;
            let g = grad.contiguous()?;
            let dx = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            // Profile only: read y and g, write dx.
            crate::gpu::note_op_shape("attn_softmax_backward", 3 * 4 * self.numel() as u64, || {
                format!("{:?} {:?} rows={rows} row_len={len}", self.shape(), self.dtype)
            });
            backend
                .attn_softmax_backward_f32(y.cuda_elem_ptr(), g.cuda_elem_ptr(), dx.cuda_elem_ptr(), rows, len, scale as f32)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA attn_softmax backward failed: {e}") })?;
            Ok(dx)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (grad, scale);
            Self::no_cuda("attn_softmax_backward")
        }
    }

    /// Whether [`Self::cuda_rope`] takes `self` (any strides) with these
    /// tables: all F32 on the same CUDA device, `self` of rank 2 to 4 and
    /// shape `[..., T, D]` with D even and nonzero, `cos` and `sin`
    /// contiguous `[T, D]`, nothing empty. Otherwise callers compose RoPE
    /// from primitive ops.
    pub fn cuda_rope_supported(&self, cos: &Tensor, sin: &Tensor) -> bool {
        let s = self.shape();
        let r = s.len();
        cfg!(feature = "cuda")
            && self.device.is_cuda()
            && (2..=4).contains(&r)
            && [cos, sin].iter().all(|t| {
                t.device == self.device && t.dtype == DType::F32 && t.is_contiguous() && t.shape() == &s[r - 2..]
            })
            && self.dtype == DType::F32
            && s[r - 1] % 2 == 0
            && self.numel() > 0
    }

    /// Fused rotary embedding (rotate-half layout) of a CUDA F32 tensor,
    /// one launch, read through its strides. Forward (`backward` false):
    /// `y = x*cos + rot(x)*sin`, `rot(x) = [-x2, x1]` over the halves of
    /// the last axis. Backward (`self` is dy): `dx = dy*cos +
    /// rot^T(dy*sin)`, `rot^T(v) = [v2, -v1]`. Each product and the sum
    /// rounded to f32 on its own (no FMA), in the order of the composed
    /// ops. Returns a new contiguous tensor of `self`'s shape. Requires
    /// [`Self::cuda_rope_supported`].
    pub fn cuda_rope(&self, cos: &Tensor, sin: &Tensor, backward: bool) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let op = if backward { "rope_backward" } else { "rope" };
            let backend = self.cuda_f32_backend(op)?;
            if !self.cuda_rope_supported(cos, sin) {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "{op}: x {:?} {:?}, cos {:?}, sin {:?} not supported by the fused kernel",
                        self.shape(),
                        self.dtype,
                        cos.shape(),
                        sin.shape()
                    ),
                });
            }
            let (s, st) = (self.shape(), self.strides());
            let pad = 4 - s.len();
            let mut dims = [1usize; 4];
            let mut strides = [0i64; 4];
            for k in 0..s.len() {
                dims[pad + k] = s[k];
                strides[pad + k] = st[k] as i64;
            }
            let y = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            backend
                .rope_f32(self.cuda_elem_ptr(), cos.cuda_elem_ptr(), sin.cuda_elem_ptr(), y.cuda_elem_ptr(), dims, strides, backward)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA {op} failed: {e}") })?;
            Ok(y)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (cos, sin, backward);
            Self::no_cuda("rope")
        }
    }

    /// Whether [`Self::cuda_rms_norm`] takes `self` (the input) and
    /// `weight`: both F32, contiguous, on the same CUDA device, `weight` of
    /// shape `[len]` with `len` the last dimension of `self`, and neither
    /// empty. Otherwise callers compose the norm from primitive ops.
    pub fn cuda_rms_norm_supported(&self, weight: &Tensor) -> bool {
        cfg!(feature = "cuda")
            && self.device.is_cuda()
            && weight.device == self.device
            && self.dtype == DType::F32
            && weight.dtype == DType::F32
            && self.is_contiguous()
            && weight.is_contiguous()
            && weight.shape().len() == 1
            && self.shape().last() == Some(&weight.shape()[0])
            && self.numel() > 0
    }

    /// Fused RMSNorm forward over the last axis of a CUDA F32 tensor, one
    /// launch: `y = (x * r) * weight` with `r = 1 / sqrt(mean(x^2) + eps)`
    /// per row. Returns `(y, rstd)`, `rstd` of shape `[rows]` holding `r`
    /// for the backward. Requires [`Self::cuda_rms_norm_supported`].
    pub fn cuda_rms_norm(&self, weight: &Tensor, eps: f64) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("rms_norm")?;
            if !self.cuda_rms_norm_supported(weight) {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "rms_norm: x {:?} {:?} contiguous={} and weight {:?} {:?} not supported by the fused kernel",
                        self.shape(),
                        self.dtype,
                        self.is_contiguous(),
                        weight.shape(),
                        weight.dtype
                    ),
                });
            }
            let len = weight.shape()[0];
            let rows = self.numel() / len;
            let y = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            let rstd = Self::cuda_output([rows], DType::F32, self.device)?;
            // Profile only: read x once, write y once.
            crate::gpu::note_op_shape("rms_norm", 2 * 4 * self.numel() as u64, || {
                format!("{:?} {:?} rows={rows} row_len={len}", self.shape(), self.dtype)
            });
            backend
                .rms_norm_f32(self.cuda_elem_ptr(), weight.cuda_elem_ptr(), y.cuda_elem_ptr(), rstd.cuda_elem_ptr(), rows, len, eps as f32)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA rms_norm failed: {e}") })?;
            Ok((y, rstd))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (weight, eps);
            Self::no_cuda("rms_norm")
        }
    }

    /// Fused RMSNorm backward: `self` is the forward input `x`, with the
    /// same `weight`, the forward's `rstd` and the output gradient `grad`
    /// (made contiguous first if it is not). Returns `(dx, dw)`, each only
    /// when asked for. dx alone is one launch; dw takes two (per-block
    /// partial sums, then their sum in a fixed order), and dx comes from the
    /// first of them. No atomics: the same inputs give the same bits.
    pub fn cuda_rms_norm_backward(
        &self,
        weight: &Tensor,
        rstd: &Tensor,
        grad: &Tensor,
        want_dx: bool,
        want_dw: bool,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("rms_norm_backward")?;
            grad.cuda_f32_backend("rms_norm_backward")?;
            if !self.cuda_rms_norm_supported(weight) || grad.shape() != self.shape() || grad.device != self.device {
                return Err(FerrumError::InvalidShape {
                    message: format!(
                        "rms_norm_backward: x {:?}, weight {:?}, grad {:?} not supported by the fused kernel",
                        self.shape(),
                        weight.shape(),
                        grad.shape()
                    ),
                });
            }
            let len = weight.shape()[0];
            let rows = self.numel() / len;
            if rstd.shape() != [rows] || !rstd.is_contiguous() || rstd.device != self.device {
                return Err(FerrumError::InvalidShape { message: format!("rms_norm_backward: rstd {:?}, want [{rows}]", rstd.shape()) });
            }
            if !(want_dx || want_dw) {
                return Ok((None, None));
            }
            let g = grad.contiguous()?;
            let dx = want_dx.then(|| Self::cuda_output(self.shape.clone(), DType::F32, self.device)).transpose()?;
            let (dw, part) = if want_dw {
                let parts = crate::gpu::rms_norm_dw_parts(rows, len).0;
                (
                    Some(Self::cuda_output(weight.shape.clone(), DType::F32, self.device)?),
                    Some(Self::cuda_output([parts, len], DType::F32, self.device)?),
                )
            } else {
                (None, None)
            };
            let ptr = |t: &Option<Tensor>| t.as_ref().map_or(0, |t| t.cuda_elem_ptr());
            backend
                .rms_norm_backward_f32(
                    self.cuda_elem_ptr(),
                    weight.cuda_elem_ptr(),
                    g.cuda_elem_ptr(),
                    rstd.cuda_elem_ptr(),
                    ptr(&dx),
                    ptr(&part),
                    ptr(&dw),
                    rows,
                    len,
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA rms_norm backward failed: {e}") })?;
            Ok((dx, dw))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (weight, rstd, grad, want_dx, want_dw);
            Self::no_cuda("rms_norm_backward")
        }
    }

    /// GELU or SiLU of a CUDA F32 tensor, and (when `with_derivative`) the
    /// elementwise derivative `d out / d x`, both new contiguous tensors.
    pub fn cuda_activation(&self, op: GpuActivation, with_derivative: bool) -> Result<(Tensor, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("activation")?;
            let x = self.contiguous()?;
            let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            let deriv = with_derivative.then(|| Self::cuda_output(self.shape.clone(), DType::F32, self.device)).transpose()?;
            backend
                .activation_f32(
                    x.cuda_elem_ptr(),
                    out.cuda_elem_ptr(),
                    deriv.as_ref().map_or(0, |d| d.cuda_elem_ptr()),
                    self.numel(),
                    op,
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA {op:?} failed: {e}") })?;
            Ok((out, deriv))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (op, with_derivative);
            Self::no_cuda("activation")
        }
    }

    /// GELU / SiLU backward with `self` the forward input: `grad * op'(self)`,
    /// one kernel. The forward then saves its input, not a derivative.
    pub fn cuda_activation_backward(&self, grad: &Tensor, op: GpuActivation) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("activation_backward")?;
            grad.cuda_f32_only("activation_backward")?;
            if self.shape() != grad.shape() || self.device != grad.device {
                return Err(FerrumError::shape_mismatch(
                    "activation_backward",
                    format!("{:?} on {:?}", self.shape(), self.device),
                    format!("{:?} on {:?}", grad.shape(), grad.device),
                ));
            }
            let (x, g) = (self.contiguous()?, grad.contiguous()?);
            let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
            backend
                .activation_backward_f32(x.cuda_elem_ptr(), g.cuda_elem_ptr(), out.cuda_elem_ptr(), self.numel(), op)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA {op:?} backward failed: {e}") })?;
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (grad, op);
            Self::no_cuda("activation_backward")
        }
    }

    /// ReLU backward with `self` the ReLU input: `grad` where `self > 0`,
    /// zero elsewhere. On CUDA one kernel; on the CPU `grad * (self > 0)`.
    pub fn relu_backward(&self, grad: &Tensor) -> Result<Tensor> {
        if self.shape() != grad.shape() {
            return Err(FerrumError::shape_mismatch(
                "relu_backward",
                format!("{:?}", self.shape()),
                format!("{:?}", grad.shape()),
            ));
        }
        if self.device.is_cuda() {
            #[cfg(feature = "cuda")]
            {
                let backend = self.cuda_f32_backend("relu_backward")?;
                grad.cuda_f32_only("relu_backward")?;
                if grad.device != self.device {
                    return Err(FerrumError::DeviceMismatch {
                        operation: "relu_backward",
                        device1: self.device,
                        device2: grad.device,
                    });
                }
                let (x, g) = (self.contiguous()?, grad.contiguous()?);
                let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device)?;
                backend
                    .relu_backward_f32(x.cuda_elem_ptr(), g.cuda_elem_ptr(), out.cuda_elem_ptr(), self.numel())
                    .map_err(|e| FerrumError::InternalError { message: format!("CUDA relu_backward failed: {e}") })?;
                return Ok(out);
            }
            #[cfg(not(feature = "cuda"))]
            return Self::no_cuda("relu_backward");
        }
        let mask = match self.dtype {
            DType::F32 => {
                let m: Vec<f32> = self.to_vec::<f32>()?.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
                Tensor::from_slice(&m, self.shape(), self.device)?
            }
            DType::F64 => {
                let m: Vec<f64> = self.to_vec::<f64>()?.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
                Tensor::from_slice(&m, self.shape(), self.device)?
            }
            dtype => return Err(FerrumError::UnsupportedDType { operation: "relu_backward", dtype }),
        };
        grad.mul(&mask)
    }

    /// Embedding lookup on the GPU: `weight` is a CUDA F32 `[num, dim]`,
    /// `indices` an I64 tensor of any shape on the same device. Returns
    /// `[*indices.shape, dim]`.
    ///
    /// With `check_bounds` an out-of-range index is an error; checking it
    /// reads one 4-byte flag back from the device. Without it the caller
    /// must have checked the indices (the lookup then never reads out of
    /// bounds either, it writes a zero row).
    pub fn cuda_embedding(weight: &Tensor, indices: &Tensor, check_bounds: bool) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = weight.cuda_f32_backend("embedding")?;
            let (num, dim) = Self::embedding_dims(weight, indices)?;
            let idx = indices.contiguous()?;
            let rows = idx.numel();
            let mut out_shape = indices.shape().to_vec();
            out_shape.push(dim);
            let w = weight.contiguous()?;
            let out = Self::cuda_output(out_shape, DType::F32, weight.device)?;
            let status = if check_bounds { Some(Tensor::zeros([1], DType::I32, weight.device)) } else { None };
            backend
                .embedding_f32(
                    w.cuda_elem_ptr(),
                    idx.cuda_elem_ptr(),
                    out.cuda_elem_ptr(),
                    rows,
                    num,
                    dim,
                    status.as_ref().map_or(0, |s| s.cuda_elem_ptr()),
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA embedding failed: {e}") })?;
            if let Some(status) = status {
                if status.to_vec::<i32>()?[0] != 0 {
                    return Err(FerrumError::InvalidShape {
                        message: format!("embedding: an index is out of bounds for {num} entries"),
                    });
                }
            }
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (weight, indices, check_bounds);
            Self::no_cuda("embedding")
        }
    }

    /// Embedding weight gradient on the GPU: the `[*indices.shape, dim]`
    /// CUDA F32 `grad` scatter-added into a fresh `[num, dim]` tensor by
    /// `indices` (I64, same device). The `padding` row gets zero.
    pub fn cuda_embedding_backward(
        grad: &Tensor,
        indices: &Tensor,
        num: usize,
        padding: Option<usize>,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let backend = grad.cuda_f32_backend("embedding_backward")?;
            let dim = *grad.shape().last().unwrap_or(&0);
            let rows = indices.numel();
            if grad.numel() != rows * dim || indices.dtype != DType::I64 || indices.device != grad.device {
                return Err(FerrumError::InternalError {
                    message: format!(
                        "embedding_backward: grad {:?} on {:?}, indices {:?} {:?} on {:?}",
                        grad.shape(),
                        grad.device,
                        indices.shape(),
                        indices.dtype,
                        indices.device
                    ),
                });
            }
            let (g, idx) = (grad.contiguous()?, indices.contiguous()?);
            let out = Self::cuda_output([num, dim], DType::F32, grad.device)?;
            backend
                .embedding_backward_f32(g.cuda_elem_ptr(), idx.cuda_elem_ptr(), out.cuda_elem_ptr(), rows, num, dim, padding)
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA embedding_backward failed: {e}") })?;
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (grad, indices, num, padding);
            Self::no_cuda("embedding_backward")
        }
    }

    /// `(num, dim)` of an embedding weight, after checking the index tensor.
    #[cfg(feature = "cuda")]
    fn embedding_dims(weight: &Tensor, indices: &Tensor) -> Result<(usize, usize)> {
        if weight.ndim() != 2 {
            return Err(FerrumError::InvalidShape {
                message: format!("embedding weight must be 2-D, got {:?}", weight.shape()),
            });
        }
        if indices.dtype != DType::I64 {
            return Err(FerrumError::DTypeMismatch {
                operation: "embedding",
                expected: DType::I64,
                actual: indices.dtype,
            });
        }
        if indices.device != weight.device {
            return Err(FerrumError::DeviceMismatch {
                operation: "embedding",
                device1: weight.device,
                device2: indices.device,
            });
        }
        Ok((weight.shape()[0], weight.shape()[1]))
    }
}
