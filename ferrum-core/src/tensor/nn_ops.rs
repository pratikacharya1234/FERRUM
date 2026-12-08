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
    fn no_cuda<T>(op: &str) -> Result<T> {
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
            let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device);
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
            let dx = Self::cuda_output(self.shape.clone(), DType::F32, self.device);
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

    /// GELU or SiLU of a CUDA F32 tensor, and (when `with_derivative`) the
    /// elementwise derivative `d out / d x`, both new contiguous tensors.
    pub fn cuda_activation(&self, op: GpuActivation, with_derivative: bool) -> Result<(Tensor, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        {
            let backend = self.cuda_f32_backend("activation")?;
            let x = self.contiguous()?;
            let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device);
            let deriv = with_derivative.then(|| Self::cuda_output(self.shape.clone(), DType::F32, self.device));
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
                let out = Self::cuda_output(self.shape.clone(), DType::F32, self.device);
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
            let out = Self::cuda_output(out_shape, DType::F32, weight.device);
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
            let out = Self::cuda_output([num, dim], DType::F32, grad.device);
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
