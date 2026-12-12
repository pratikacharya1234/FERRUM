//! N-dimensional tensor implementation.
//!
//! The [`Tensor`] type is the central data structure in FERRUM. It provides:
//!
//! - N-dimensional array storage with arbitrary dtypes
//! - Zero-copy views (slicing, reshaping, transposing)
//! - Reference-counted storage for efficient memory sharing
//! - Broadcasting for element-wise operations
//! - Optional gradient tracking for autograd
//!
//! ## Creating Tensors
//!
//! ```rust
//! use ferrum_core::prelude::*;
//!
//! // From data
//! let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3], Device::Cpu).unwrap();
//!
//! // Filled tensors
//! let zeros = Tensor::zeros([2, 3], DType::F32, Device::Cpu);
//! let ones = Tensor::ones([2, 3], DType::F32, Device::Cpu);
//!
//! // Random tensors
//! let randn = Tensor::randn([128, 256], DType::F32, Device::Cpu);
//! ```
//!
//! ## Views vs Copies
//!
//! Operations that change the logical layout (reshape, transpose, slice)
//! create views that share the underlying storage:
//!
//! ```rust
//! use ferrum_core::prelude::*;
//!
//! let x = Tensor::randn([6], DType::F32, Device::Cpu);
//! let y = x.reshape([2, 3]).unwrap();  // View, no copy
//! assert_eq!(x.storage_ref_count(), 2);  // Shared storage
//! ```
//!
//! ## Broadcasting
//!
//! Element-wise operations automatically broadcast compatible shapes:
//!
//! ```rust
//! use ferrum_core::prelude::*;
//!
//! let x = Tensor::randn([2, 3, 4], DType::F32, Device::Cpu);
//! let y = Tensor::randn([4], DType::F32, Device::Cpu);
//! let z = x.add(&y).unwrap();  // y is broadcast to [2, 3, 4]
//! ```

use std::fmt;
use std::sync::Arc;

use parking_lot::RwLock;
use rand_distr::{Distribution, Normal, StandardNormal, Uniform};
use smallvec::SmallVec;

use crate::device::Device;
use crate::autograd_ops;
use crate::dtype::{DType, Element};
use crate::error::{FerrumError, Result};
use crate::shape::Shape;
use crate::storage::Storage;

/// Maximum dimensions for stack-allocated stride arrays.
const MAX_INLINE_DIMS: usize = 6;

/// N-dimensional tensor.
///
/// See module documentation for usage examples.
#[derive(Clone)]
pub struct Tensor {
    /// Underlying storage (shared via Arc).
    storage: Storage,
    /// Shape of the tensor.
    shape: Shape,
    /// Strides for each dimension (in elements, not bytes).
    strides: SmallVec<[usize; MAX_INLINE_DIMS]>,
    /// Offset into storage (in elements).
    offset: usize,
    /// Data type.
    dtype: DType,
    /// Device where data resides.
    device: Device,
    /// Whether this tensor requires gradient computation.
    requires_grad: bool,
    /// Accumulated gradient (for autograd).
    grad: Option<Arc<RwLock<Option<Tensor>>>>,
    /// Unique ID for autograd tracking.
    tensor_id: u64,
}

impl Tensor {
    // ========================================================================
    // CONSTRUCTORS
    // ========================================================================

    /// Create a tensor filled with zeros.
    pub fn zeros(shape: impl Into<Shape>, dtype: DType, device: Device) -> Self {
        let shape = shape.into();
        let numel = shape.numel();
        let size_bytes = numel * dtype.size_of();

        let storage = Storage::zeros(size_bytes, device).expect("Failed to allocate storage");

        let strides = shape.strides_contiguous();

        Self {
            storage,
            shape,
            strides,
            offset: 0,
            dtype,
            device,
            requires_grad: false,
            grad: None,
            tensor_id: autograd_ops::new_tensor_id(),
        }
    }

    /// Create a tensor filled with ones.
    pub fn ones(shape: impl Into<Shape>, dtype: DType, device: Device) -> Self {
        let shape = shape.into();
        let mut tensor = Self::zeros(shape, dtype, device);
        tensor.fill_scalar(1.0);
        tensor
    }

    /// Create a tensor filled with a scalar value.
    pub fn full(shape: impl Into<Shape>, value: f64, dtype: DType, device: Device) -> Self {
        let shape = shape.into();
        let mut tensor = Self::zeros(shape, dtype, device);
        tensor.fill_scalar(value);
        tensor
    }

    /// Create a tensor with uninitialized storage. Panics when the allocation
    /// fails; [`Self::try_uninit`] returns the error.
    ///
    /// # Safety
    ///
    /// The contents are uninitialized. Reading before writing is undefined behavior.
    pub unsafe fn uninit(shape: impl Into<Shape>, dtype: DType, device: Device) -> Self {
        Self::try_uninit(shape, dtype, device).expect("Failed to allocate storage")
    }

    /// [`Self::uninit`], returning an allocation failure (on CUDA,
    /// [`FerrumError::OutOfMemory`]) as an error.
    ///
    /// # Safety
    ///
    /// The contents are uninitialized. Reading before writing is undefined behavior.
    pub unsafe fn try_uninit(shape: impl Into<Shape>, dtype: DType, device: Device) -> Result<Self> {
        let shape = shape.into();
        let storage = Storage::uninit(shape.numel() * dtype.size_of(), device)?;
        let strides = shape.strides_contiguous();
        Ok(Self {
            storage,
            shape,
            strides,
            offset: 0,
            dtype,
            device,
            requires_grad: false,
            grad: None,
            tensor_id: autograd_ops::new_tensor_id(),
        })
    }

    /// Create a tensor from a slice of data.
    pub fn from_slice<T: Element + bytemuck::Pod>(
        data: &[T],
        shape: impl Into<Shape>,
        device: Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        if data.len() != numel {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "Data length {} doesn't match shape {:?} (numel={})",
                    data.len(),
                    shape,
                    numel
                ),
            });
        }

        let storage = Storage::from_slice(data, device)?;
        let strides = shape.strides_contiguous();

        Ok(Self {
            storage,
            shape,
            strides,
            offset: 0,
            dtype: T::DTYPE,
            device,
            requires_grad: false,
            grad: None,
            tensor_id: autograd_ops::new_tensor_id(),
        })
    }

    /// Create a tensor from a Vec (takes ownership).
    pub fn from_vec<T: Element + bytemuck::Pod>(
        data: Vec<T>,
        shape: impl Into<Shape>,
        device: Device,
    ) -> Result<Self> {
        Self::from_slice(&data, shape, device)
    }

    /// Create a tensor with values from a standard normal distribution.
    pub fn randn(shape: impl Into<Shape>, dtype: DType, device: Device) -> Self {
        let shape = shape.into();
        let _numel = shape.numel();

        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            // Sample on the host, then upload: device storage cannot be
            // written through host slices.
            let mut rng = rand::thread_rng();
            let dist = StandardNormal;
            return match dtype {
                DType::F32 => {
                    let data: Vec<f32> =
                        (0..shape.numel()).map(|_| dist.sample(&mut rng)).collect();
                    Self::from_slice(&data, shape, device)
                        .expect("CUDA randn upload failed")
                }
                DType::F64 => {
                    let data: Vec<f64> =
                        (0..shape.numel()).map(|_| dist.sample(&mut rng)).collect();
                    Self::from_slice(&data, shape, device)
                        .expect("CUDA randn upload failed")
                }
                _ => panic!("randn only supports floating point dtypes, got {:?}", dtype),
            };
        }

        let tensor = Self::zeros(shape, dtype, device);
        let mut rng = rand::thread_rng();

        match dtype {
            DType::F32 => {
                let dist = StandardNormal;
                let mut guard = tensor.storage.write_as::<f32>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            DType::F64 => {
                let dist = StandardNormal;
                let mut guard = tensor.storage.write_as::<f64>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            _ => {
                panic!("randn only supports floating point dtypes, got {:?}", dtype);
            }
        }

        tensor
    }

    /// Create a tensor with values from a normal distribution.
    pub fn normal(
        shape: impl Into<Shape>,
        mean: f64,
        std: f64,
        dtype: DType,
        device: Device,
    ) -> Self {
        let shape = shape.into();

        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            let mut rng = rand::thread_rng();
            return match dtype {
                DType::F32 => {
                    let dist = Normal::new(mean as f32, std as f32).unwrap();
                    let data: Vec<f32> =
                        (0..shape.numel()).map(|_| dist.sample(&mut rng)).collect();
                    Self::from_slice(&data, shape, device)
                        .expect("CUDA normal upload failed")
                }
                DType::F64 => {
                    let dist = Normal::new(mean, std).unwrap();
                    let data: Vec<f64> =
                        (0..shape.numel()).map(|_| dist.sample(&mut rng)).collect();
                    Self::from_slice(&data, shape, device)
                        .expect("CUDA normal upload failed")
                }
                _ => panic!("normal only supports floating point dtypes, got {:?}", dtype),
            };
        }

        let tensor = Self::zeros(shape, dtype, device);
        let mut rng = rand::thread_rng();

        match dtype {
            DType::F32 => {
                let dist = Normal::new(mean as f32, std as f32).unwrap();
                let mut guard = tensor.storage.write_as::<f32>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            DType::F64 => {
                let dist = Normal::new(mean, std).unwrap();
                let mut guard = tensor.storage.write_as::<f64>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            _ => {
                panic!(
                    "normal only supports floating point dtypes, got {:?}",
                    dtype
                );
            }
        }

        tensor
    }

    /// Create a tensor with values uniformly distributed in [low, high).
    pub fn uniform(
        shape: impl Into<Shape>,
        low: f64,
        high: f64,
        dtype: DType,
        device: Device,
    ) -> Self {
        let shape = shape.into();

        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            let mut rng = rand::thread_rng();
            return match dtype {
                DType::F32 => {
                    let dist = Uniform::new(low as f32, high as f32);
                    let data: Vec<f32> =
                        (0..shape.numel()).map(|_| dist.sample(&mut rng)).collect();
                    Self::from_slice(&data, shape, device)
                        .expect("CUDA uniform upload failed")
                }
                DType::F64 => {
                    let dist = Uniform::new(low, high);
                    let data: Vec<f64> =
                        (0..shape.numel()).map(|_| dist.sample(&mut rng)).collect();
                    Self::from_slice(&data, shape, device)
                        .expect("CUDA uniform upload failed")
                }
                _ => panic!("uniform on CUDA supports floating point dtypes, got {:?}", dtype),
            };
        }

        let tensor = Self::zeros(shape, dtype, device);
        let mut rng = rand::thread_rng();

        match dtype {
            DType::F32 => {
                let dist = Uniform::new(low as f32, high as f32);
                let mut guard = tensor.storage.write_as::<f32>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            DType::F64 => {
                let dist = Uniform::new(low, high);
                let mut guard = tensor.storage.write_as::<f64>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            DType::I32 => {
                let dist = Uniform::new(low as i32, high as i32);
                let mut guard = tensor.storage.write_as::<i32>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            DType::I64 => {
                let dist = Uniform::new(low as i64, high as i64);
                let mut guard = tensor.storage.write_as::<i64>();
                for x in guard.as_mut_slice().iter_mut() {
                    *x = dist.sample(&mut rng);
                }
            }
            _ => {
                panic!("uniform not supported for {:?}", dtype);
            }
        }

        tensor
    }

    /// Create an identity matrix.
    pub fn eye(n: usize, dtype: DType, device: Device) -> Self {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            // Built on the host: these ops have no GPU kernel, and their CPU
            // code below reads storage directly, which is invalid for CUDA memory.
            return Self::eye(n, dtype, Device::Cpu)
                .to_device(device)
                .expect("eye: upload to CUDA failed");
        }
        let tensor = Self::zeros([n, n], dtype, device);

        match dtype {
            DType::F32 => {
                let mut guard = tensor.storage.write_as::<f32>();
                for i in 0..n {
                    guard[i * n + i] = 1.0;
                }
            }
            DType::F64 => {
                let mut guard = tensor.storage.write_as::<f64>();
                for i in 0..n {
                    guard[i * n + i] = 1.0;
                }
            }
            _ => {
                panic!("eye only supports floating point dtypes");
            }
        }

        tensor
    }

    /// Create a 1D tensor with evenly spaced values.
    pub fn arange(start: f64, end: f64, step: f64, dtype: DType, device: Device) -> Self {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            // Built on the host (the CPU code reads storage directly).
            return Self::arange(start, end, step, dtype, Device::Cpu)
                .to_device(device)
                .expect("arange: upload to CUDA failed");
        }
        let n = ((end - start) / step).ceil() as usize;
        let tensor = Self::zeros([n], dtype, device);

        match dtype {
            DType::F32 => {
                let mut guard = tensor.storage.write_as::<f32>();
                for (i, x) in guard.as_mut_slice().iter_mut().enumerate() {
                    *x = (start + i as f64 * step) as f32;
                }
            }
            DType::F64 => {
                let mut guard = tensor.storage.write_as::<f64>();
                for (i, x) in guard.as_mut_slice().iter_mut().enumerate() {
                    *x = start + i as f64 * step;
                }
            }
            DType::I32 => {
                let mut guard = tensor.storage.write_as::<i32>();
                for (i, x) in guard.as_mut_slice().iter_mut().enumerate() {
                    *x = (start + i as f64 * step) as i32;
                }
            }
            DType::I64 => {
                let mut guard = tensor.storage.write_as::<i64>();
                for (i, x) in guard.as_mut_slice().iter_mut().enumerate() {
                    *x = (start + i as f64 * step) as i64;
                }
            }
            _ => panic!("arange not supported for {:?}", dtype),
        }

        tensor
    }

    /// Create a 1D tensor with n evenly spaced values between start and end.
    pub fn linspace(start: f64, end: f64, n: usize, dtype: DType, device: Device) -> Self {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            // Built on the host (the CPU code reads storage directly).
            return Self::linspace(start, end, n, dtype, Device::Cpu)
                .to_device(device)
                .expect("linspace: upload to CUDA failed");
        }
        if n == 0 {
            return Self::zeros([0], dtype, device);
        }
        if n == 1 {
            return Self::full([1], start, dtype, device);
        }

        let step = (end - start) / (n - 1) as f64;
        let tensor = Self::zeros([n], dtype, device);

        match dtype {
            DType::F32 => {
                let mut guard = tensor.storage.write_as::<f32>();
                for (i, x) in guard.as_mut_slice().iter_mut().enumerate() {
                    *x = (start + i as f64 * step) as f32;
                }
            }
            DType::F64 => {
                let mut guard = tensor.storage.write_as::<f64>();
                for (i, x) in guard.as_mut_slice().iter_mut().enumerate() {
                    *x = start + i as f64 * step;
                }
            }
            _ => panic!("linspace only supports floating point dtypes"),
        }

        tensor
    }

    /// Concatenate tensors along a dimension.
    /// 
    /// All tensors must have the same shape except in the concatenating dimension.
    /// 
    /// # Arguments
    /// * `tensors` - Slice of tensors to concatenate
    /// * `dim` - The dimension along which to concatenate
    /// 
    /// # Example
    /// ```ignore
    /// let a = Tensor::from_slice(&[1.0, 2.0, 3.0], [3], Device::Cpu)?;
    /// let b = Tensor::from_slice(&[4.0, 5.0, 6.0], [3], Device::Cpu)?;
    /// let c = Tensor::cat(&[&a, &b], 0)?;  // Shape: [6]
    /// ```
    pub fn cat(tensors: &[&Tensor], dim: i64) -> Result<Self> {
        if tensors.is_empty() {
            return Err(FerrumError::InvalidShape {
                message: "cat requires at least one tensor".to_string(),
            });
        }
        
        let first = tensors[0];
        let ndim = first.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for {} dimensions", dim, ndim),
            });
        }
        
        // Validate all tensors have same dtype, device, and compatible shapes
        let dtype = first.dtype;
        let device = first.device;
        let base_shape = first.shape();
        
        let mut total_dim_size = base_shape[axis];
        
        for (i, t) in tensors.iter().enumerate().skip(1) {
            if t.dtype != dtype {
                return Err(FerrumError::InvalidShape {
                    message: format!("cat: dtype mismatch at tensor {}", i),
                });
            }
            if t.device != device {
                return Err(FerrumError::InvalidShape {
                    message: format!("cat: device mismatch at tensor {}", i),
                });
            }
            let t_shape = t.shape();
            if t_shape.len() != ndim {
                return Err(FerrumError::InvalidShape {
                    message: format!("cat: dimension mismatch at tensor {}", i),
                });
            }
            for (d, (&a, &b)) in base_shape.iter().zip(t_shape.iter()).enumerate() {
                if d != axis && a != b {
                    return Err(FerrumError::InvalidShape {
                        message: format!(
                            "cat: shape mismatch at tensor {} dim {} ({} vs {})",
                            i, d, a, b
                        ),
                    });
                }
            }
            total_dim_size += t_shape[axis];
        }
        
        // Build output shape
        let mut out_shape: Vec<usize> = base_shape.to_vec();
        out_shape[axis] = total_dim_size;
        let out_shape = Shape::from(out_shape);
        
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            // No GPU concat kernel: concatenate detached host copies, upload
            // the result, and record the backward on the original inputs.
            let host: Vec<Tensor> = tensors
                .iter()
                .map(|t| t.detach().to_device(Device::Cpu))
                .collect::<Result<_>>()?;
            let refs: Vec<&Tensor> = host.iter().collect();
            let result = Self::cat(&refs, dim)?.to_device(device)?;
            return Ok(Self::record_cat(result, tensors, axis));
        }

        let result = Self::zeros(out_shape.clone(), dtype, device);
        
        // Calculate strides for copying
        let pre_axis_size: usize = base_shape[..axis].iter().product();
        let post_axis_size: usize = base_shape[axis + 1..].iter().product();
        let pre_axis_size = if pre_axis_size == 0 { 1 } else { pre_axis_size };
        let post_axis_size = if post_axis_size == 0 { 1 } else { post_axis_size };
        
        match dtype {
            DType::F32 => {
                let mut dst = result.storage.write_as::<f32>();
                let mut axis_offset = 0;
                
                for t in tensors {
                    let t_contiguous = t.contiguous()?;
                    let src = t_contiguous.storage.read_as::<f32>();
                    let t_axis_size = t.shape()[axis];
                    
                    for pre in 0..pre_axis_size {
                        for a in 0..t_axis_size {
                            for post in 0..post_axis_size {
                                let src_idx = pre * t_axis_size * post_axis_size + a * post_axis_size + post;
                                let dst_idx = pre * total_dim_size * post_axis_size + (axis_offset + a) * post_axis_size + post;
                                dst[dst_idx] = src[src_idx];
                            }
                        }
                    }
                    axis_offset += t_axis_size;
                }
            }
            DType::F64 => {
                let mut dst = result.storage.write_as::<f64>();
                let mut axis_offset = 0;
                
                for t in tensors {
                    let t_contiguous = t.contiguous()?;
                    let src = t_contiguous.storage.read_as::<f64>();
                    let t_axis_size = t.shape()[axis];
                    
                    for pre in 0..pre_axis_size {
                        for a in 0..t_axis_size {
                            for post in 0..post_axis_size {
                                let src_idx = pre * t_axis_size * post_axis_size + a * post_axis_size + post;
                                let dst_idx = pre * total_dim_size * post_axis_size + (axis_offset + a) * post_axis_size + post;
                                dst[dst_idx] = src[src_idx];
                            }
                        }
                    }
                    axis_offset += t_axis_size;
                }
            }
            DType::I64 => {
                let mut dst = result.storage.write_as::<i64>();
                let mut axis_offset = 0;
                
                for t in tensors {
                    let t_contiguous = t.contiguous()?;
                    let src = t_contiguous.storage.read_as::<i64>();
                    let t_axis_size = t.shape()[axis];
                    
                    for pre in 0..pre_axis_size {
                        for a in 0..t_axis_size {
                            for post in 0..post_axis_size {
                                let src_idx = pre * t_axis_size * post_axis_size + a * post_axis_size + post;
                                let dst_idx = pre * total_dim_size * post_axis_size + (axis_offset + a) * post_axis_size + post;
                                dst[dst_idx] = src[src_idx];
                            }
                        }
                    }
                    axis_offset += t_axis_size;
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "cat",
                    dtype,
                });
            }
        }
        
        Ok(Self::record_cat(result, tensors, axis))
    }

    /// Mark `result` of a cat along `axis` as needing a gradient when any
    /// input does, and record its backward.
    fn record_cat(mut result: Tensor, tensors: &[&Tensor], axis: usize) -> Tensor {
        result.requires_grad = tensors.iter().any(|t| t.requires_grad);
        if result.requires_grad && autograd_ops::is_autograd_enabled() {
            let sizes: Vec<usize> = tensors.iter().map(|t| t.shape()[axis]).collect();
            autograd_ops::record_operation(
                Box::new(autograd_ops::CatBackward {
                    dim: axis,
                    sizes,
                }),
                tensors,
                result.tensor_id,
                vec![],
            );
        }
        result
    }

    /// Stack tensors along a new dimension.
    /// 
    /// All tensors must have exactly the same shape.
    /// 
    /// # Arguments
    /// * `tensors` - Slice of tensors to stack
    /// * `dim` - The dimension at which to insert the new axis
    /// 
    /// # Example
    /// ```ignore
    /// let a = Tensor::from_slice(&[1.0, 2.0], [2], Device::Cpu)?;
    /// let b = Tensor::from_slice(&[3.0, 4.0], [2], Device::Cpu)?;
    /// let c = Tensor::stack(&[&a, &b], 0)?;  // Shape: [2, 2]
    /// ```
    pub fn stack(tensors: &[&Tensor], dim: i64) -> Result<Self> {
        if tensors.is_empty() {
            return Err(FerrumError::InvalidShape {
                message: "stack requires at least one tensor".to_string(),
            });
        }
        
        let first = tensors[0];
        let ndim = first.shape.ndim() + 1;  // +1 for new dimension
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for {} dimensions", dim, ndim),
            });
        }
        
        // Unsqueeze all tensors at the specified dimension, then cat
        let unsqueezed: Result<Vec<_>> = tensors.iter()
            .map(|t| t.unsqueeze(dim))
            .collect();
        let unsqueezed = unsqueezed?;
        let refs: Vec<&Tensor> = unsqueezed.iter().collect();
        
        Self::cat(&refs, dim)
    }

    // ========================================================================
    // PROPERTIES
    // ========================================================================

    /// Get the shape of the tensor.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Get the shape as a Shape object.
    #[inline]
    pub fn shape_obj(&self) -> &Shape {
        &self.shape
    }

    /// Get the number of dimensions.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    /// Get the total number of elements.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Get the strides.
    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Get the data type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get the device.
    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    /// Check if this tensor requires gradients.
    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    /// Get the size of a specific dimension.
    pub fn size(&self, dim: i64) -> Result<usize> {
        self.shape.dim(dim)
    }

    /// Check if the tensor is contiguous in memory.
    pub fn is_contiguous(&self) -> bool {
        self.shape.is_contiguous(&self.strides)
    }

    /// Check if this is a scalar (0-dimensional tensor).
    #[inline]
    pub fn is_scalar(&self) -> bool {
        self.shape.is_scalar()
    }

    /// Get the storage reference count.
    #[inline]
    pub fn storage_ref_count(&self) -> usize {
        self.storage.ref_count()
    }

    // ========================================================================
    // GRADIENT METHODS
    // ========================================================================

    /// Enable gradient computation for this tensor.
    pub fn set_requires_grad(&mut self, requires_grad: bool) {
        if requires_grad && !self.dtype.supports_grad() {
            panic!(
                "Cannot require gradients for non-floating point dtype {:?}",
                self.dtype
            );
        }
        self.requires_grad = requires_grad;
        if requires_grad && self.grad.is_none() {
            self.grad = Some(Arc::new(RwLock::new(None)));
        }
    }

    /// Create a new tensor with gradient tracking enabled.
    pub fn with_requires_grad(mut self, requires_grad: bool) -> Self {
        self.set_requires_grad(requires_grad);
        self
    }

    /// Mark a freshly built op output as part of the autograd graph. Like
    /// every other op output it requires a gradient but has no gradient slot:
    /// only leaves keep `.grad()`.
    pub(crate) fn into_op_output(mut self) -> Self {
        self.requires_grad = true;
        self
    }

    /// Unique autograd id of this tensor (used by the graph to link ops).
    pub fn autograd_id(&self) -> u64 {
        self.tensor_id
    }

    /// Get the gradient tensor (if computed).
    pub fn grad(&self) -> Option<Tensor> {
        self.grad.as_ref().and_then(|g| g.read().clone())
    }

    /// Set the gradient tensor.
    pub fn set_grad(&self, grad: Option<Tensor>) {
        if let Some(ref g) = self.grad {
            *g.write() = grad;
        }
    }

    /// Zero the gradient.
    pub fn zero_grad(&self) {
        self.set_grad(None);
    }

    /// Accumulate gradient (used during backward pass).
    #[allow(dead_code)]
    pub(crate) fn accumulate_grad(&self, grad: &Tensor) -> Result<()> {
        if let Some(ref g) = self.grad {
            let mut guard = g.write();
            if let Some(ref mut existing) = *guard {
                // Add to existing gradient
                *existing = existing.add(grad)?;
            } else {
                *guard = Some(grad.clone());
            }
        }
        Ok(())
    }

    /// Detach this tensor from the computation graph.
    pub fn detach(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            offset: self.offset,
            dtype: self.dtype,
            device: self.device,
            requires_grad: false,
            grad: None,
            tensor_id: autograd_ops::new_tensor_id(),
        }
    }

    // ========================================================================
    // SHAPE MANIPULATION
    // ========================================================================

    /// Reshape the tensor to a new shape (view if possible).
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();

        if !self.shape.can_reshape_to(&new_shape) {
            return Err(FerrumError::ReshapeError {
                src_numel: self.numel(),
                target: Box::new(new_shape.clone()),
                target_numel: new_shape.numel(),
            });
        }

        // If contiguous, we can create a view
        if self.is_contiguous() {
            let new_strides = new_shape.strides_contiguous();
            let out = self.new_view(new_shape.clone(), new_strides, self.offset);
            if self.requires_grad && autograd_ops::is_autograd_enabled() {
                autograd_ops::record_operation(
                    Box::new(autograd_ops::ReshapeBackward {
                        input_shape: self.shape().to_vec(),
                    }),
                    &[self],
                    out.autograd_id(),
                    vec![],
                );
            }
            return Ok(out);
        }

        // Non-contiguous: need to make contiguous first
        let contiguous = self.contiguous()?;
        contiguous.reshape(new_shape)
    }

    /// Flatten the tensor to 1D.
    pub fn flatten(&self) -> Result<Self> {
        self.reshape([self.numel()])
    }

    /// Ensure the tensor is contiguous in memory.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }

        #[cfg(feature = "cuda")]
        let new_tensor = if self.device.is_cuda() {
            self.cuda_materialize_contiguous()?
        } else {
            self.copy_contiguous_cpu()?
        };
        #[cfg(not(feature = "cuda"))]
        let new_tensor = self.copy_contiguous_cpu()?;

        // A copy is a new value: its own identity and gradient slot. Its
        // backward is the identity (the gradient is already in input layout).
        let mut out = new_tensor;
        out.tensor_id = autograd_ops::new_tensor_id();
        out.requires_grad = self.requires_grad;
        out.grad = if self.requires_grad {
            Some(Arc::new(RwLock::new(None)))
        } else {
            None
        };
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::IdentityBackward),
                &[self],
                out.autograd_id(),
                vec![],
            );
        }
        Ok(out)
    }

    /// Copy a non-contiguous tensor into fresh contiguous CPU storage.
    fn copy_contiguous_cpu(&self) -> Result<Self> {
        // Need to copy data to new contiguous storage
        let mut new_tensor = unsafe { Self::uninit(self.shape.clone(), self.dtype, self.device) };

        // Copy data element by element respecting strides
        self.copy_to_contiguous(&mut new_tensor)?;
        Ok(new_tensor)
    }

    // ========================================================================
    // CUDA DISPATCH
    //
    // Every compute op checks `device.is_cuda()` at its entry and routes
    // here. These helpers either run the op on the registered GPU backend
    // or fail loudly — there is deliberately no silent CPU fallback for
    // CUDA tensors.
    // ========================================================================

    /// The registered GPU backend, or a loud error telling the user how
    /// to get one.
    #[cfg(feature = "cuda")]
    fn gpu_backend(op: &'static str) -> Result<&'static dyn crate::gpu::GpuBackend> {
        crate::gpu::backend().ok_or_else(|| FerrumError::NotImplemented {
            feature: format!(
                "CUDA dispatch for '{op}': no GPU backend registered \
                 (call ferrum_cuda::register_gpu_backend() at startup)"
            ),
        })
    }

    /// Guard: GPU compute is implemented for F32 only.
    #[cfg(feature = "cuda")]
    fn cuda_f32_only(&self, op: &'static str) -> Result<()> {
        if self.dtype != DType::F32 {
            return Err(FerrumError::NotImplemented {
                feature: format!(
                    "CUDA dispatch not implemented for '{op}' with dtype {:?} (F32 only)",
                    self.dtype
                ),
            });
        }
        Ok(())
    }

    /// Device address of this tensor's first element (offset applied).
    #[cfg(feature = "cuda")]
    fn cuda_elem_ptr(&self) -> u64 {
        self.storage.device_ptr() + (self.offset * self.dtype.size_of()) as u64
    }

    /// Strides of `self` broadcast against `target_dims`, derived from the
    /// tensor's *actual* strides (stride 0 on broadcast dimensions).
    fn broadcast_view_strides(
        &self,
        target_dims: &[usize],
    ) -> Result<SmallVec<[usize; MAX_INLINE_DIMS]>> {
        let src_dims = self.shape.dims();
        if src_dims.len() > target_dims.len() {
            return Err(FerrumError::BroadcastError {
                lhs: Box::new(self.shape.clone()),
                rhs: Box::new(Shape::from(target_dims.to_vec())),
            });
        }
        let pad = target_dims.len() - src_dims.len();
        let mut out: SmallVec<[usize; MAX_INLINE_DIMS]> =
            SmallVec::with_capacity(target_dims.len());
        for _ in 0..pad {
            out.push(0);
        }
        for i in 0..src_dims.len() {
            if src_dims[i] == target_dims[pad + i] {
                out.push(self.strides[i]);
            } else if src_dims[i] == 1 {
                out.push(0);
            } else {
                return Err(FerrumError::BroadcastError {
                    lhs: Box::new(self.shape.clone()),
                    rhs: Box::new(Shape::from(target_dims.to_vec())),
                });
            }
        }
        Ok(out)
    }

    /// Fresh contiguous CUDA tensor for an op whose kernel writes every
    /// element. `zeros` would upload a host buffer of zeros first (see
    /// `fill_scalar`), a full extra host-to-device copy per op.
    #[cfg(feature = "cuda")]
    fn cuda_output(shape: impl Into<Shape>, dtype: DType, device: Device) -> Result<Self> {
        // SAFETY: every caller passes the result to a GPU kernel or cuBLAS
        // call that overwrites all elements before anything reads them.
        unsafe { Self::try_uninit(shape, dtype, device) }
    }

    /// Materialize a non-contiguous CUDA view into contiguous storage.
    #[cfg(feature = "cuda")]
    fn cuda_materialize_contiguous(&self) -> Result<Self> {
        self.cuda_f32_only("contiguous")?;
        let backend = Self::gpu_backend("contiguous")?;
        let result = Self::cuda_output(self.shape.clone(), self.dtype, self.device)?;
        backend
            .copy_strided_f32(
                self.cuda_elem_ptr(),
                result.cuda_elem_ptr(),
                self.shape.dims(),
                &self.strides,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA contiguous failed: {e}"),
            })?;
        Ok(result)
    }

    /// Element-wise binary op (with broadcasting) on the GPU.
    #[cfg(feature = "cuda")]
    fn cuda_binary(&self, other: &Tensor, op_name: &'static str) -> Result<Self> {
        use crate::gpu::GpuBinaryOp;
        let op = match op_name {
            "add" => GpuBinaryOp::Add,
            "sub" => GpuBinaryOp::Sub,
            "mul" => GpuBinaryOp::Mul,
            "div" => GpuBinaryOp::Div,
            _ => {
                return Err(FerrumError::NotImplemented {
                    feature: format!("CUDA dispatch not implemented for '{op_name}'"),
                })
            }
        };
        self.cuda_f32_only(op_name)?;
        let backend = Self::gpu_backend(op_name)?;

        let result_shape = Shape::broadcast(&self.shape, &other.shape)?;
        let dims = result_shape.dims().to_vec();
        let a_strides = self.broadcast_view_strides(&dims)?;
        let b_strides = other.broadcast_view_strides(&dims)?;

        let result = Self::cuda_output(result_shape, self.dtype, self.device)?;
        backend
            .binary_f32(
                self.cuda_elem_ptr(),
                other.cuda_elem_ptr(),
                result.cuda_elem_ptr(),
                &dims,
                &a_strides,
                &b_strides,
                op,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA {op_name} failed: {e}"),
            })?;
        Ok(result)
    }

    /// Element-wise unary op on the GPU.
    #[cfg(feature = "cuda")]
    fn cuda_unary(&self, op_name: &'static str) -> Result<Self> {
        use crate::gpu::GpuUnaryOp;
        let op = match op_name {
            "neg" => GpuUnaryOp::Neg,
            "exp" => GpuUnaryOp::Exp,
            "log" => GpuUnaryOp::Log,
            "sqrt" => GpuUnaryOp::Sqrt,
            "abs" => GpuUnaryOp::Abs,
            "relu" => GpuUnaryOp::Relu,
            "sigmoid" => GpuUnaryOp::Sigmoid,
            "tanh" => GpuUnaryOp::Tanh,
            _ => {
                return Err(FerrumError::NotImplemented {
                    feature: format!("CUDA dispatch not implemented for '{op_name}'"),
                })
            }
        };
        self.cuda_f32_only(op_name)?;
        let backend = Self::gpu_backend(op_name)?;

        let input = self.contiguous()?;
        let result = Self::cuda_output(self.shape.clone(), self.dtype, self.device)?;
        backend
            .unary_f32(
                input.cuda_elem_ptr(),
                result.cuda_elem_ptr(),
                input.numel(),
                op,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA {op_name} failed: {e}"),
            })?;
        Ok(result)
    }

    /// Element-wise scalar op on the GPU.
    #[cfg(feature = "cuda")]
    fn cuda_scalar(&self, scalar: f64, op: crate::gpu::GpuScalarOp) -> Result<Self> {
        self.cuda_f32_only("scalar op")?;
        let backend = Self::gpu_backend("scalar op")?;

        let input = self.contiguous()?;
        let result = Self::cuda_output(self.shape.clone(), self.dtype, self.device)?;
        backend
            .scalar_f32(
                input.cuda_elem_ptr(),
                result.cuda_elem_ptr(),
                input.numel(),
                scalar as f32,
                op,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA scalar op failed: {e}"),
            })?;
        Ok(result)
    }

    /// Global sum on the GPU, into a scalar tensor. `divisor` turns the
    /// sum into a mean when set.
    #[cfg(feature = "cuda")]
    fn cuda_reduce_all(&self, op_name: &'static str, divisor: Option<f64>) -> Result<Self> {
        self.cuda_f32_only(op_name)?;
        let backend = Self::gpu_backend(op_name)?;

        let input = self.contiguous()?;
        let result = Self::cuda_output(Shape::scalar(), self.dtype, self.device)?;
        backend
            .reduce_sum_f32(input.cuda_elem_ptr(), result.cuda_elem_ptr(), input.numel())
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA {op_name} failed: {e}"),
            })?;
        if let Some(d) = divisor {
            backend
                .scalar_f32(
                    result.cuda_elem_ptr(),
                    result.cuda_elem_ptr(),
                    1,
                    d as f32,
                    crate::gpu::GpuScalarOp::Div,
                )
                .map_err(|e| FerrumError::InternalError {
                    message: format!("CUDA {op_name} failed: {e}"),
                })?;
        }
        Ok(result)
    }

    /// Sum along an axis on the GPU. Input decomposed as [pre, axis, post].
    #[cfg(feature = "cuda")]
    fn cuda_sum_dim(
        &self,
        new_shape: Shape,
        pre: usize,
        axis_size: usize,
        post: usize,
    ) -> Result<Self> {
        self.cuda_f32_only("sum_dim")?;
        let backend = Self::gpu_backend("sum_dim")?;

        let input = self.contiguous()?;
        let result = Self::cuda_output(new_shape, self.dtype, self.device)?;
        backend
            .reduce_sum_dim_f32(
                input.cuda_elem_ptr(),
                result.cuda_elem_ptr(),
                pre,
                axis_size,
                post,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA sum_dim failed: {e}"),
            })?;
        Ok(result)
    }

    /// 2-D matmul on the GPU via the backend (cuBLAS).
    #[cfg(feature = "cuda")]
    fn cuda_matmul_2d(&self, other: &Tensor, m: usize, k: usize, n: usize) -> Result<Self> {
        self.cuda_f32_only("matmul")?;
        let backend = Self::gpu_backend("matmul")?;

        if m == 0 || n == 0 || k == 0 {
            return Ok(Self::zeros([m, n], self.dtype, self.device));
        }
        if let Some(result) = self.cuda_matmul_strided(other, &[], m, k, n)? {
            return Ok(result);
        }
        let a = self.contiguous()?;
        let b = other.contiguous()?;
        let result = Self::cuda_output([m, n], self.dtype, self.device)?;
        backend
            .matmul_f32(
                a.cuda_elem_ptr(),
                b.cuda_elem_ptr(),
                result.cuda_elem_ptr(),
                m,
                k,
                n,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA matmul failed: {e}"),
            })?;
        Ok(result)
    }

    /// In-place element-wise update on the GPU: `self = self OP other`.
    /// `self` must be contiguous (parameters and gradients are).
    #[cfg(feature = "cuda")]
    fn cuda_binary_inplace(&self, other: &Tensor, op: crate::gpu::GpuBinaryOp) -> Result<()> {
        self.cuda_f32_only("in-place op")?;
        let backend = Self::gpu_backend("in-place op")?;
        if !self.is_contiguous() {
            return Err(FerrumError::NotImplemented {
                feature: "CUDA in-place op on non-contiguous tensor".to_string(),
            });
        }

        let dims = self.shape.dims().to_vec();
        let self_strides = self.strides.clone();
        let other_strides = other.broadcast_view_strides(&dims)?;
        backend
            .binary_f32(
                self.cuda_elem_ptr(),
                other.cuda_elem_ptr(),
                self.cuda_elem_ptr(),
                &dims,
                &self_strides,
                &other_strides,
                op,
            )
            .map_err(|e| FerrumError::InternalError {
                message: format!("CUDA in-place op failed: {e}"),
            })
    }

    /// Copy data to a contiguous tensor (helper).
    fn copy_to_contiguous(&self, dst: &mut Tensor) -> Result<()> {
        match self.dtype {
            DType::F32 => self.copy_to_contiguous_typed::<f32>(dst),
            DType::F64 => self.copy_to_contiguous_typed::<f64>(dst),
            DType::I32 => self.copy_to_contiguous_typed::<i32>(dst),
            DType::I64 => self.copy_to_contiguous_typed::<i64>(dst),
            _ => Err(FerrumError::not_implemented(format!(
                "copy_to_contiguous for {:?}",
                self.dtype
            ))),
        }
    }

    fn copy_to_contiguous_typed<T: Copy + bytemuck::Pod + Send + Sync>(&self, dst: &mut Tensor) -> Result<()> {
        if self.storage.same_buffer(&dst.storage) {
            return Err(FerrumError::InternalError {
                message: "copy_to_contiguous: destination shares a buffer with the source".to_string(),
            });
        }
        let src_data = self.storage.read_as::<T>();
        let mut dst_data = dst.storage.write_as::<T>();
        let numel = self.numel();
        if numel == 0 {
            return Ok(());
        }

        // A strided gather is the elementwise kernel with an op that keeps
        // its first operand: same row merging, row loops and threading.
        let src = &src_data.as_slice()[self.offset..];
        let strides = self.strides();
        broadcast_binary_op(
            src,
            src,
            &mut dst_data.as_mut_slice()[..numel],
            self.shape(),
            strides,
            strides,
            &|x: T, _: T| x,
        );
        Ok(())
    }

    /// Transpose two dimensions.
    pub fn transpose(&self, dim0: i64, dim1: i64) -> Result<Self> {
        let ndim = self.ndim();
        let d0 = self.shape.normalize_dim(dim0)?;
        let d1 = self.shape.normalize_dim(dim1)?;

        let mut perm: Vec<usize> = (0..ndim).collect();
        perm.swap(d0, d1);
        self.permute(&perm)
    }

    /// Transpose (for 2D tensors, swaps dimensions).
    pub fn t(&self) -> Result<Self> {
        if self.ndim() != 2 {
            return Err(FerrumError::InvalidShape {
                message: format!("t() requires 2D tensor, got {}D", self.ndim()),
            });
        }
        self.transpose(0, 1)
    }

    /// Permute dimensions.
    pub fn permute(&self, dims: &[usize]) -> Result<Self> {
        let new_shape = self.shape.transpose(dims)?;
        let new_strides: SmallVec<[usize; MAX_INLINE_DIMS]> =
            dims.iter().map(|&d| self.strides[d]).collect();

        let out = self.new_view(new_shape, new_strides, self.offset);
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            // inverse[dims[i]] = i: the gradient of output dim i maps back to input dim dims[i].
            let mut inverse_perm = vec![0usize; dims.len()];
            for (i, &d) in dims.iter().enumerate() {
                inverse_perm[d] = i;
            }
            autograd_ops::record_operation(
                Box::new(autograd_ops::PermuteBackward { inverse_perm }),
                &[self],
                out.autograd_id(),
                vec![],
            );
        }
        Ok(out)
    }

    /// A view of `self` with its own autograd identity and gradient slot.
    ///
    /// Sharing `tensor_id` or the gradient cell with the source would make the
    /// view's gradient land on the base tensor, untransposed.
    fn new_view(
        &self,
        shape: Shape,
        strides: SmallVec<[usize; MAX_INLINE_DIMS]>,
        offset: usize,
    ) -> Self {
        Self {
            storage: self.storage.clone(),
            shape,
            strides,
            offset,
            dtype: self.dtype,
            device: self.device,
            requires_grad: self.requires_grad,
            grad: if self.requires_grad {
                Some(Arc::new(RwLock::new(None)))
            } else {
                None
            },
            tensor_id: autograd_ops::new_tensor_id(),
        }
    }

    /// Add a dimension of size 1.
    pub fn unsqueeze(&self, dim: i64) -> Result<Self> {
        let new_shape = self.shape.unsqueeze(dim)?;
        let actual_dim = if dim < 0 {
            (self.ndim() as i64 + dim + 1) as usize
        } else {
            dim as usize
        };

        let mut new_strides = self.strides.clone();
        // Insert stride of 0 for the new dimension (or calculate based on next dim)
        let new_stride = if actual_dim < self.ndim() {
            self.strides[actual_dim] * self.shape[actual_dim]
        } else {
            1
        };
        new_strides.insert(actual_dim, new_stride);

        let out = self.new_view(new_shape, new_strides, self.offset);
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::ReshapeBackward { input_shape: self.shape().to_vec() }),
                &[self],
                out.autograd_id(),
                vec![],
            );
        }
        Ok(out)
    }

    /// Remove dimensions of size 1.
    pub fn squeeze(&self, dim: Option<i64>) -> Result<Self> {
        let new_shape = self.shape.squeeze(dim)?;

        // Filter out strides for squeezed dimensions
        let new_strides: SmallVec<[usize; MAX_INLINE_DIMS]> = match dim {
            None => self
                .shape
                .dims()
                .iter()
                .zip(self.strides.iter())
                .filter(|(&d, _)| d != 1)
                .map(|(_, &s)| s)
                .collect(),
            Some(d) => {
                let actual_dim = self.shape.normalize_dim(d)?;
                let mut strides = self.strides.clone();
                strides.remove(actual_dim);
                strides
            }
        };

        let out = self.new_view(new_shape, new_strides, self.offset);
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::ReshapeBackward { input_shape: self.shape().to_vec() }),
                &[self],
                out.autograd_id(),
                vec![],
            );
        }
        Ok(out)
    }

    /// Expand tensor to a larger size (broadcasting).
    pub fn expand(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();

        // Broadcast strides must come from this tensor's actual strides, not
        // from the shape's contiguous layout: `self` may already be a view
        // (e.g. a previous expand with stride 0), and assuming contiguity
        // here produces strides that index past the underlying storage.
        let new_strides = self.broadcast_view_strides(new_shape.dims())?;

        let out = self.new_view(new_shape, new_strides, self.offset);
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::ExpandBackward { input_shape: self.shape().to_vec() }),
                &[self],
                out.autograd_id(),
                vec![],
            );
        }
        Ok(out)
    }

    /// Returns a new tensor that is a narrowed version of this tensor.
    /// 
    /// The dimension `dim` is narrowed from `start` to `start + length`.
    /// 
    /// # Arguments
    /// * `dim` - The dimension along which to narrow
    /// * `start` - The starting index
    /// * `length` - The length of the narrowed dimension
    pub fn narrow(&self, dim: usize, start: usize, length: usize) -> Result<Self> {
        autograd_ops::require_backward("narrow", &[self])?;
        let shape = self.shape();
        
        if dim >= shape.len() {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for {} dimensions", dim, shape.len()),
            });
        }
        
        if start + length > shape[dim] {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "narrow: start ({}) + length ({}) exceeds dim size ({})",
                    start, length, shape[dim]
                ),
            });
        }
        
        // Calculate new shape
        let mut new_dims: Vec<usize> = shape.to_vec();
        new_dims[dim] = length;
        let new_shape = Shape::from(new_dims);
        
        // Calculate new offset
        let new_offset = self.offset + start * self.strides[dim];
        
        Ok(Self {
            storage: self.storage.clone(),
            shape: new_shape,
            strides: self.strides.clone(),
            offset: new_offset,
            dtype: self.dtype,
            device: self.device,
            requires_grad: self.requires_grad,
            grad: None, // Grad not propagated for views
            tensor_id: autograd_ops::new_tensor_id(), // New ID for the view
        })
    }

    // ========================================================================
    // DATA ACCESS
    // ========================================================================

    /// Get a single element as f64.
    pub fn item(&self) -> Result<f64> {
        if self.numel() != 1 {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "item() requires tensor with 1 element, got {}",
                    self.numel()
                ),
            });
        }

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let elem = self.dtype.size_of();
            let mut bytes = vec![0u8; elem];
            self.storage.copy_to_host(&mut bytes, self.offset * elem)?;
            return match self.dtype {
                DType::F32 => Ok(f32::from_le_bytes(bytes.try_into().unwrap()) as f64),
                DType::F64 => Ok(f64::from_le_bytes(bytes.try_into().unwrap())),
                DType::I32 => Ok(i32::from_le_bytes(bytes.try_into().unwrap()) as f64),
                DType::I64 => Ok(i64::from_le_bytes(bytes.try_into().unwrap()) as f64),
                _ => Err(FerrumError::not_implemented(format!(
                    "item() for {:?}",
                    self.dtype
                ))),
            };
        }

        match self.dtype {
            DType::F32 => {
                let data = self.storage.read_as::<f32>();
                Ok(data[self.offset] as f64)
            }
            DType::F64 => {
                let data = self.storage.read_as::<f64>();
                Ok(data[self.offset])
            }
            DType::I32 => {
                let data = self.storage.read_as::<i32>();
                Ok(data[self.offset] as f64)
            }
            DType::I64 => {
                let data = self.storage.read_as::<i64>();
                Ok(data[self.offset] as f64)
            }
            _ => Err(FerrumError::not_implemented(format!(
                "item() for {:?}",
                self.dtype
            ))),
        }
    }

    /// Convert to a Vec (copies data).
    pub fn to_vec<T: Element + bytemuck::Pod>(&self) -> Result<Vec<T>> {
        if T::DTYPE != self.dtype {
            return Err(FerrumError::DTypeMismatch {
                operation: "to_vec",
                expected: T::DTYPE,
                actual: self.dtype,
            });
        }

        let contiguous = self.contiguous()?;

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let elem = std::mem::size_of::<T>();
            let mut out = vec![T::zeroed(); contiguous.numel()];
            let bytes = bytemuck::cast_slice_mut(&mut out);
            contiguous
                .storage
                .copy_to_host(bytes, contiguous.offset * elem)?;
            return Ok(out);
        }

        let data = contiguous.storage.read_as::<T>();
        Ok(data.as_slice()[contiguous.offset..contiguous.offset + contiguous.numel()].to_vec())
    }

    /// Fill tensor with a scalar value.
    fn fill_scalar(&mut self, value: f64) {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            // Build the fill on the host and upload; a fill kernel is not
            // worth the plumbing for constructor-time initialization.
            let bytes: Vec<u8> = match self.dtype {
                DType::F32 => bytemuck::cast_slice(&vec![value as f32; self.numel()]).to_vec(),
                DType::F64 => bytemuck::cast_slice(&vec![value; self.numel()]).to_vec(),
                DType::I32 => bytemuck::cast_slice(&vec![value as i32; self.numel()]).to_vec(),
                DType::I64 => bytemuck::cast_slice(&vec![value as i64; self.numel()]).to_vec(),
                _ => panic!("fill_scalar not supported for {:?}", self.dtype),
            };
            self.storage
                .copy_from_host(&bytes, self.offset * self.dtype.size_of())
                .expect("CUDA fill_scalar upload failed");
            return;
        }

        match self.dtype {
            DType::F32 => {
                let mut data = self.storage.write_as::<f32>();
                for x in data.as_mut_slice().iter_mut() {
                    *x = value as f32;
                }
            }
            DType::F64 => {
                let mut data = self.storage.write_as::<f64>();
                for x in data.as_mut_slice().iter_mut() {
                    *x = value;
                }
            }
            DType::I32 => {
                let mut data = self.storage.write_as::<i32>();
                for x in data.as_mut_slice().iter_mut() {
                    *x = value as i32;
                }
            }
            DType::I64 => {
                let mut data = self.storage.write_as::<i64>();
                for x in data.as_mut_slice().iter_mut() {
                    *x = value as i64;
                }
            }
            _ => panic!("fill_scalar not supported for {:?}", self.dtype),
        }
    }

    // ========================================================================
    // TYPE/DEVICE CONVERSION
    // ========================================================================

    /// Convert tensor to a different dtype.
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if self.dtype == dtype {
            return Ok(self.clone());
        }
        autograd_ops::require_backward("to_dtype", &[self])?;
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            // No GPU cast kernel; convert a host copy and upload it.
            return self.detach().to_device(Device::Cpu)?.to_dtype(dtype)?.to_device(self.device);
        }

        let contiguous = self.contiguous()?;
        let mut new_tensor = Self::zeros(self.shape.clone(), dtype, self.device);

        // Type conversion dispatch
        match (self.dtype, dtype) {
            (DType::F32, DType::F64) => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = new_tensor.storage.write_as::<f64>();
                for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = *s as f64;
                }
            }
            (DType::F64, DType::F32) => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = new_tensor.storage.write_as::<f32>();
                for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = *s as f32;
                }
            }
            (DType::F32, DType::I32) => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = new_tensor.storage.write_as::<i32>();
                for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = *s as i32;
                }
            }
            (DType::I32, DType::F32) => {
                let src = contiguous.storage.read_as::<i32>();
                let mut dst = new_tensor.storage.write_as::<f32>();
                for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = *s as f32;
                }
            }
            _ => {
                return Err(FerrumError::not_implemented(format!(
                    "dtype conversion from {:?} to {:?}",
                    self.dtype, dtype
                )));
            }
        }

        new_tensor.requires_grad = self.requires_grad && dtype.supports_grad();
        Ok(new_tensor)
    }

    /// Move tensor to a different device.
    pub fn to_device(&self, device: Device) -> Result<Self> {
        if self.device == device {
            return Ok(self.clone());
        }
        autograd_ops::require_backward("to_device", &[self])?;

        // CPU to CPU is a no-op
        if self.device.is_cpu() && device.is_cpu() {
            return Ok(self.clone());
        }

        // CPU to CUDA: upload (cuMemAlloc happens inside Storage::uninit,
        // the copy is cuMemcpyHtoD via Storage::copy_from_host).
        if self.device.is_cpu() && device.is_cuda() {
            let src = self.contiguous()?;
            let elem = src.dtype.size_of();
            let nbytes = src.numel() * elem;

            let mut new_tensor = unsafe { Self::try_uninit(src.shape.clone(), src.dtype, device)? };
            {
                let data = src.storage.read_as::<u8>();
                let start = src.offset * elem;
                new_tensor
                    .storage
                    .copy_from_host(&data.as_slice()[start..start + nbytes], 0)?;
            }
            new_tensor.requires_grad = self.requires_grad;
            if self.requires_grad {
                new_tensor = new_tensor.with_requires_grad(true);
            }
            return Ok(new_tensor);
        }

        // CUDA to CPU: download via cuMemcpyDtoH.
        if self.device.is_cuda() && device.is_cpu() {
            let src = self.contiguous()?;
            let elem = src.dtype.size_of();
            let nbytes = src.numel() * elem;

            let mut bytes = vec![0u8; nbytes];
            src.storage.copy_to_host(&mut bytes, src.offset * elem)?;

            let mut new_tensor = unsafe { Self::uninit(src.shape.clone(), src.dtype, Device::Cpu) };
            new_tensor.storage.copy_from_host(&bytes, 0)?;
            new_tensor.requires_grad = self.requires_grad;
            if self.requires_grad {
                new_tensor = new_tensor.with_requires_grad(true);
            }
            return Ok(new_tensor);
        }

        // CUDA to CUDA across devices is not supported yet.
        if self.device.is_cuda() && device.is_cuda() {
            return Err(FerrumError::not_implemented(
                "peer-to-peer CUDA device transfer",
            ));
        }

        Err(FerrumError::not_implemented(format!(
            "Device transfer from {:?} to {:?}",
            self.device, device
        )))
    }

    // ========================================================================
    // BASIC ARITHMETIC WITH AUTOGRAD SUPPORT
    // ========================================================================

    /// Element-wise addition with automatic differentiation.
    pub fn add(&self, other: &Tensor) -> Result<Self> {
        let result = self.binary_op(other, "add", |a, b| a + b, |a, b| a + b)?;
        
        // Record operation for autograd
        if (self.requires_grad || other.requires_grad) && autograd_ops::is_autograd_enabled() {
            let backward = autograd_ops::AddBackward {
                a_shape: self.shape.clone(),
                b_shape: other.shape.clone(),
            };
            autograd_ops::record_operation(
                Box::new(backward),
                &[self, other],
                result.tensor_id,
                vec![self.clone(), other.clone()], // Save inputs to set gradients
            );
        }
        
        Ok(result)
    }

    /// Element-wise subtraction with automatic differentiation.
    pub fn sub(&self, other: &Tensor) -> Result<Self> {
        let result = self.binary_op(other, "sub", |a, b| a - b, |a, b| a - b)?;
        
        // Record operation for autograd
        if (self.requires_grad || other.requires_grad) && autograd_ops::is_autograd_enabled() {
            let backward = autograd_ops::SubBackward {
                a_shape: self.shape.clone(),
                b_shape: other.shape.clone(),
            };
            autograd_ops::record_operation(
                Box::new(backward),
                &[self, other],
                result.tensor_id,
                vec![self.clone(), other.clone()], // Save inputs to set gradients
            );
        }
        
        Ok(result)
    }

    /// Element-wise multiplication with automatic differentiation.
    pub fn mul(&self, other: &Tensor) -> Result<Self> {
        let result = self.binary_op(other, "mul", |a, b| a * b, |a, b| a * b)?;
        
        // Record operation for autograd - save inputs for backward
        if (self.requires_grad || other.requires_grad) && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::MulBackward),
                &[self, other],
                result.tensor_id,
                vec![self.clone(), other.clone()],
            );
        }
        
        Ok(result)
    }

    /// Element-wise division with automatic differentiation.
    pub fn div(&self, other: &Tensor) -> Result<Self> {
        let result = self.binary_op(other, "div", |a, b| a / b, |a, b| a / b)?;
        
        // Record operation for autograd - save inputs for backward
        if (self.requires_grad || other.requires_grad) && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::DivBackward),
                &[self, other],
                result.tensor_id,
                vec![self.clone(), other.clone()],
            );
        }
        
        Ok(result)
    }

    /// Add a scalar.
    pub fn add_scalar(&self, scalar: f64) -> Result<Self> {
        let mut result = self.scalar_op(scalar, "add_scalar", |a, s| a + s, |a, s| a + s)?;
        result.requires_grad = self.requires_grad;
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::AddScalarBackward),
                &[self],
                result.tensor_id,
                vec![],
            );
        }
        Ok(result)
    }

    /// Multiply by a scalar.
    pub fn mul_scalar(&self, scalar: f64) -> Result<Self> {
        let mut result = self.scalar_op(scalar, "mul_scalar", |a, s| a * s, |a, s| a * s)?;
        result.requires_grad = self.requires_grad;
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::ScaleBackward { scalar }),
                &[self],
                result.tensor_id,
                vec![],
            );
        }
        Ok(result)
    }

    // ========================================================================
    // IN-PLACE OPERATIONS (for optimizer updates, no autograd)
    // ========================================================================

    /// Contiguous view of `other` that does not share a buffer with `self`.
    ///
    /// In-place ops take a write lock on `self` and a read lock on `other`. If both
    /// tensors share one buffer those locks are on the same `RwLock`, which deadlocks,
    /// so the aliased case copies `other` into its own buffer first.
    fn unaliased_contiguous(&self, other: &Tensor) -> Result<Tensor> {
        let c = other.contiguous()?;
        if !self.storage.same_buffer(&c.storage) {
            return Ok(c);
        }
        match c.dtype {
            DType::F32 => Tensor::from_slice(&c.to_vec::<f32>()?, c.shape().to_vec(), c.device()),
            DType::F64 => Tensor::from_slice(&c.to_vec::<f64>()?, c.shape().to_vec(), c.device()),
            DType::I32 => Tensor::from_slice(&c.to_vec::<i32>()?, c.shape().to_vec(), c.device()),
            DType::I64 => Tensor::from_slice(&c.to_vec::<i64>()?, c.shape().to_vec(), c.device()),
            dtype => Err(FerrumError::UnsupportedDType { operation: "in-place op on aliased tensors", dtype }),
        }
    }

    /// Storage index of every element of `self`, in row-major (logical) order.
    fn storage_indices(&self) -> Vec<usize> {
        let shape = self.shape();
        let ndim = shape.len();
        let numel = self.numel();
        let mut out = Vec::with_capacity(numel);
        let mut coords = vec![0usize; ndim];
        for _ in 0..numel {
            let mut idx = self.offset;
            for d in 0..ndim {
                idx += coords[d] * self.strides[d];
            }
            out.push(idx);
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        out
    }

    /// An in-place target must not map two elements to one storage slot. A stride
    /// of 0 on a dimension longer than 1 (as `expand` makes) would do that, and the
    /// result would depend on iteration order, so such targets are rejected.
    fn check_inplace_target(&self, operation: &'static str) -> Result<()> {
        let overlapping = self
            .shape()
            .iter()
            .zip(self.strides.iter())
            .any(|(&size, &stride)| size > 1 && stride == 0);
        if overlapping {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "{operation}: target has overlapping elements (stride 0, e.g. from expand); \
                     call contiguous() first"
                ),
            });
        }
        Ok(())
    }

    /// CPU body of `self op= other` for one element type. Honours the offset and
    /// strides of both tensors, copies `other` first when it shares `self`'s buffer,
    /// and takes the two locks in a fixed global order.
    fn binary_inplace_cpu<T: Copy + bytemuck::Pod>(
        &self,
        other: &Tensor,
        f: impl Fn(&mut T, T),
    ) -> Result<()> {
        let src = self.unaliased_contiguous(other)?;
        let n = self.numel();
        let (mut dst_guard, src_guard) = Storage::lock_write_read::<T>(&self.storage, &src.storage);
        let src_vals = &src_guard.as_slice()[src.offset..src.offset + n];
        let dst = dst_guard.as_mut_slice();
        if self.is_contiguous() {
            for (d, &s) in dst[self.offset..self.offset + n].iter_mut().zip(src_vals) {
                f(d, s);
            }
        } else {
            for (i, &s) in self.storage_indices().into_iter().zip(src_vals) {
                f(&mut dst[i], s);
            }
        }
        Ok(())
    }

    /// CPU body of a scalar in-place op; touches only the elements of `self`.
    fn scalar_inplace_cpu<T: Copy + bytemuck::Pod>(&self, f: impl Fn(&mut T)) {
        let n = self.numel();
        let mut guard = self.storage.write_as::<T>();
        let data = guard.as_mut_slice();
        if self.is_contiguous() {
            data[self.offset..self.offset + n].iter_mut().for_each(f);
        } else {
            for i in self.storage_indices() {
                f(&mut data[i]);
            }
        }
    }

    /// In-place subtraction: self = self - other
    ///
    /// This operation does NOT record to autograd and should only be used
    /// for optimizer parameter updates.
    pub fn sub_inplace(&self, other: &Tensor) -> Result<()> {
        // Verify shapes match exactly for in-place operation
        if self.shape != other.shape {
            return Err(FerrumError::shape_mismatch(
                "sub_inplace",
                format!("{:?}", self.shape.dims()),
                format!("{:?}", other.shape.dims()),
            ));
        }

        // Verify dtype matches
        if self.dtype != other.dtype {
            return Err(FerrumError::DTypeMismatch {
                operation: "sub_inplace",
                expected: self.dtype,
                actual: other.dtype,
            });
        }

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            return self.cuda_binary_inplace(other, crate::gpu::GpuBinaryOp::Sub);
        }

        self.check_inplace_target("sub_inplace")?;
        match self.dtype {
            DType::F32 => self.binary_inplace_cpu::<f32>(other, |s, o| *s -= o)?,
            DType::F64 => self.binary_inplace_cpu::<f64>(other, |s, o| *s -= o)?,
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "sub_inplace",
                    dtype: self.dtype,
                });
            }
        }

        Ok(())
    }

    /// In-place addition: self = self + other
    ///
    /// This operation does NOT record to autograd and should only be used
    /// for optimizer parameter updates or gradient accumulation.
    pub fn add_inplace(&self, other: &Tensor) -> Result<()> {
        if self.shape != other.shape {
            return Err(FerrumError::shape_mismatch(
                "add_inplace",
                format!("{:?}", self.shape.dims()),
                format!("{:?}", other.shape.dims()),
            ));
        }

        if self.dtype != other.dtype {
            return Err(FerrumError::DTypeMismatch {
                operation: "add_inplace",
                expected: self.dtype,
                actual: other.dtype,
            });
        }

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            return self.cuda_binary_inplace(other, crate::gpu::GpuBinaryOp::Add);
        }

        self.check_inplace_target("add_inplace")?;
        match self.dtype {
            DType::F32 => self.binary_inplace_cpu::<f32>(other, |s, o| *s += o)?,
            DType::F64 => self.binary_inplace_cpu::<f64>(other, |s, o| *s += o)?,
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "add_inplace",
                    dtype: self.dtype,
                });
            }
        }

        Ok(())
    }

    /// In-place scalar multiplication: self = self * scalar
    pub fn mul_scalar_inplace(&self, scalar: f64) -> Result<()> {
        autograd_ops::require_backward("mul_scalar_inplace", &[self])?;
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            self.cuda_f32_only("mul_scalar_inplace")?;
            let backend = Self::gpu_backend("mul_scalar_inplace")?;
            if !self.is_contiguous() {
                return Err(FerrumError::NotImplemented {
                    feature: "CUDA in-place op on non-contiguous tensor".to_string(),
                });
            }
            return backend
                .scalar_f32(
                    self.cuda_elem_ptr(),
                    self.cuda_elem_ptr(),
                    self.numel(),
                    scalar as f32,
                    crate::gpu::GpuScalarOp::Mul,
                )
                .map_err(|e| FerrumError::InternalError {
                    message: format!("CUDA mul_scalar_inplace failed: {e}"),
                });
        }

        self.check_inplace_target("mul_scalar_inplace")?;
        match self.dtype {
            DType::F32 => {
                let s = scalar as f32;
                self.scalar_inplace_cpu::<f32>(|v| *v *= s);
            }
            DType::F64 => self.scalar_inplace_cpu::<f64>(|v| *v *= scalar),
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "mul_scalar_inplace",
                    dtype: self.dtype,
                });
            }
        }

        Ok(())
    }

    /// Generic binary operation with broadcasting.
    fn binary_op<F32Op, F64Op>(
        &self,
        other: &Tensor,
        op_name: &'static str,
        f32_op: F32Op,
        f64_op: F64Op,
    ) -> Result<Self>
    where
        F32Op: Fn(f32, f32) -> f32 + Sync,
        F64Op: Fn(f64, f64) -> f64 + Sync,
    {
        // Check device and dtype compatibility
        if self.device != other.device {
            return Err(FerrumError::DeviceMismatch {
                operation: op_name,
                device1: self.device,
                device2: other.device,
            });
        }
        if self.dtype != other.dtype {
            return Err(FerrumError::DTypeMismatch {
                operation: op_name,
                expected: self.dtype,
                actual: other.dtype,
            });
        }

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let mut result = self.cuda_binary(other, op_name)?;
            result.requires_grad = self.requires_grad || other.requires_grad;
            return Ok(result);
        }

        // Calculate broadcast shape
        let result_shape = Shape::broadcast(&self.shape, &other.shape)?;
        // SAFETY: broadcast_binary_op writes every output element before
        // anything reads it (an unsupported dtype returns before any read).
        let mut result = unsafe { Self::uninit(result_shape.clone(), self.dtype, self.device) };

        // Get contiguous data
        let a = self.contiguous()?;
        let b = other.contiguous()?;

        // Calculate broadcast strides
        let a_strides = a.shape.broadcast_strides(&result_shape)?;
        let b_strides = b.shape.broadcast_strides(&result_shape)?;

        match self.dtype {
            DType::F32 => {
                let a_data = a.storage.read_as::<f32>();
                let b_data = b.storage.read_as::<f32>();
                let mut r_data = result.storage.write_as::<f32>();

                broadcast_binary_op(
                    a_data.as_slice(),
                    b_data.as_slice(),
                    r_data.as_mut_slice(),
                    result_shape.dims(),
                    &a_strides,
                    &b_strides,
                    &f32_op,
                );
            }
            DType::F64 => {
                let a_data = a.storage.read_as::<f64>();
                let b_data = b.storage.read_as::<f64>();
                let mut r_data = result.storage.write_as::<f64>();

                broadcast_binary_op(
                    a_data.as_slice(),
                    b_data.as_slice(),
                    r_data.as_mut_slice(),
                    result_shape.dims(),
                    &a_strides,
                    &b_strides,
                    &f64_op,
                );
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: op_name,
                    dtype: self.dtype,
                });
            }
        }

        result.requires_grad = self.requires_grad || other.requires_grad;
        Ok(result)
    }

    /// Generic scalar operation.
    fn scalar_op<F32Op, F64Op>(
        &self,
        scalar: f64,
        op_name: &'static str,
        f32_op: F32Op,
        f64_op: F64Op,
    ) -> Result<Self>
    where
        F32Op: Fn(f32, f32) -> f32,
        F64Op: Fn(f64, f64) -> f64,
    {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            use crate::gpu::GpuScalarOp;
            let op = match op_name {
                "add_scalar" => GpuScalarOp::Add,
                "sub_scalar" => GpuScalarOp::Sub,
                // `neg` is `x * -1` (scalar_op is called with -1.0), so it
                // runs as the GPU scalar multiply.
                "mul_scalar" | "neg" => GpuScalarOp::Mul,
                "div_scalar" => GpuScalarOp::Div,
                _ => {
                    return Err(FerrumError::NotImplemented {
                        feature: format!("CUDA dispatch not implemented for '{op_name}'"),
                    })
                }
            };
            let mut result = self.cuda_scalar(scalar, op)?;
            result.requires_grad = self.requires_grad;
            return Ok(result);
        }

        // SAFETY: the loops below write every output element (the source
        // holds at least as many) before anything reads it.
        let mut result = unsafe { Self::uninit(self.shape.clone(), self.dtype, self.device) };
        let contiguous = self.contiguous()?;

        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = result.storage.write_as::<f32>();
                let s = scalar as f32;
                for (d, a) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = f32_op(*a, s);
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = result.storage.write_as::<f64>();
                for (d, a) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = f64_op(*a, scalar);
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: op_name,
                    dtype: self.dtype,
                });
            }
        }

        result.requires_grad = self.requires_grad;
        Ok(result)
    }

    /// Negate the tensor with automatic differentiation.
    pub fn neg(&self) -> Result<Self> {
        // Compute directly (not via mul_scalar) so the op is recorded exactly once.
        let mut result = self.scalar_op(-1.0, "neg", |a, s| a * s, |a, s| a * s)?;
        result.requires_grad = self.requires_grad;

        // Record operation for autograd
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::NegBackward),
                &[self],
                result.tensor_id,
                vec![],
            );
        }
        
        Ok(result)
    }

    /// Sum all elements with automatic differentiation.
    pub fn sum(&self) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let mut result = self.cuda_reduce_all("sum", None)?;
            result.requires_grad = self.requires_grad;
            if self.requires_grad && autograd_ops::is_autograd_enabled() {
                autograd_ops::record_operation(
                    Box::new(autograd_ops::SumBackward {
                        input_shape: self.shape.clone(),
                    }),
                    &[self],
                    result.tensor_id,
                    vec![],
                );
            }
            return Ok(result);
        }

        let contiguous = self.contiguous()?;
        let mut result = Self::zeros(Shape::scalar(), self.dtype, self.device);

        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let sum: f32 = src.as_slice().iter().sum();
                result.storage.write_as::<f32>()[0] = sum;
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let sum: f64 = src.as_slice().iter().sum();
                result.storage.write_as::<f64>()[0] = sum;
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "sum",
                    dtype: self.dtype,
                });
            }
        }

        result.requires_grad = self.requires_grad;
        
        // Record operation for autograd
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::SumBackward {
                    input_shape: self.shape.clone(),
                }),
                &[self],
                result.tensor_id,
                vec![],
            );
        }
        
        Ok(result)
    }

    /// Mean of all elements with automatic differentiation.
    pub fn mean(&self) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let mut result = self.cuda_reduce_all("mean", Some(self.numel() as f64))?;
            result.requires_grad = self.requires_grad;
            if self.requires_grad && autograd_ops::is_autograd_enabled() {
                autograd_ops::record_operation(
                    Box::new(autograd_ops::MeanBackward {
                        input_shape: self.shape.clone(),
                    }),
                    &[self],
                    result.tensor_id,
                    vec![],
                );
            }
            return Ok(result);
        }

        let contiguous = self.contiguous()?;
        let n = self.numel() as f64;
        let mut result = Self::zeros(Shape::scalar(), self.dtype, self.device);

        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let sum: f32 = src.as_slice().iter().sum();
                result.storage.write_as::<f32>()[0] = sum / (n as f32);
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let sum: f64 = src.as_slice().iter().sum();
                result.storage.write_as::<f64>()[0] = sum / n;
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "mean",
                    dtype: self.dtype,
                });
            }
        }

        result.requires_grad = self.requires_grad;
        
        // Record operation for autograd
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::MeanBackward {
                    input_shape: self.shape.clone(),
                }),
                &[self],
                result.tensor_id,
                vec![],
            );
        }
        
        Ok(result)
    }

    /// Sum along a specific dimension with automatic differentiation.
    /// 
    /// # Arguments
    /// * `dim` - The dimension to reduce
    /// * `keepdim` - If true, keeps the reduced dimension with size 1
    pub fn sum_dim(&self, dim: i64, keepdim: bool) -> Result<Self> {
        let ndim = self.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for shape {:?}", dim, self.shape()),
            });
        }
        
        let contiguous = self.contiguous()?;
        let shape = self.shape();
        
        // Calculate output shape
        let mut new_dims: Vec<usize> = shape.to_vec();
        if keepdim {
            new_dims[axis] = 1;
        } else {
            new_dims.remove(axis);
        }
        let new_shape = if new_dims.is_empty() {
            Shape::scalar()
        } else {
            Shape::from(new_dims)
        };
        
        // Calculate strides for iteration
        let pre_axis_size: usize = shape[..axis].iter().product();
        let axis_size = shape[axis];
        let post_axis_size: usize = shape[axis + 1..].iter().product();
        let pre_axis_size = if pre_axis_size == 0 { 1 } else { pre_axis_size };
        let post_axis_size = if post_axis_size == 0 { 1 } else { post_axis_size };

        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let mut result =
                self.cuda_sum_dim(new_shape, pre_axis_size, axis_size, post_axis_size)?;
            result.requires_grad = self.requires_grad;
            if self.requires_grad && autograd_ops::is_autograd_enabled() {
                autograd_ops::record_operation(
                    Box::new(autograd_ops::SumDimBackward {
                        input_shape: self.shape.clone(),
                        dim: axis,
                        keepdim,
                    }),
                    &[self],
                    result.tensor_id,
                    vec![],
                );
            }
            return Ok(result);
        }

        let mut result = Self::zeros(new_shape.clone(), self.dtype, self.device);
        
        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = result.storage.write_as::<f32>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut sum = 0.0f32;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            sum += src[idx];
                        }
                        let out_idx = pre * post_axis_size + post;
                        dst[out_idx] = sum;
                    }
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = result.storage.write_as::<f64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut sum = 0.0f64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            sum += src[idx];
                        }
                        let out_idx = pre * post_axis_size + post;
                        dst[out_idx] = sum;
                    }
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "sum_dim",
                    dtype: self.dtype,
                });
            }
        }
        
        result.requires_grad = self.requires_grad;
        
        // Record operation for autograd
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::SumDimBackward {
                    input_shape: self.shape.clone(),
                    dim: axis,
                    keepdim,
                }),
                &[self],
                result.tensor_id,
                vec![],
            );
        }
        
        Ok(result)
    }

    /// Mean along a specific dimension with automatic differentiation.
    /// 
    /// # Arguments
    /// * `dim` - The dimension to reduce
    /// * `keepdim` - If true, keeps the reduced dimension with size 1
    pub fn mean_dim(&self, dim: i64, keepdim: bool) -> Result<Self> {
        let ndim = self.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for shape {:?}", dim, self.shape()),
            });
        }
        
        let n = self.shape()[axis] as f64;
        let sum_result = self.sum_dim(dim, keepdim)?;
        
        // Divide by the size of the reduced dimension
        let mut result = sum_result.mul_scalar(1.0 / n)?;
        result.requires_grad = self.requires_grad;
        
        // We need to override the recorded operation for proper gradient
        // The sum_dim already recorded, but mean needs different gradient
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            // Note: The gradient is handled by the sum_dim backward multiplied by 1/n
            // which is correct because mean = sum / n, so d(mean)/dx = (1/n) * d(sum)/dx
        }
        
        Ok(result)
    }

    /// Find the indices of maximum values along a dimension.
    /// 
    /// # Arguments
    /// * `dim` - The dimension to reduce
    /// * `keepdim` - If true, keeps the reduced dimension with size 1
    pub fn argmax(&self, dim: i64, keepdim: bool) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            // No GPU kernel; the CPU code reads storage directly, which is
            // invalid for CUDA memory. No backward, so a host copy is exact.
            return self.detach().to_device(Device::Cpu)?.argmax(dim, keepdim)?.to_device(self.device);
        }
        let ndim = self.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for shape {:?}", dim, self.shape()),
            });
        }
        
        let contiguous = self.contiguous()?;
        let shape = self.shape();
        
        // Calculate output shape
        let mut new_dims: Vec<usize> = shape.to_vec();
        if keepdim {
            new_dims[axis] = 1;
        } else {
            new_dims.remove(axis);
        }
        let new_shape = if new_dims.is_empty() {
            Shape::scalar()
        } else {
            Shape::from(new_dims)
        };
        
        // Calculate strides for iteration
        let pre_axis_size: usize = shape[..axis].iter().product();
        let axis_size = shape[axis];
        let post_axis_size: usize = shape[axis + 1..].iter().product();
        let pre_axis_size = if pre_axis_size == 0 { 1 } else { pre_axis_size };
        let post_axis_size = if post_axis_size == 0 { 1 } else { post_axis_size };
        
        // Argmax returns indices, so we use I64 dtype for output
        let mut result = Self::zeros(new_shape.clone(), DType::I64, self.device);
        
        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = result.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut max_val = f32::NEG_INFINITY;
                        let mut max_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] > max_val {
                                max_val = src[idx];
                                max_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        dst[out_idx] = max_idx;
                    }
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = result.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut max_val = f64::NEG_INFINITY;
                        let mut max_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] > max_val {
                                max_val = src[idx];
                                max_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        dst[out_idx] = max_idx;
                    }
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "argmax",
                    dtype: self.dtype,
                });
            }
        }
        
        // argmax is not differentiable
        result.requires_grad = false;
        Ok(result)
    }

    /// Find the indices of minimum values along a dimension.
    /// 
    /// # Arguments
    /// * `dim` - The dimension to reduce
    /// * `keepdim` - If true, keeps the reduced dimension with size 1
    pub fn argmin(&self, dim: i64, keepdim: bool) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            // No GPU kernel; the CPU code reads storage directly, which is
            // invalid for CUDA memory. No backward, so a host copy is exact.
            return self.detach().to_device(Device::Cpu)?.argmin(dim, keepdim)?.to_device(self.device);
        }
        let ndim = self.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for shape {:?}", dim, self.shape()),
            });
        }
        
        let contiguous = self.contiguous()?;
        let shape = self.shape();
        
        // Calculate output shape
        let mut new_dims: Vec<usize> = shape.to_vec();
        if keepdim {
            new_dims[axis] = 1;
        } else {
            new_dims.remove(axis);
        }
        let new_shape = if new_dims.is_empty() {
            Shape::scalar()
        } else {
            Shape::from(new_dims)
        };
        
        // Calculate strides for iteration
        let pre_axis_size: usize = shape[..axis].iter().product();
        let axis_size = shape[axis];
        let post_axis_size: usize = shape[axis + 1..].iter().product();
        let pre_axis_size = if pre_axis_size == 0 { 1 } else { pre_axis_size };
        let post_axis_size = if post_axis_size == 0 { 1 } else { post_axis_size };
        
        // Argmin returns indices, so we use I64 dtype for output
        let mut result = Self::zeros(new_shape.clone(), DType::I64, self.device);
        
        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = result.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut min_val = f32::INFINITY;
                        let mut min_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] < min_val {
                                min_val = src[idx];
                                min_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        dst[out_idx] = min_idx;
                    }
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = result.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut min_val = f64::INFINITY;
                        let mut min_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] < min_val {
                                min_val = src[idx];
                                min_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        dst[out_idx] = min_idx;
                    }
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "argmin",
                    dtype: self.dtype,
                });
            }
        }
        
        // argmin is not differentiable
        result.requires_grad = false;
        Ok(result)
    }

    /// Find maximum values along a dimension.
    /// 
    /// # Arguments
    /// * `dim` - The dimension to reduce
    /// * `keepdim` - If true, keeps the reduced dimension with size 1
    /// 
    /// # Returns
    /// Tuple of (max_values, indices)
    pub fn max_dim(&self, dim: i64, keepdim: bool) -> Result<(Self, Self)> {
        autograd_ops::require_backward("max_dim", &[self])?;
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            // No GPU kernel; the CPU code reads storage directly, which is
            // invalid for CUDA memory. No backward, so a host copy is exact.
            let (v, i) = self.detach().to_device(Device::Cpu)?.max_dim(dim, keepdim)?;
            return Ok((v.to_device(self.device)?, i.to_device(self.device)?));
        }
        let ndim = self.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for shape {:?}", dim, self.shape()),
            });
        }
        
        let contiguous = self.contiguous()?;
        let shape = self.shape();
        
        // Calculate output shape
        let mut new_dims: Vec<usize> = shape.to_vec();
        if keepdim {
            new_dims[axis] = 1;
        } else {
            new_dims.remove(axis);
        }
        let new_shape = if new_dims.is_empty() {
            Shape::scalar()
        } else {
            Shape::from(new_dims)
        };
        
        // Calculate strides for iteration
        let pre_axis_size: usize = shape[..axis].iter().product();
        let axis_size = shape[axis];
        let post_axis_size: usize = shape[axis + 1..].iter().product();
        let pre_axis_size = if pre_axis_size == 0 { 1 } else { pre_axis_size };
        let post_axis_size = if post_axis_size == 0 { 1 } else { post_axis_size };
        
        let mut values = Self::zeros(new_shape.clone(), self.dtype, self.device);
        let mut indices = Self::zeros(new_shape.clone(), DType::I64, self.device);
        
        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut val_dst = values.storage.write_as::<f32>();
                let mut idx_dst = indices.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut max_val = f32::NEG_INFINITY;
                        let mut max_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] > max_val {
                                max_val = src[idx];
                                max_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        val_dst[out_idx] = max_val;
                        idx_dst[out_idx] = max_idx;
                    }
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut val_dst = values.storage.write_as::<f64>();
                let mut idx_dst = indices.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut max_val = f64::NEG_INFINITY;
                        let mut max_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] > max_val {
                                max_val = src[idx];
                                max_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        val_dst[out_idx] = max_val;
                        idx_dst[out_idx] = max_idx;
                    }
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "max_dim",
                    dtype: self.dtype,
                });
            }
        }
        
        values.requires_grad = self.requires_grad;
        indices.requires_grad = false;
        
        Ok((values, indices))
    }

    /// Find minimum values along a dimension.
    /// 
    /// # Arguments
    /// * `dim` - The dimension to reduce
    /// * `keepdim` - If true, keeps the reduced dimension with size 1
    /// 
    /// # Returns
    /// Tuple of (min_values, indices)
    pub fn min_dim(&self, dim: i64, keepdim: bool) -> Result<(Self, Self)> {
        autograd_ops::require_backward("min_dim", &[self])?;
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            // No GPU kernel; the CPU code reads storage directly, which is
            // invalid for CUDA memory. No backward, so a host copy is exact.
            let (v, i) = self.detach().to_device(Device::Cpu)?.min_dim(dim, keepdim)?;
            return Ok((v.to_device(self.device)?, i.to_device(self.device)?));
        }
        let ndim = self.shape.ndim();
        let axis = if dim < 0 {
            (ndim as i64 + dim) as usize
        } else {
            dim as usize
        };
        
        if axis >= ndim {
            return Err(FerrumError::InvalidShape {
                message: format!("dim {} out of bounds for shape {:?}", dim, self.shape()),
            });
        }
        
        let contiguous = self.contiguous()?;
        let shape = self.shape();
        
        // Calculate output shape
        let mut new_dims: Vec<usize> = shape.to_vec();
        if keepdim {
            new_dims[axis] = 1;
        } else {
            new_dims.remove(axis);
        }
        let new_shape = if new_dims.is_empty() {
            Shape::scalar()
        } else {
            Shape::from(new_dims)
        };
        
        // Calculate strides for iteration
        let pre_axis_size: usize = shape[..axis].iter().product();
        let axis_size = shape[axis];
        let post_axis_size: usize = shape[axis + 1..].iter().product();
        let pre_axis_size = if pre_axis_size == 0 { 1 } else { pre_axis_size };
        let post_axis_size = if post_axis_size == 0 { 1 } else { post_axis_size };
        
        let mut values = Self::zeros(new_shape.clone(), self.dtype, self.device);
        let mut indices = Self::zeros(new_shape.clone(), DType::I64, self.device);
        
        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut val_dst = values.storage.write_as::<f32>();
                let mut idx_dst = indices.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut min_val = f32::INFINITY;
                        let mut min_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] < min_val {
                                min_val = src[idx];
                                min_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        val_dst[out_idx] = min_val;
                        idx_dst[out_idx] = min_idx;
                    }
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut val_dst = values.storage.write_as::<f64>();
                let mut idx_dst = indices.storage.write_as::<i64>();
                
                for pre in 0..pre_axis_size {
                    for post in 0..post_axis_size {
                        let mut min_val = f64::INFINITY;
                        let mut min_idx = 0i64;
                        for a in 0..axis_size {
                            let idx = pre * axis_size * post_axis_size + a * post_axis_size + post;
                            if src[idx] < min_val {
                                min_val = src[idx];
                                min_idx = a as i64;
                            }
                        }
                        let out_idx = pre * post_axis_size + post;
                        val_dst[out_idx] = min_val;
                        idx_dst[out_idx] = min_idx;
                    }
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "min_dim",
                    dtype: self.dtype,
                });
            }
        }
        
        values.requires_grad = self.requires_grad;
        indices.requires_grad = false;
        
        Ok((values, indices))
    }

    /// Element-wise power with automatic differentiation.
    pub fn pow(&self, exponent: f64) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let result = self.cuda_scalar(exponent, crate::gpu::GpuScalarOp::Pow)?;
            let mut result = result;
            result.requires_grad = self.requires_grad;
            if self.requires_grad && autograd_ops::is_autograd_enabled() {
                autograd_ops::record_operation(
                    Box::new(autograd_ops::PowBackward { exponent }),
                    &[self],
                    result.tensor_id,
                    vec![self.clone()],
                );
            }
            return Ok(result);
        }

        let mut result = Self::zeros(self.shape.clone(), self.dtype, self.device);
        let contiguous = self.contiguous()?;

        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = result.storage.write_as::<f32>();
                let exp = exponent as f32;
                for (d, a) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = a.powf(exp);
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = result.storage.write_as::<f64>();
                for (d, a) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = a.powf(exponent);
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "pow",
                    dtype: self.dtype,
                });
            }
        }

        result.requires_grad = self.requires_grad;
        
        // Record operation for autograd
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::PowBackward { exponent }),
                &[self],
                result.tensor_id,
                vec![self.clone()],
            );
        }
        
        Ok(result)
    }

    /// Square root.
    pub fn sqrt(&self) -> Result<Self> {
        self.pow(0.5)
    }

    /// Exponential with automatic differentiation.
    pub fn exp(&self) -> Result<Self> {
        let result = self.unary_op("exp", f32::exp, f64::exp)?;
        
        // Record operation for autograd - save result for backward
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::ExpBackward),
                &[self],
                result.tensor_id,
                vec![result.clone()], // Save exp(x) for backward
            );
        }
        
        Ok(result)
    }

    /// Natural logarithm with automatic differentiation.
    pub fn log(&self) -> Result<Self> {
        let result = self.unary_op("log", f32::ln, f64::ln)?;
        
        // Record operation for autograd - save input for backward
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::LogBackward),
                &[self],
                result.tensor_id,
                vec![self.clone()],
            );
        }
        
        Ok(result)
    }

    /// Generic unary operation.
    fn unary_op<F32Op, F64Op>(
        &self,
        op_name: &'static str,
        f32_op: F32Op,
        f64_op: F64Op,
    ) -> Result<Self>
    where
        F32Op: Fn(f32) -> f32,
        F64Op: Fn(f64) -> f64,
    {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let mut result = self.cuda_unary(op_name)?;
            result.requires_grad = self.requires_grad;
            return Ok(result);
        }

        let mut result = Self::zeros(self.shape.clone(), self.dtype, self.device);
        let contiguous = self.contiguous()?;

        match self.dtype {
            DType::F32 => {
                let src = contiguous.storage.read_as::<f32>();
                let mut dst = result.storage.write_as::<f32>();
                for (d, a) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = f32_op(*a);
                }
            }
            DType::F64 => {
                let src = contiguous.storage.read_as::<f64>();
                let mut dst = result.storage.write_as::<f64>();
                for (d, a) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
                    *d = f64_op(*a);
                }
            }
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: op_name,
                    dtype: self.dtype,
                });
            }
        }

        result.requires_grad = self.requires_grad;
        Ok(result)
    }

    /// ReLU activation with automatic differentiation.
    pub fn relu(&self) -> Result<Self> {
        let result = self.unary_op("relu", |x| x.max(0.0), |x| x.max(0.0))?;
        
        // Record operation for autograd - save input for backward mask
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::ReLUBackward),
                &[self],
                result.tensor_id,
                vec![self.clone()],
            );
        }
        
        Ok(result)
    }

    /// Sigmoid activation with automatic differentiation.
    pub fn sigmoid(&self) -> Result<Self> {
        let result = self.unary_op(
            "sigmoid",
            |x| 1.0 / (1.0 + (-x).exp()),
            |x| 1.0 / (1.0 + (-x).exp()),
        )?;
        
        // Record operation for autograd - save sigmoid output for backward
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::SigmoidBackward),
                &[self],
                result.tensor_id,
                vec![result.clone()], // Save sigmoid(x) for backward
            );
        }
        
        Ok(result)
    }

    /// Tanh activation with automatic differentiation.
    pub fn tanh(&self) -> Result<Self> {
        let result = self.unary_op("tanh", f32::tanh, f64::tanh)?;
        
        // Record operation for autograd - save tanh output for backward
        if self.requires_grad && autograd_ops::is_autograd_enabled() {
            autograd_ops::record_operation(
                Box::new(autograd_ops::TanhBackward),
                &[self],
                result.tensor_id,
                vec![result.clone()], // Save tanh(x) for backward
            );
        }
        
        Ok(result)
    }

    // ========================================================================
    // MATRIX OPERATIONS
    // ========================================================================

    /// Matrix multiplication with automatic differentiation, following
    /// `torch.matmul`:
    ///
    /// - 1-D operands are promoted to matrices (`[k]` to `[1, k]` on the left,
    ///   `[k, 1]` on the right) and the added dimension is removed afterwards.
    /// - Operands with more than 2 dimensions are stacks of matrices; their
    ///   leading (batch) dimensions broadcast against each other, so
    ///   `[b, m, k] @ [k, n]` and `[b, 1, m, k] @ [h, k, n]` both work.
    pub fn matmul(&self, other: &Tensor) -> Result<Self> {
        if self.device != other.device {
            return Err(FerrumError::DeviceMismatch {
                operation: "matmul",
                device1: self.device,
                device2: other.device,
            });
        }
        if self.dtype != other.dtype {
            return Err(FerrumError::DTypeMismatch {
                operation: "matmul",
                expected: self.dtype,
                actual: other.dtype,
            });
        }
        if self.ndim() == 0 || other.ndim() == 0 {
            return Err(FerrumError::shape_mismatch(
                "matmul",
                "operands with at least 1 dimension",
                format!("{:?} and {:?}", self.shape(), other.shape()),
            ));
        }

        let a = if self.ndim() == 1 { self.unsqueeze(0)? } else { self.clone() };
        let b = if other.ndim() == 1 { other.unsqueeze(-1)? } else { other.clone() };
        let mut result = a.matmul_nd(&b)?;
        if other.ndim() == 1 {
            result = result.squeeze(Some(-1))?;
        }
        if self.ndim() == 1 {
            // The row dimension added to `self`: last if `other`'s column
            // dimension was already removed, else second to last.
            result = result.squeeze(Some(if other.ndim() == 1 { -1 } else { -2 }))?;
        }
        Ok(result)
    }

    /// Batched matmul of operands with at least 2 dimensions each, recorded
    /// on the tape as one op.
    fn matmul_nd(&self, other: &Tensor) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let result = if self.device.is_cuda() {
            if self.ndim() == 2 && other.ndim() == 2 {
                self.cuda_matmul(other)?
            } else {
                self.cuda_matmul_batched(other)?
            }
        } else {
            self.matmul_cpu(other)?
        };
        #[cfg(not(feature = "cuda"))]
        let result = self.matmul_cpu(other)?;

        if (self.requires_grad || other.requires_grad) && autograd_ops::is_autograd_enabled() {
            let result = result.into_op_output();
            autograd_ops::record_operation(
                Box::new(autograd_ops::MatMulBackward),
                &[self, other],
                result.tensor_id,
                vec![self.clone(), other.clone()],
            );
            return Ok(result);
        }
        Ok(result)
    }

    /// `[..., m, k] @ [..., k, n]` on the CPU, with broadcast batch dimensions.
    ///
    /// Operands are read through their own strides (no contiguous copy), so
    /// transposed views such as `k.transpose(-1, -2)` cost nothing extra.
    fn matmul_cpu(&self, other: &Tensor) -> Result<Self> {
        let (a_shape, b_shape) = (self.shape(), other.shape());
        let (a_nd, b_nd) = (a_shape.len(), b_shape.len());
        let (m, k) = (a_shape[a_nd - 2], a_shape[a_nd - 1]);
        let (k2, n) = (b_shape[b_nd - 2], b_shape[b_nd - 1]);
        if k != k2 {
            return Err(FerrumError::shape_mismatch(
                "matmul",
                format!("[..., {m}, K] @ [..., K, {n}]"),
                format!("{a_shape:?} @ {b_shape:?}"),
            ));
        }
        let batch = broadcast_batch_shape(&a_shape[..a_nd - 2], &b_shape[..b_nd - 2]).ok_or_else(|| {
            FerrumError::shape_mismatch(
                "matmul",
                "broadcastable batch dimensions",
                format!("{a_shape:?} @ {b_shape:?}"),
            )
        })?;
        let a_offsets = self.batch_offsets(&batch);
        let b_offsets = other.batch_offsets(&batch);

        let mut out_shape = batch;
        out_shape.extend([m, n]);
        // SAFETY: batched_gemm overwrites the whole output (gemm with
        // read_dst = false, or a fill when k = 0) and never reads it first.
        let mut result = unsafe { Self::uninit(out_shape, self.dtype, self.device) };

        fn run<T: crate::matmul_kernel::GemmScalar + bytemuck::Pod>(
            a: &Tensor,
            b: &Tensor,
            c: &Tensor,
            (m, k, n): (usize, usize, usize),
            (a_offsets, b_offsets): (&[usize], &[usize]),
        ) {
            use crate::matmul_kernel::{batched_gemm, Operand};
            let a_data = a.storage.read_as::<T>();
            let b_data = b.storage.read_as::<T>();
            let mut c_data = c.storage.write_as::<T>();
            let (ar, ac) = (a.strides[a.ndim() - 2], a.strides[a.ndim() - 1]);
            let (br, bc) = (b.strides[b.ndim() - 2], b.strides[b.ndim() - 1]);
            batched_gemm(
                m,
                k,
                n,
                &Operand { data: &a_data, offsets: a_offsets, row_stride: ar, col_stride: ac },
                &Operand { data: &b_data, offsets: b_offsets, row_stride: br, col_stride: bc },
                &mut c_data,
            );
        }

        let dims = (m, k, n);
        let offsets = (a_offsets.as_slice(), b_offsets.as_slice());
        match self.dtype {
            DType::F32 => run::<f32>(self, other, &result, dims, offsets),
            DType::F64 => run::<f64>(self, other, &result, dims, offsets),
            _ => {
                return Err(FerrumError::UnsupportedDType {
                    operation: "matmul",
                    dtype: self.dtype,
                });
            }
        }
        result.requires_grad = self.requires_grad || other.requires_grad;
        Ok(result)
    }

    /// Element offset of each matrix of this operand, for every matrix of the
    /// broadcast batch `out` (row-major order). Broadcast dimensions repeat
    /// the same matrix.
    fn batch_offsets(&self, out: &[usize]) -> Vec<usize> {
        let own = &self.shape()[..self.ndim() - 2];
        let strides = &self.strides[..self.ndim() - 2];
        let lead = out.len() - own.len();
        let total: usize = out.iter().product();
        let mut offsets = Vec::with_capacity(total);
        let mut coord = vec![0usize; out.len()];
        for _ in 0..total {
            let mut off = self.offset;
            for (d, (&size, &stride)) in own.iter().zip(strides).enumerate() {
                if size != 1 {
                    off += coord[lead + d] * stride;
                }
            }
            offsets.push(off);
            for d in (0..out.len()).rev() {
                coord[d] += 1;
                if coord[d] < out[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        offsets
    }

    /// `[..., m, k] @ [..., k, n]` on the GPU, with broadcast batch
    /// dimensions: each operand is expanded to the full batch and made
    /// contiguous, then all matrices are one strided-batched GEMM. When `other` is 2-D
    /// the whole batch is a single `[batch·m, k] @ [k, n]` GEMM.
    #[cfg(feature = "cuda")]
    fn cuda_matmul_batched(&self, other: &Tensor) -> Result<Self> {
        self.cuda_f32_only("matmul")?;
        let backend = Self::gpu_backend("matmul")?;
        let (a_shape, b_shape) = (self.shape(), other.shape());
        let (a_nd, b_nd) = (a_shape.len(), b_shape.len());
        let (m, k) = (a_shape[a_nd - 2], a_shape[a_nd - 1]);
        let (k2, n) = (b_shape[b_nd - 2], b_shape[b_nd - 1]);
        if k != k2 {
            return Err(FerrumError::shape_mismatch(
                "matmul",
                format!("[..., {m}, K] @ [..., K, {n}]"),
                format!("{a_shape:?} @ {b_shape:?}"),
            ));
        }
        let batch = broadcast_batch_shape(&a_shape[..a_nd - 2], &b_shape[..b_nd - 2]).ok_or_else(|| {
            FerrumError::shape_mismatch(
                "matmul",
                "broadcastable batch dimensions",
                format!("{a_shape:?} @ {b_shape:?}"),
            )
        })?;
        let nb: usize = batch.iter().product();
        let mut out_shape = batch.clone();
        out_shape.extend([m, n]);
        if nb == 0 || m == 0 || n == 0 || k == 0 {
            return Ok(Self::zeros(out_shape, self.dtype, self.device));
        }
        if let Some(mut result) = self.cuda_matmul_strided(other, &batch, m, k, n)? {
            result.requires_grad = self.requires_grad || other.requires_grad;
            return Ok(result);
        }
        let err = |e: String| FerrumError::InternalError { message: format!("CUDA matmul failed: {e}") };
        // Detached: these copies are inputs to the GEMMs only; the caller
        // records one MatMulBackward on the original operands.
        let mut a_full = batch.clone();
        a_full.extend([m, k]);
        let a = self.detach().expand(a_full)?.contiguous()?;
        let mut result = Self::cuda_output(out_shape, self.dtype, self.device)?;
        result.requires_grad = self.requires_grad || other.requires_grad;
        if b_nd == 2 {
            let b = other.detach().contiguous()?;
            backend
                .matmul_f32(a.cuda_elem_ptr(), b.cuda_elem_ptr(), result.cuda_elem_ptr(), nb * m, k, n)
                .map_err(err)?;
            return Ok(result);
        }
        let mut b_full = batch;
        b_full.extend([k, n]);
        let b = other.detach().expand(b_full)?.contiguous()?;
        // One strided-batched GEMM for all `nb` matrices (it used to be one
        // cuBLAS call per matrix: 160 per sample per step in train_shakespeare).
        backend
            .matmul_batched_f32(a.cuda_elem_ptr(), b.cuda_elem_ptr(), result.cuda_elem_ptr(), nb, m, k, n)
            .map_err(err)?;
        Ok(result)
    }

    /// `[..., m, k] @ [..., k, n]` on the GPU reading both operands where
    /// they are, without a contiguous copy: each operand's last two
    /// dimensions must be a row-major matrix or the transpose of one
    /// ([`gemm_matrix_layout`]), and the batch dimensions (broadcast to
    /// `batch`) must coalesce, jointly for A, B and the output, to at most
    /// two. `None` when that does not hold or the backend lacks
    /// `gemm_strided_f32`; the caller then copies as before. `m`, `k` and
    /// `n` are nonzero.
    ///
    /// Calls: no batch dimension left, one GEMM; one batch dimension, one
    /// strided-batched GEMM, or one GEMM of `nb·m` rows when B is the same
    /// matrix throughout and A's rows run on with one stride; two (as for
    /// a `[B,H,T,D]` view of a `[B,T,H,D]` buffer), one strided-batched
    /// GEMM per index of the smaller dimension.
    #[cfg(feature = "cuda")]
    fn cuda_matmul_strided(&self, other: &Tensor, batch: &[usize], m: usize, k: usize, n: usize) -> Result<Option<Self>> {
        use crate::gpu::GemmOperand;
        let backend = Self::gpu_backend("matmul")?;
        if !backend.supports_gemm_strided() || self.dtype != DType::F32 {
            return Ok(None);
        }
        let (and, bnd) = (self.ndim(), other.ndim());
        let Some((ta, lda)) = gemm_matrix_layout(m, k, self.strides[and - 2], self.strides[and - 1]) else {
            return Ok(None);
        };
        let Some((tb, ldb)) = gemm_matrix_layout(k, n, other.strides[bnd - 2], other.strides[bnd - 1]) else {
            return Ok(None);
        };
        // Element stride of each operand along every dimension of `batch`
        // (0 where it broadcasts), and of the contiguous output.
        let batch_strides = |t: &Tensor| -> Vec<usize> {
            let own = &t.shape()[..t.ndim() - 2];
            let st = &t.strides[..t.ndim() - 2];
            let lead = batch.len() - own.len();
            (0..batch.len()).map(|i| if i < lead || own[i - lead] == 1 { 0 } else { st[i - lead] }).collect()
        };
        let (sa, sb) = (batch_strides(self), batch_strides(other));
        let mut sc = vec![0usize; batch.len()];
        let mut acc = m * n;
        for i in (0..batch.len()).rev() {
            sc[i] = acc;
            acc *= batch[i];
        }
        // Coalesce: drop size-1 dimensions, merge a dimension into the one
        // outside it when all three operands step through both as one.
        let mut dims: Vec<[usize; 4]> = Vec::new(); // [size, stride a, stride b, stride c]
        for i in 0..batch.len() {
            let d = batch[i];
            if d == 1 {
                continue;
            }
            if let Some(p) = dims.last_mut() {
                if p[1] == sa[i] * d && p[2] == sb[i] * d && p[3] == sc[i] * d {
                    *p = [p[0] * d, sa[i], sb[i], sc[i]];
                    continue;
                }
            }
            dims.push([d, sa[i], sb[i], sc[i]]);
        }
        if dims.len() > 2 {
            return Ok(None);
        }

        let mut out_shape = batch.to_vec();
        out_shape.extend([m, n]);
        let result = Self::cuda_output(out_shape, self.dtype, self.device)?;
        let (pa, pb, pc) = (self.cuda_elem_ptr(), other.cuda_elem_ptr(), result.cuda_elem_ptr());
        let opa = |ptr: u64, batch_stride: usize| GemmOperand { ptr, trans: ta, ld: lda, batch_stride };
        let opb = |ptr: u64, batch_stride: usize| GemmOperand { ptr, trans: tb, ld: ldb, batch_stride };
        let at = |base: u64, i: usize, stride: usize| base + (i * stride * 4) as u64;
        let r = match dims.as_slice() {
            [] => backend.gemm_strided_f32(opa(pa, 0), opb(pb, 0), pc, 0, 1, m, k, n),
            [[nb, s_a, 0, _]] if !ta && *s_a == m * lda => {
                backend.gemm_strided_f32(opa(pa, 0), opb(pb, 0), pc, 0, 1, nb * m, k, n)
            }
            [[nb, s_a, s_b, s_c]] => backend.gemm_strided_f32(opa(pa, *s_a), opb(pb, *s_b), pc, *s_c, *nb, m, k, n),
            [outer, inner] => {
                let (lp, bt) = if outer[0] <= inner[0] { (outer, inner) } else { (inner, outer) };
                (0..lp[0]).try_for_each(|i| {
                    backend.gemm_strided_f32(
                        opa(at(pa, i, lp[1]), bt[1]),
                        opb(at(pb, i, lp[2]), bt[2]),
                        at(pc, i, lp[3]),
                        bt[3],
                        bt[0],
                        m,
                        k,
                        n,
                    )
                })
            }
            _ => unreachable!("at most two batch dimensions after the check above"),
        };
        r.map_err(|e| FerrumError::InternalError { message: format!("CUDA matmul failed: {e}") })?;
        Ok(Some(result))
    }

    /// 2-D matmul on the GPU backend.
    #[cfg(feature = "cuda")]
    fn cuda_matmul(&self, other: &Tensor) -> Result<Self> {
        let (m, k) = (self.shape()[0], self.shape()[1]);
        let (k2, n) = (other.shape()[0], other.shape()[1]);
        if k != k2 {
            return Err(FerrumError::shape_mismatch(
                "matmul",
                format!("[{m}, K] @ [K, {n}]"),
                format!("[{m}, {k}] @ [{k2}, {n}]"),
            ));
        }
        let mut result = self.cuda_matmul_2d(other, m, k, n)?;
        result.requires_grad = self.requires_grad || other.requires_grad;
        Ok(result)
    }
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/// How cuBLAS can read a `rows×cols` matrix with row stride `sr` and column
/// stride `sc` in place: `(false, ld)` for a row-major matrix (`sc == 1`,
/// row stride `ld >= cols`, e.g. a column slice), `(true, ld)` for the
/// transpose of a row-major `cols×rows` one (`sr == 1`, `ld = sc >= rows`,
/// e.g. `x.transpose(-1, -2)`), `None` otherwise (broadcast or overlapping
/// rows, other strides). The stride of a size-1 dimension is never used, so
/// it is not checked. See `GemmOperand` in `gpu.rs`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn gemm_matrix_layout(rows: usize, cols: usize, sr: usize, sc: usize) -> Option<(bool, usize)> {
    if cols == 1 || sc == 1 {
        let ld = if rows == 1 { cols.max(1) } else { sr };
        if ld >= cols.max(1) {
            return Some((false, ld));
        }
    }
    if rows == 1 || sr == 1 {
        let ld = if cols == 1 { rows.max(1) } else { sc };
        if ld >= rows.max(1) {
            return Some((true, ld));
        }
    }
    None
}

/// Broadcast two batch shapes (the dimensions before the last two of a
/// matmul operand) by NumPy rules; `None` if they are incompatible.
fn broadcast_batch_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let nd = a.len().max(b.len());
    (0..nd)
        .map(|i| {
            let da = if i + a.len() >= nd { a[i + a.len() - nd] } else { 1 };
            let db = if i + b.len() >= nd { b[i + b.len() - nd] } else { 1 };
            match (da, db) {
                _ if da == db => Some(da),
                (1, _) => Some(db),
                (_, 1) => Some(da),
                _ => None,
            }
        })
        .collect()
}

/// Output elements below which an elementwise op stays on one thread.
const ELEMENTWISE_PARALLEL: usize = 1 << 15;
/// Output elements per task when an elementwise op is split across threads.
const ELEMENTWISE_CHUNK: usize = 1 << 12;

/// Merge adjacent dimensions that are laid out back to back for both
/// operands (the output is always row-major), dropping size-1 dimensions.
/// Equal shapes collapse to one dimension; the innermost dimension is last.
fn coalesce_broadcast(
    shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) -> (SmallVec<[usize; 6]>, SmallVec<[usize; 6]>, SmallVec<[usize; 6]>) {
    let (mut dims, mut sa, mut sb) = (SmallVec::new(), SmallVec::new(), SmallVec::<[usize; 6]>::new());
    for i in 0..shape.len() {
        let n = shape[i];
        if n == 1 {
            continue;
        }
        if let Some(k) = dims.len().checked_sub(1) {
            if sa[k] == a_strides[i] * n && sb[k] == b_strides[i] * n {
                dims[k] *= n;
                sa[k] = a_strides[i];
                sb[k] = b_strides[i];
                continue;
            }
        }
        dims.push(n);
        sa.push(a_strides[i]);
        sb.push(b_strides[i]);
    }
    if dims.is_empty() {
        dims.push(1);
        sa.push(0);
        sb.push(0);
    }
    (dims, sa, sb)
}

/// Broadcast binary operation helper: `result[i] = op(a[ia], b[ib])` with
/// `ia`, `ib` given by the (broadcast) strides. Each element is computed
/// exactly once by the same `op`, so the order of work (rows, threads) does
/// not change any result bit.
fn broadcast_binary_op<T: Copy + Send + Sync, F: Fn(T, T) -> T + Sync>(
    a: &[T],
    b: &[T],
    result: &mut [T],
    shape: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
    op: &F,
) {
    use rayon::prelude::*;

    if result.is_empty() {
        return;
    }
    let (dims, sa, sb) = coalesce_broadcast(shape, a_strides, b_strides);
    let last = dims.len() - 1;
    let (inner, ia, ib) = (dims[last], sa[last], sb[last]);
    let outer = &dims[..last];

    // Columns `j0 .. j0 + out.len()` of row `r` (a row is one run of the
    // innermost dimension).
    let row = |r: usize, j0: usize, out: &mut [T]| {
        let (mut oa, mut ob, mut rem) = (0, 0, r);
        for d in (0..outer.len()).rev() {
            let c = rem % outer[d];
            rem /= outer[d];
            oa += c * sa[d];
            ob += c * sb[d];
        }
        let n = out.len();
        match (ia, ib) {
            (1, 1) => {
                let (xa, xb) = (&a[oa + j0..oa + j0 + n], &b[ob + j0..ob + j0 + n]);
                for ((o, &x), &y) in out.iter_mut().zip(xa).zip(xb) {
                    *o = op(x, y);
                }
            }
            (1, 0) => {
                let y = b[ob];
                for (o, &x) in out.iter_mut().zip(&a[oa + j0..oa + j0 + n]) {
                    *o = op(x, y);
                }
            }
            (0, 1) => {
                let x = a[oa];
                for (o, &y) in out.iter_mut().zip(&b[ob + j0..ob + j0 + n]) {
                    *o = op(x, y);
                }
            }
            _ => {
                for (j, o) in (j0..j0 + n).zip(out.iter_mut()) {
                    *o = op(a[oa + j * ia], b[ob + j * ib]);
                }
            }
        }
    };

    if result.len() < ELEMENTWISE_PARALLEL || rayon::current_num_threads() < 2 {
        for (r, out) in result.chunks_mut(inner).enumerate() {
            row(r, 0, out);
        }
    } else if inner >= ELEMENTWISE_CHUNK {
        result.par_chunks_mut(inner).enumerate().for_each(|(r, out)| {
            out.par_chunks_mut(ELEMENTWISE_CHUNK)
                .enumerate()
                .for_each(|(c, part)| row(r, c * ELEMENTWISE_CHUNK, part));
        });
    } else {
        result
            .par_chunks_mut(inner)
            .with_min_len(ELEMENTWISE_CHUNK / inner)
            .enumerate()
            .for_each(|(r, out)| row(r, 0, out));
    }
}

// ============================================================================
// DISPLAY IMPLEMENTATIONS
// ============================================================================

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .field("requires_grad", &self.requires_grad)
            .field("contiguous", &self.is_contiguous())
            .finish()
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(")?;

        // Print shape and dtype
        write!(f, "shape={}, dtype={}", self.shape, self.dtype)?;

        // Print first few values if small
        if self.numel() <= 10 {
            write!(f, ", data=[")?;
            let contiguous = self.contiguous().map_err(|_| fmt::Error)?;
            match self.dtype {
                DType::F32 => {
                    let data = contiguous.storage.read_as::<f32>();
                    for (i, &v) in data.as_slice().iter().take(10).enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{:.4}", v)?;
                    }
                }
                DType::F64 => {
                    let data = contiguous.storage.read_as::<f64>();
                    for (i, &v) in data.as_slice().iter().take(10).enumerate() {
                        if i > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{:.4}", v)?;
                    }
                }
                _ => {
                    write!(f, "...")?;
                }
            }
            write!(f, "]")?;
        }

        write!(f, ")")
    }
}

// ============================================================================
// TESTS
// ============================================================================

mod nn_ops;
mod optim_ops;

#[cfg(test)]
mod tests {

    #[test]
    fn gemm_matrix_layout_reads_row_major_and_transposed_views() {
        use super::gemm_matrix_layout as g;
        // Contiguous [3,5]: row-major, ld 5.
        assert_eq!(g(3, 5, 5, 1), Some((false, 5)));
        // Columns 1..4 of a [3,8] buffer: ld 8 > cols.
        assert_eq!(g(3, 3, 8, 1), Some((false, 8)));
        // t() of a contiguous [5,3]: shape [3,5], strides {1,3}.
        assert_eq!(g(3, 5, 1, 3), Some((true, 3)));
        // t() of a column slice of [5,8]: strides {1,8}, ld 8 >= rows 3.
        assert_eq!(g(3, 5, 1, 8), Some((true, 8)));
        // Size-1 dimensions: their stride is ignored.
        assert_eq!(g(1, 4, 99, 1), Some((false, 4)));
        assert_eq!(g(1, 4, 0, 7), Some((true, 7)));
        assert_eq!(g(4, 1, 3, 0), Some((false, 3)));
        assert_eq!(g(1, 1, 0, 0), Some((false, 1)));
        // Broadcast rows, overlapping rows, two non-unit strides: no.
        assert_eq!(g(4, 3, 0, 1), None);
        assert_eq!(g(4, 3, 2, 1), None);
        assert_eq!(g(4, 3, 6, 2), None);
        assert_eq!(g(4, 1, 0, 5), None);
    }
    use super::*;

    #[test]
    fn test_zeros() {
        let t = Tensor::zeros([2, 3], DType::F32, Device::Cpu);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.numel(), 6);
        assert!(t.is_contiguous());
    }

    #[test]
    fn test_ones() {
        let t = Tensor::ones([2, 3], DType::F32, Device::Cpu);
        let data = t.to_vec::<f32>().unwrap();
        assert!(data.iter().all(|&x| x == 1.0));
    }

    #[test]
    fn test_from_slice() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = Tensor::from_slice(&data, [2, 3], Device::Cpu).unwrap();
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.to_vec::<f32>().unwrap(), data);
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::arange(0.0, 12.0, 1.0, DType::F32, Device::Cpu);
        let reshaped = t.reshape([3, 4]).unwrap();
        assert_eq!(reshaped.shape(), &[3, 4]);
        assert_eq!(reshaped.storage_ref_count(), 2); // Shared storage
    }

    #[test]
    fn test_transpose() {
        let t =
            Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], Device::Cpu).unwrap();
        let transposed = t.t().unwrap();
        assert_eq!(transposed.shape(), &[3, 2]);

        // After transpose, data should be reordered when made contiguous
        let contiguous = transposed.contiguous().unwrap();
        let data = contiguous.to_vec::<f32>().unwrap();
        assert_eq!(data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_add() {
        let a = Tensor::ones([2, 3], DType::F32, Device::Cpu);
        let b = Tensor::ones([2, 3], DType::F32, Device::Cpu);
        let c = a.add(&b).unwrap();
        let data = c.to_vec::<f32>().unwrap();
        assert!(data.iter().all(|&x| x == 2.0));
    }

    #[test]
    fn test_broadcast_add() {
        let a = Tensor::ones([2, 3], DType::F32, Device::Cpu);
        let b = Tensor::full([3], 2.0, DType::F32, Device::Cpu);
        let c = a.add(&b).unwrap();
        assert_eq!(c.shape(), &[2, 3]);
        let data = c.to_vec::<f32>().unwrap();
        assert!(data.iter().all(|&x| x == 3.0));
    }

    /// The row/thread-split elementwise kernel gives bit for bit what the
    /// one-element-at-a-time definition gives, for every broadcast pattern.
    #[test]
    fn test_broadcast_matches_elementwise_definition() {
        fn reference(a: &[f32], b: &[f32], shape: &[usize], sa: &[usize], sb: &[usize]) -> Vec<f32> {
            let n: usize = shape.iter().product();
            (0..n)
                .map(|mut i| {
                    let (mut ia, mut ib) = (0, 0);
                    for d in (0..shape.len()).rev() {
                        let c = i % shape[d];
                        i /= shape[d];
                        ia += c * sa[d];
                        ib += c * sb[d];
                    }
                    a[ia] * b[ib] - a[ia] / 3.0
                })
                .collect()
        }
        let cases: &[(&[usize], &[usize])] = &[
            (&[2, 3], &[2, 3]),
            (&[2, 3], &[3]),
            (&[3, 1], &[1, 4]),
            (&[4, 1, 5], &[1, 3, 1]),
            (&[], &[]),
            (&[], &[2, 2]),
            (&[1], &[7]),
            (&[16, 128, 128], &[16, 128, 128]), // one long row, threaded
            (&[16, 128, 344], &[344]),          // many rows, threaded
            (&[64, 300, 1], &[64, 1, 3]),       // short rows, threaded
            (&[4, 9000], &[4, 1]),              // long broadcast rows, threaded
        ];
        for &(sa_dims, sb_dims) in cases {
            let (sa, sb) = (Shape::from(sa_dims.to_vec()), Shape::from(sb_dims.to_vec()));
            let out = Shape::broadcast(&sa, &sb).unwrap();
            let fill = |n: usize, k: f32| (0..n).map(|i| ((i as f32) * 0.37 + k).sin()).collect::<Vec<_>>();
            let a = fill(sa.numel(), 0.1);
            let b = fill(sb.numel(), 1.3);
            let (ast, bst) = (sa.broadcast_strides(&out).unwrap(), sb.broadcast_strides(&out).unwrap());
            let mut got = vec![0.0f32; out.numel()];
            let op = |x: f32, y: f32| x * y - x / 3.0;
            broadcast_binary_op(&a, &b, &mut got, out.dims(), &ast, &bst, &op);
            let want = reference(&a, &b, out.dims(), &ast, &bst);
            assert!(
                got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                "{sa_dims:?} op {sb_dims:?}"
            );
        }
    }

    /// `contiguous` of permuted, narrowed (offset) and expanded views gathers
    /// the same elements as indexing the source by hand.
    #[test]
    fn test_contiguous_of_views_matches_indexing() {
        let (n0, n1, n2) = (6, 70, 130); // 54600 elements: threaded path
        let data: Vec<f32> = (0..n0 * n1 * n2).map(|i| i as f32).collect();
        let t = Tensor::from_slice(&data, vec![n0, n1, n2], Device::Cpu).unwrap();
        let at = |i: usize, j: usize, k: usize| data[(i * n1 + j) * n2 + k];

        let p = t.permute(&[2, 0, 1]).unwrap().contiguous().unwrap().to_vec::<f32>().unwrap();
        let want: Vec<f32> = (0..n2)
            .flat_map(|k| (0..n0).flat_map(move |i| (0..n1).map(move |j| (i, j, k))))
            .map(|(i, j, k)| at(i, j, k))
            .collect();
        assert_eq!(p, want);

        let v = t.narrow(1, 5, 40).unwrap().narrow(2, 3, 100).unwrap();
        let got = v.contiguous().unwrap().to_vec::<f32>().unwrap();
        let want: Vec<f32> = (0..n0)
            .flat_map(|i| (5..45).flat_map(move |j| (3..103).map(move |k| (i, j, k))))
            .map(|(i, j, k)| at(i, j, k))
            .collect();
        assert_eq!(got, want);

        let row = Tensor::from_slice(&data[..n2], vec![1, n2], Device::Cpu).unwrap();
        let e = row.expand([300, n2]).unwrap().contiguous().unwrap().to_vec::<f32>().unwrap();
        assert!(e.chunks(n2).all(|r| r == &data[..n2]));
    }

    #[test]
    fn test_matmul() {
        let a = Tensor::ones([2, 3], DType::F32, Device::Cpu);
        let b = Tensor::ones([3, 4], DType::F32, Device::Cpu);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 4]);
        let data = c.to_vec::<f32>().unwrap();
        assert!(data.iter().all(|&x| x == 3.0)); // Each element is sum of 3 ones
    }

    #[test]
    fn test_sum_mean() {
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4], Device::Cpu).unwrap();

        let sum = t.sum().unwrap();
        assert_eq!(sum.item().unwrap(), 10.0);

        let mean = t.mean().unwrap();
        assert_eq!(mean.item().unwrap(), 2.5);
    }

    #[test]
    fn test_requires_grad() {
        let mut t = Tensor::randn([2, 3], DType::F32, Device::Cpu);
        assert!(!t.requires_grad());

        t.set_requires_grad(true);
        assert!(t.requires_grad());
        assert!(t.grad().is_none());
    }

    #[test]
    fn test_activations() {
        let t = Tensor::from_slice(&[-1.0f32, 0.0, 1.0, 2.0], [4], Device::Cpu).unwrap();

        let relu = t.relu().unwrap();
        let relu_data = relu.to_vec::<f32>().unwrap();
        assert_eq!(relu_data, vec![0.0, 0.0, 1.0, 2.0]);

        let sigmoid = Tensor::zeros([1], DType::F32, Device::Cpu)
            .sigmoid()
            .unwrap();
        let sigmoid_val = sigmoid.item().unwrap();
        assert!((sigmoid_val - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_squeeze_unsqueeze() {
        let t = Tensor::randn([2, 3], DType::F32, Device::Cpu);

        let unsqueezed = t.unsqueeze(0).unwrap();
        assert_eq!(unsqueezed.shape(), &[1, 2, 3]);

        let squeezed = unsqueezed.squeeze(Some(0)).unwrap();
        assert_eq!(squeezed.shape(), &[2, 3]);
    }

    #[test]
    fn test_sum_dim() {
        // Test sum along dimension 0
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], Device::Cpu).unwrap();
        
        let sum0 = t.sum_dim(0, false).unwrap();
        assert_eq!(sum0.shape(), &[3]);
        let data = sum0.to_vec::<f32>().unwrap();
        assert_eq!(data, vec![5.0, 7.0, 9.0]); // [1+4, 2+5, 3+6]
        
        let sum0_keepdim = t.sum_dim(0, true).unwrap();
        assert_eq!(sum0_keepdim.shape(), &[1, 3]);
        
        // Test sum along dimension 1
        let sum1 = t.sum_dim(1, false).unwrap();
        assert_eq!(sum1.shape(), &[2]);
        let data = sum1.to_vec::<f32>().unwrap();
        assert_eq!(data, vec![6.0, 15.0]); // [1+2+3, 4+5+6]
    }

    #[test]
    fn test_mean_dim() {
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], Device::Cpu).unwrap();
        
        let mean1 = t.mean_dim(1, false).unwrap();
        assert_eq!(mean1.shape(), &[2]);
        let data = mean1.to_vec::<f32>().unwrap();
        assert!((data[0] - 2.0).abs() < 1e-6); // mean(1,2,3) = 2
        assert!((data[1] - 5.0).abs() < 1e-6); // mean(4,5,6) = 5
    }

    #[test]
    fn test_argmax_argmin() {
        let t = Tensor::from_slice(&[1.0f32, 3.0, 2.0, 6.0, 4.0, 5.0], [2, 3], Device::Cpu).unwrap();
        
        // argmax along dim 1 (within each row)
        let argmax1 = t.argmax(1, false).unwrap();
        assert_eq!(argmax1.shape(), &[2]);
        let data = argmax1.to_vec::<i64>().unwrap();
        assert_eq!(data, vec![1, 0]); // max at indices 1 (3.0) and 0 (6.0)
        
        // argmin along dim 1
        let argmin1 = t.argmin(1, false).unwrap();
        assert_eq!(argmin1.shape(), &[2]);
        let data = argmin1.to_vec::<i64>().unwrap();
        assert_eq!(data, vec![0, 1]); // min at indices 0 (1.0) and 1 (4.0)
    }

    #[test]
    fn test_max_min_dim() {
        let t = Tensor::from_slice(&[1.0f32, 3.0, 2.0, 6.0, 4.0, 5.0], [2, 3], Device::Cpu).unwrap();
        
        let (max_vals, max_indices) = t.max_dim(1, false).unwrap();
        assert_eq!(max_vals.shape(), &[2]);
        assert_eq!(max_indices.shape(), &[2]);
        
        let vals = max_vals.to_vec::<f32>().unwrap();
        assert_eq!(vals, vec![3.0, 6.0]);
        
        let indices = max_indices.to_vec::<i64>().unwrap();
        assert_eq!(indices, vec![1, 0]);
    }

    #[test]
    fn test_cat() {
        let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3], Device::Cpu).unwrap();
        let b = Tensor::from_slice(&[4.0f32, 5.0, 6.0], [3], Device::Cpu).unwrap();
        
        let c = Tensor::cat(&[&a, &b], 0).unwrap();
        assert_eq!(c.shape(), &[6]);
        let data = c.to_vec::<f32>().unwrap();
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_cat_2d() {
        let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2], Device::Cpu).unwrap();
        let b = Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0], [2, 2], Device::Cpu).unwrap();
        
        // Cat along dim 0
        let c0 = Tensor::cat(&[&a, &b], 0).unwrap();
        assert_eq!(c0.shape(), &[4, 2]);
        let data0 = c0.to_vec::<f32>().unwrap();
        assert_eq!(data0, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        
        // Cat along dim 1
        let c1 = Tensor::cat(&[&a, &b], 1).unwrap();
        assert_eq!(c1.shape(), &[2, 4]);
        let data1 = c1.to_vec::<f32>().unwrap();
        assert_eq!(data1, vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);
    }

    #[test]
    fn test_stack() {
        let a = Tensor::from_slice(&[1.0f32, 2.0], [2], Device::Cpu).unwrap();
        let b = Tensor::from_slice(&[3.0f32, 4.0], [2], Device::Cpu).unwrap();
        
        let c = Tensor::stack(&[&a, &b], 0).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        let data = c.to_vec::<f32>().unwrap();
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_narrow() {
        let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], Device::Cpu).unwrap();
        
        // Narrow along dim 1
        let n = t.narrow(1, 1, 2).unwrap();
        assert_eq!(n.shape(), &[2, 2]);
        let data = n.contiguous().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(data, vec![2.0, 3.0, 5.0, 6.0]);
    }
}
