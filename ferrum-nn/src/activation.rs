//! Activation function layers.

use ferrum_core::gpu::GpuActivation;
use ferrum_core::{Result, Tensor};

use crate::module::Module;

/// ReLU activation: max(0, x)
#[derive(Debug, Clone, Default)]
pub struct ReLU;

impl ReLU {
    pub fn new() -> Self {
        Self
    }
}

impl Module for ReLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.relu()
    }

    fn name(&self) -> &str {
        "ReLU"
    }
}

/// Sigmoid activation: 1 / (1 + exp(-x))
#[derive(Debug, Clone, Default)]
pub struct Sigmoid;

impl Sigmoid {
    pub fn new() -> Self {
        Self
    }
}

impl Module for Sigmoid {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.sigmoid()
    }

    fn name(&self) -> &str {
        "Sigmoid"
    }
}

/// Tanh activation
#[derive(Debug, Clone, Default)]
pub struct Tanh;

impl Tanh {
    pub fn new() -> Self {
        Self
    }
}

impl Module for Tanh {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.tanh()
    }

    fn name(&self) -> &str {
        "Tanh"
    }
}

/// Leaky ReLU: max(negative_slope * x, x)
#[derive(Debug, Clone)]
pub struct LeakyReLU {
    negative_slope: f64,
}

impl LeakyReLU {
    pub fn new(negative_slope: f64) -> Self {
        Self { negative_slope }
    }
}

impl Default for LeakyReLU {
    fn default() -> Self {
        Self {
            negative_slope: 0.01,
        }
    }
}

impl Module for LeakyReLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("leaky_relu", &[input])?;
        // LeakyReLU: x if x > 0 else negative_slope * x
        let data = input.to_vec::<f32>()?;
        let output: Vec<f32> = data.iter()
            .map(|&x| if x > 0.0 { x } else { self.negative_slope as f32 * x })
            .collect();
        Tensor::from_slice(&output, input.shape().to_vec(), input.device())
    }

    fn name(&self) -> &str {
        "LeakyReLU"
    }
}

/// Softmax activation (applied along last dimension)
#[derive(Debug, Clone)]
pub struct Softmax {
    dim: i64,
}

impl Softmax {
    pub fn new(dim: i64) -> Self {
        Self { dim }
    }
}

impl Default for Softmax {
    fn default() -> Self {
        Self { dim: -1 }
    }
}

impl Module for Softmax {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        softmax(input, self.dim)
    }

    fn name(&self) -> &str {
        "Softmax"
    }
}

/// Log Softmax activation
#[derive(Debug, Clone)]
pub struct LogSoftmax {
    dim: i64,
}

impl LogSoftmax {
    pub fn new(dim: i64) -> Self {
        Self { dim }
    }
}

impl Default for LogSoftmax {
    fn default() -> Self {
        Self { dim: -1 }
    }
}

impl Module for LogSoftmax {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        log_softmax(input, self.dim)
    }

    fn name(&self) -> &str {
        "LogSoftmax"
    }
}

/// GELU activation: x * Φ(x) where Φ is the standard Gaussian CDF
#[derive(Debug, Clone, Default)]
pub struct GELU;

impl GELU {
    pub fn new() -> Self {
        Self
    }
}

impl Module for GELU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        gelu(input)
    }

    fn name(&self) -> &str {
        "GELU"
    }
}

/// SiLU (Swish) activation: x * sigmoid(x)
#[derive(Debug, Clone, Default)]
pub struct SiLU;

impl SiLU {
    pub fn new() -> Self {
        Self
    }
}

impl Module for SiLU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        silu(input)
    }

    fn name(&self) -> &str {
        "SiLU"
    }
}

/// ELU activation: x if x > 0 else alpha * (exp(x) - 1)
#[derive(Debug, Clone)]
pub struct ELU {
    alpha: f64,
}

impl ELU {
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }
}

impl Default for ELU {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}

impl Module for ELU {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("elu", &[input])?;
        // ELU: x if x > 0 else alpha * (exp(x) - 1)
        let data = input.to_vec::<f32>()?;
        let output: Vec<f32> = data.iter()
            .map(|&x| if x > 0.0 { x } else { self.alpha as f32 * (x.exp() - 1.0) })
            .collect();
        Tensor::from_slice(&output, input.shape().to_vec(), input.device())
    }

    fn name(&self) -> &str {
        "ELU"
    }
}

// ============================================================================
// Functional API
// ============================================================================

/// Resolve a possibly negative `dim` against `shape`, then split the shape into
/// (outer, dim size, inner) for a reduction along that dim.
fn reduction_layout(shape: &[usize], dim: i64) -> Result<(usize, usize, usize, usize)> {
    let ndim = shape.len() as i64;
    let d = if dim < 0 { ndim + dim } else { dim };
    if d < 0 || d >= ndim {
        return Err(ferrum_core::FerrumError::InvalidAxis { axis: dim, ndim: shape.len() });
    }
    let d = d as usize;
    let outer: usize = shape[..d].iter().product();
    let inner: usize = shape[d + 1..].iter().product();
    Ok((d, outer, shape[d], inner))
}

/// Softmax function along specified dimension (negative `dim` counts from the end).
/// Numerically stable: subtracts max before exp.
pub fn softmax(input: &Tensor, dim: i64) -> Result<Tensor> {
    let shape = input.shape();
    let (dim, outer, dim_size, inner) = reduction_layout(shape, dim)?;
    if input.device().is_cuda() {
        let out = input.cuda_softmax(dim, false)?;
        return ferrum_core::autograd_ops::record_softmax(input, out, dim);
    }

    let data = input.to_vec::<f32>()?;
    let mut output = vec![0.0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |d: usize| o * dim_size * inner + d * inner + i;
            let max_val = (0..dim_size).map(|d| data[idx(d)]).fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for d in 0..dim_size {
                let v = (data[idx(d)] - max_val).exp();
                output[idx(d)] = v;
                sum += v;
            }
            for d in 0..dim_size {
                output[idx(d)] /= sum;
            }
        }
    }
    let out = Tensor::from_slice(&output, shape.to_vec(), input.device())?;
    ferrum_core::autograd_ops::record_softmax(input, out, dim)
}

/// Log softmax along `dim` (negative `dim` counts from the end).
///
/// Computed as `x - m - log(Σ exp(x - m))` with `m` the max along `dim`
/// (log-sum-exp), not as `log(softmax(x))`: when one logit dominates, the
/// softmax of the others underflows to 0 and its log would be `-inf`. The sum
/// is accumulated in f64. The backward is `grad - softmax * Σ grad`, which
/// stays finite for the same inputs.
pub fn log_softmax(input: &Tensor, dim: i64) -> Result<Tensor> {
    let shape = input.shape();
    let (dim, outer, dim_size, inner) = reduction_layout(shape, dim)?;
    if input.device().is_cuda() {
        // f32 accumulation on the device (the host loop sums in f64).
        let out = input.cuda_softmax(dim, true)?;
        return ferrum_core::autograd_ops::record_log_softmax(input, out, dim);
    }

    let data = input.to_vec::<f32>()?;
    let mut output = vec![0.0f32; data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |d: usize| o * dim_size * inner + d * inner + i;
            let max_val = (0..dim_size).map(|d| data[idx(d)]).fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = (0..dim_size).map(|d| ((data[idx(d)] - max_val) as f64).exp()).sum();
            let log_sum = sum.ln();
            for d in 0..dim_size {
                output[idx(d)] = ((data[idx(d)] - max_val) as f64 - log_sum) as f32;
            }
        }
    }
    let out = Tensor::from_slice(&output, shape.to_vec(), input.device())?;
    ferrum_core::autograd_ops::record_log_softmax(input, out, dim)
}

/// GELU activation function.
///
/// Exact (erf) form, PyTorch's default: `x * Φ(x) = 0.5 * x * (1 + erf(x / √2))`.
/// The gradient is `Φ(x) + x * φ(x)`, with `φ` the standard normal density.
pub fn gelu(input: &Tensor) -> Result<Tensor> {
    if input.device().is_cuda() {
        return device_activation("gelu_backward", input, GpuActivation::Gelu);
    }
    let data = input.to_vec::<f32>()?;
    // Φ(x) = erfc(-x/√2) / 2, which unlike (1 + erf(x/√2)) / 2 keeps its
    // precision for large negative x.
    let cdf = |x: f64| 0.5 * libm::erfc(-x / std::f64::consts::SQRT_2);
    let output: Vec<f32> = data.iter()
        .map(|&x| (x as f64 * cdf(x as f64)) as f32)
        .collect();
    ferrum_core::autograd_ops::elementwise_f32("gelu_backward", input, output, || {
        let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        data.iter()
            .map(|&x| {
                let x = x as f64;
                let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
                (cdf(x) + x * pdf) as f32
            })
            .collect()
    })
}

/// SiLU (Swish) activation: `x * sigmoid(x)`.
///
/// The gradient is `σ(x) * (1 + x * (1 - σ(x)))`.
pub fn silu(input: &Tensor) -> Result<Tensor> {
    if input.device().is_cuda() {
        return device_activation("silu_backward", input, GpuActivation::Silu);
    }
    let data = input.to_vec::<f32>()?;
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let output: Vec<f32> = data.iter().map(|&x| x * sigmoid(x)).collect();
    ferrum_core::autograd_ops::elementwise_f32("silu_backward", input, output, || {
        data.iter()
            .map(|&x| {
                let s = sigmoid(x);
                s * (1.0 + x * (1.0 - s))
            })
            .collect()
    })
}

/// GELU / SiLU on a CUDA tensor: value and derivative from one kernel, the
/// derivative only when the op is recorded.
fn device_activation(op: &'static str, input: &Tensor, act: GpuActivation) -> Result<Tensor> {
    let need = ferrum_core::autograd_ops::needs_grad(input);
    let (out, deriv) = input.cuda_activation(act, need)?;
    ferrum_core::autograd_ops::record_elementwise(op, input, out, || {
        deriv.ok_or_else(|| ferrum_core::FerrumError::InternalError {
            message: format!("{op}: derivative was not computed"),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_core::{DType, Device};

    #[test]
    fn test_relu() {
        let relu = ReLU::new();
        let input = Tensor::from_slice(&[-1.0f32, 0.0, 1.0, 2.0], [4], Device::Cpu).unwrap();
        let output = relu.forward(&input).unwrap();
        let data = output.to_vec::<f32>().unwrap();
        assert_eq!(data, vec![0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_sigmoid() {
        let sigmoid = Sigmoid::new();
        let input = Tensor::zeros([1], DType::F32, Device::Cpu);
        let output = sigmoid.forward(&input).unwrap();
        let val = output.item().unwrap();
        assert!((val - 0.5).abs() < 1e-6);
    }
}
