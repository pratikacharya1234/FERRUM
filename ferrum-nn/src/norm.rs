//! Normalization layers.

use ferrum_core::{DType, Device, FerrumError, Result, Tensor};
use crate::module::Module;

/// Root-mean-square normalization over the last dimension (Zhang & Sennrich, 2019),
/// as in PyTorch's `nn.RMSNorm(dim, eps)`:
///
/// ```text
/// y = x / sqrt(mean(x², last dim) + eps) * weight
/// ```
///
/// On CUDA, an F32 contiguous input with an F32 contiguous `weight` on the
/// same device runs the fused kernels (`Tensor::cuda_rms_norm`: one launch
/// forward, one or two backward). Everything else (the CPU, other dtypes,
/// non-contiguous views) composes differentiable tensor ops. Either way
/// gradients reach the input and `weight`.
///
/// `FERRUM_RMSNORM_COMPOSED=1` turns the fused kernels off for the whole
/// process: every RMSNorm composes the ops below, as before the fused
/// kernels existed. It is read once, at the first forward.
#[derive(Debug, Clone)]
pub struct RMSNorm {
    /// Scale, shape `[dim]`, initialized to ones.
    pub weight: Tensor,
    pub eps: f64,
    dim: usize,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f64) -> Self {
        Self::from_weight(Tensor::ones([dim], DType::F32, Device::Cpu).with_requires_grad(true), eps)
    }

    /// Use an existing `[dim]` scale tensor.
    pub fn from_weight(weight: Tensor, eps: f64) -> Self {
        let dim = weight.shape()[0];
        Self { weight, eps, dim }
    }
}

/// `FERRUM_RMSNORM_COMPOSED=1`: no fused RMSNorm kernels in this process.
fn composed_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRUM_RMSNORM_COMPOSED").as_deref() == Ok("1"))
}

impl Module for RMSNorm {
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight]
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.shape().last() != Some(&self.dim) {
            return Err(FerrumError::InvalidShape {
                message: format!("RMSNorm({}) got input of shape {:?}", self.dim, input.shape()),
            });
        }
        if !composed_forced() && input.cuda_rms_norm_supported(&self.weight) {
            let (y, rstd) = input.cuda_rms_norm(&self.weight, self.eps)?;
            return ferrum_core::autograd_ops::record_rms_norm(input, &self.weight, y, rstd);
        }
        // The composed formula. On CUDA each step below is its own f32
        // kernel. Per row x[0..D] (D = self.dim), with eps = self.eps and
        // the [D] weight w:
        //   sq[j] = x[j] * x[j]            pow_scalar (exponent 2 is x*x)
        //   s     = sq[0] + ... + sq[D-1]  sum_dim: one thread per row, adds
        //                                  in order j = 0, 1, ..., D-1
        //   ms    = s * (float)(1/D)       mul_scalar (1/D rounded to f32)
        //   v     = ms + (float)eps        add_scalar (eps rounded to f32)
        //   r     = powf(v, -0.5f)         pow_scalar
        //   y[j]  = (x[j] * r) * w[j]      mul (r broadcast over the row),
        //                                  then mul (w broadcast over rows)
        // The language model uses eps = 1e-5 (NORM_EPS in
        // ferrum-examples/src/lm.rs). A fused version must compute the same
        // function.
        let mean_sq = input.pow(2.0)?.sum_dim(-1, true)?.mul_scalar(1.0 / self.dim as f64)?;
        let inv_rms = mean_sq.add_scalar(self.eps)?.pow(-0.5)?;
        input.mul(&inv_rms)?.mul(&self.weight)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    fn name(&self) -> &str {
        "RMSNorm"
    }
}

/// Layer Normalization.
///
/// Applies layer normalization over a mini-batch of inputs as described in:
/// "Layer Normalization" (Ba et al., 2016)
///
/// y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
#[derive(Debug)]
pub struct LayerNorm {
    /// Normalized shape (last N dimensions).
    normalized_shape: Vec<usize>,
    /// Learnable scale parameter gamma.
    weight: Tensor,
    /// Learnable shift parameter beta.
    bias: Tensor,
    /// Epsilon for numerical stability.
    eps: f64,
}

impl LayerNorm {
    /// Create a new LayerNorm layer.
    pub fn new(normalized_shape: Vec<usize>, eps: f64) -> Self {
        // Initialize gamma to ones and beta to zeros. Both are trainable
        // (without requires_grad the optimizer never updated them).
        let weight = Tensor::ones(normalized_shape.clone(), DType::F32, Device::Cpu).with_requires_grad(true);
        let bias = Tensor::zeros(normalized_shape.clone(), DType::F32, Device::Cpu).with_requires_grad(true);
        
        Self {
            normalized_shape,
            weight,
            bias,
            eps,
        }
    }

    /// The normalized (trailing) shape.
    pub fn normalized_shape(&self) -> &[usize] {
        &self.normalized_shape
    }

    /// Get the weight parameter.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Get the bias parameter.
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }
}

impl Default for LayerNorm {
    fn default() -> Self {
        Self::new(vec![512], 1e-5)
    }
}

impl Module for LayerNorm {
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight, &mut self.bias]
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        layer_norm(input, &self.weight, &self.bias, self.eps)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn name(&self) -> &str {
        "LayerNorm"
    }
}

/// Batch Normalization for 2D inputs.
///
/// Applies batch normalization over a mini-batch as described in:
/// "Batch Normalization: Accelerating Deep Network Training" (Ioffe & Szegedy, 2015)
#[derive(Debug)]
pub struct BatchNorm1d {
    /// Number of features.
    num_features: usize,
    /// Learnable scale parameter.
    weight: Tensor,
    /// Learnable shift parameter.
    bias: Tensor,
    /// Running mean (for inference).
    running_mean: Tensor,
    /// Running variance (for inference).
    running_var: Tensor,
    /// Momentum for running stats.
    momentum: f64,
    /// Epsilon for numerical stability.
    eps: f64,
    /// Whether in training mode.
    training: bool,
}

impl BatchNorm1d {
    /// Create a new BatchNorm1d layer.
    pub fn new(num_features: usize) -> Self {
        Self::with_eps(num_features, 1e-5, 0.1)
    }

    /// Create with custom epsilon and momentum.
    pub fn with_eps(num_features: usize, eps: f64, momentum: f64) -> Self {
        Self {
            num_features,
            weight: Tensor::ones([num_features], DType::F32, Device::Cpu).with_requires_grad(true),
            bias: Tensor::zeros([num_features], DType::F32, Device::Cpu).with_requires_grad(true),
            running_mean: Tensor::zeros([num_features], DType::F32, Device::Cpu),
            running_var: Tensor::ones([num_features], DType::F32, Device::Cpu),
            momentum,
            eps,
            training: true,
        }
    }

    /// Create a layer with given affine parameters (shape [C] each).
    pub fn from_params(weight: Tensor, bias: Tensor, eps: f64, momentum: f64) -> Result<Self> {
        if weight.shape().len() != 1 || bias.shape() != weight.shape() {
            return Err(FerrumError::shape_mismatch(
                "BatchNorm1d::from_params",
                format!("{:?}", weight.shape()),
                format!("{:?}", bias.shape()),
            ));
        }
        let num_features = weight.shape()[0];
        let device = weight.device();
        Ok(Self {
            num_features,
            running_mean: Tensor::zeros([num_features], DType::F32, device),
            running_var: Tensor::ones([num_features], DType::F32, device),
            weight,
            bias,
            momentum,
            eps,
            training: true,
        })
    }

    /// Number of features (channels).
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Running mean (shares storage with the layer).
    pub fn running_mean(&self) -> Tensor {
        self.running_mean.clone()
    }

    /// Running variance (shares storage with the layer).
    pub fn running_var(&self) -> Tensor {
        self.running_var.clone()
    }

    /// Set training mode.
    pub fn set_training(&mut self, mode: bool) {
        self.training = mode;
    }
}

impl Module for BatchNorm1d {
    /// Parameters and the running statistics.
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight, &mut self.bias, &mut self.running_mean, &mut self.running_var]
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        batch_norm(
            input,
            Some(&self.running_mean),
            Some(&self.running_var),
            Some(&self.weight),
            Some(&self.bias),
            self.training,
            self.momentum,
            self.eps,
        )
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn name(&self) -> &str {
        "BatchNorm1d"
    }
}

/// Dropout layer for regularization.
///
/// During training, randomly zeroes elements with probability p.
#[derive(Debug, Clone)]
pub struct Dropout {
    /// Dropout probability.
    p: f64,
    /// Whether in training mode.
    training: bool,
}

impl Dropout {
    /// Create a new Dropout layer.
    pub fn new(p: f64) -> Self {
        assert!(p >= 0.0 && p < 1.0, "Dropout probability must be in [0, 1)");
        Self { p, training: true }
    }
}

impl Default for Dropout {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl Module for Dropout {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if self.training && self.p > 0.0 {
            let mask = dropout_mask(input.numel(), self.p);
            dropout_with_mask(input, &mask, self.p)
        } else {
            Ok(input.clone())
        }
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn name(&self) -> &str {
        "Dropout"
    }
}

// ============================================================================
// Functional API
// ============================================================================

/// Random keep-mask for dropout: each entry is `true` (kept) with probability `1 - p`.
///
/// xorshift32 seeded from the clock and a per-process counter, so two calls in
/// the same nanosecond still get different masks. The seed is never 0, which
/// would make xorshift emit only zeros and drop every element.
pub fn dropout_mask(n: usize, p: f64) -> Vec<bool> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let mut state = (nanos ^ call.wrapping_mul(0x9E37_79B9)) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f64) / (u32::MAX as f64) >= p
        })
        .collect()
}

/// Dropout with a given keep-mask (row-major, one entry per element):
/// kept elements are scaled by `1 / (1 - p)`, dropped ones are zero.
///
/// The backward reuses the same mask: the gradient is `grad * mask / (1 - p)`.
pub fn dropout_with_mask(input: &Tensor, mask: &[bool], p: f64) -> Result<Tensor> {
    if !(0.0..1.0).contains(&p) {
        return Err(ferrum_core::FerrumError::ArithmeticError {
            operation: "dropout",
            message: format!("probability must be in [0, 1), got {p}"),
        });
    }
    if mask.len() != input.numel() {
        return Err(ferrum_core::FerrumError::InvalidShape {
            message: format!(
                "dropout mask has {} entries for an input of {} elements",
                mask.len(),
                input.numel()
            ),
        });
    }
    let scale = (1.0 / (1.0 - p)) as f32;
    let factor: Vec<f32> = mask.iter().map(|&keep| if keep { scale } else { 0.0 }).collect();
    let data = input.to_vec::<f32>()?;
    let output: Vec<f32> = data.iter().zip(&factor).map(|(x, f)| x * f).collect();
    ferrum_core::autograd_ops::elementwise_f32("dropout_backward", input, output, || factor)
}

/// Apply layer normalization.
///
/// Normalizes each row over the last dimension. `weight` and `bias` have shape
/// `[last_dim]`. Uses implicit broadcasting rather than `expand`, because
/// `expand` is invisible to autograd and gives gradients the wrong shape.
// shortcut: normalizes over the last dimension only; multi-dim normalized_shape is not supported
///
/// `weight` and `bias` have the normalized shape, which must be the trailing
/// dims of `input`. Each row (one element of the leading dims) is normalized
/// over all of those trailing dims, so for a 1-D weight this is per-row over
/// the last dim.
pub fn layer_norm(input: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let norm_shape = weight.shape().to_vec();
    let in_shape = input.shape().to_vec();
    let k = norm_shape.len();
    if bias.shape() != norm_shape.as_slice()
        || k == 0
        || in_shape.len() < k
        || in_shape[in_shape.len() - k..] != norm_shape[..]
    {
        return Err(ferrum_core::FerrumError::InvalidShape {
            message: format!(
                "layer_norm: input {:?} must end with weight {:?} (bias must match)",
                in_shape, norm_shape
            ),
        });
    }
    let row: usize = norm_shape.iter().product();
    let rows = input.numel() / row;

    // One row per leading position: [rows, row], normalized over the last dim.
    let x2 = input.reshape([rows, row])?;
    let mean = x2.mean_dim(-1, true)?;
    let centered = x2.sub(&mean)?;
    let var = centered.pow(2.0)?.mean_dim(-1, true)?;
    let std = var.add_scalar(eps)?.sqrt()?;
    let normalized = centered.div(&std)?;

    let w = weight.reshape([row])?;
    let b = bias.reshape([row])?;
    normalized.mul(&w)?.add(&b)?.reshape(in_shape)
}

/// Batch normalization over an `[N, C]` input, normalizing each feature `c`
/// across the batch `N` (PyTorch `BatchNorm1d` semantics).
///
/// * `training = true`: normalize with the batch mean and the biased batch
///   variance, then update `running_mean` and `running_var` in place:
///   `running = (1 - momentum) * running + momentum * stat`, where the stored
///   variance is unbiased (`N / (N - 1)` times the biased one). Needs `N >= 2`.
/// * `training = false`: normalize with `running_mean` / `running_var`, which
///   must both be given. Nothing is updated.
///
/// The batch statistics are differentiable, so gradients flow through them in
/// training mode. The running-stat update does not record on the tape.
pub fn batch_norm(
    input: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> Result<Tensor> {
    let dims = input.shape().to_vec();
    if dims.len() != 2 {
        return Err(FerrumError::InvalidShape {
            message: format!("batch_norm expects an [N, C] input, got {:?}", dims),
        });
    }
    let (n, c) = (dims[0], dims[1]);
    for (name, t) in [
        ("weight", weight),
        ("bias", bias),
        ("running_mean", running_mean),
        ("running_var", running_var),
    ] {
        if let Some(t) = t {
            if t.shape() != [c] {
                return Err(FerrumError::InvalidShape {
                    message: format!("batch_norm {name} must have shape [{c}], got {:?}", t.shape()),
                });
            }
        }
    }
    let row_shape = || input.shape_obj().clone();

    let (mean, var) = if training {
        if n < 2 {
            return Err(FerrumError::InvalidShape {
                message: "batch_norm training needs more than one value per feature".to_string(),
            });
        }
        let mean = input.mean_dim(0, false)?;
        let centered = input.sub(&mean.expand(row_shape())?)?;
        let var = centered.pow(2.0)?.mean_dim(0, false)?;
        if let (Some(rm), Some(rv)) = (running_mean, running_var) {
            let unbiased = var.detach().mul_scalar(n as f64 / (n as f64 - 1.0))?;
            rm.mul_scalar_inplace(1.0 - momentum)?;
            rm.add_inplace(&mean.detach().mul_scalar(momentum)?)?;
            rv.mul_scalar_inplace(1.0 - momentum)?;
            rv.add_inplace(&unbiased.mul_scalar(momentum)?)?;
        }
        (mean, var)
    } else {
        match (running_mean, running_var) {
            (Some(rm), Some(rv)) => (rm.clone(), rv.clone()),
            _ => {
                return Err(FerrumError::InvalidShape {
                    message: "batch_norm in eval mode needs running_mean and running_var".to_string(),
                })
            }
        }
    };

    let centered = input.sub(&mean.expand(row_shape())?)?;
    let std = var.add_scalar(eps)?.sqrt()?;
    let normalized = centered.div(&std.expand(row_shape())?)?;

    match (weight, bias) {
        (Some(w), Some(b)) => normalized.mul(&w.expand(row_shape())?)?.add(&b.expand(row_shape())?),
        (Some(w), None) => normalized.mul(&w.expand(row_shape())?),
        (None, Some(b)) => normalized.add(&b.expand(row_shape())?),
        (None, None) => Ok(normalized),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_norm() {
        let ln = LayerNorm::new(vec![4], 1e-5);
        let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [4], Device::Cpu).unwrap();
        let output = ln.forward(&input).unwrap();
        assert_eq!(output.shape(), &[4]);
    }

    #[test]
    fn test_dropout() {
        let mut dropout = Dropout::new(0.5);
        let input = Tensor::ones([4], DType::F32, Device::Cpu);
        
        // Training mode
        let output = dropout.forward(&input).unwrap();
        assert_eq!(output.shape(), &[4]);
        
        // Eval mode
        dropout.eval();
        let output = dropout.forward(&input).unwrap();
        assert_eq!(output.shape(), &[4]);
    }
}
