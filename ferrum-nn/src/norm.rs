//! Normalization layers.

use ferrum_core::{DType, Device, Result, Tensor};
use crate::module::Module;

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
        // Initialize gamma to ones and beta to zeros
        let weight = Tensor::ones(normalized_shape.clone(), DType::F32, Device::Cpu);
        let bias = Tensor::zeros(normalized_shape.clone(), DType::F32, Device::Cpu);
        
        Self {
            normalized_shape,
            weight,
            bias,
            eps,
        }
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
            weight: Tensor::ones([num_features], DType::F32, Device::Cpu),
            bias: Tensor::zeros([num_features], DType::F32, Device::Cpu),
            running_mean: Tensor::zeros([num_features], DType::F32, Device::Cpu),
            running_var: Tensor::ones([num_features], DType::F32, Device::Cpu),
            momentum,
            eps,
            training: true,
        }
    }

    /// Set training mode.
    pub fn set_training(&mut self, mode: bool) {
        self.training = mode;
    }
}

impl Module for BatchNorm1d {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if self.training {
            // During training, compute batch statistics
            let mean = input.mean()?;
            let centered = input.sub(&mean.expand(input.shape_obj().clone())?)?;
            let var = centered.pow(2.0)?.mean()?;
            
            // Normalize
            let std = var.add_scalar(self.eps)?.sqrt()?;
            let normalized = centered.div(&std.expand(input.shape_obj().clone())?)?;
            
            // Scale and shift
            let scaled = normalized.mul(&self.weight.expand(input.shape_obj().clone())?)?;
            scaled.add(&self.bias.expand(input.shape_obj().clone())?)
        } else {
            // During inference, use running statistics
            let centered = input.sub(&self.running_mean.expand(input.shape_obj().clone())?)?;
            let std = self.running_var.add_scalar(self.eps)?.sqrt()?;
            let normalized = centered.div(&std.expand(input.shape_obj().clone())?)?;
            
            let scaled = normalized.mul(&self.weight.expand(input.shape_obj().clone())?)?;
            scaled.add(&self.bias.expand(input.shape_obj().clone())?)
        }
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
            ferrum_core::autograd_ops::require_backward("dropout", &[input])?;
            // Generate random mask: keep with probability (1-p), scale by 1/(1-p)
            let data = input.to_vec::<f32>()?;
            let shape = input.shape();
            let n = data.len();
            
            // Use a simple PRNG (xorshift32) seeded from current time
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_nanos();
            let mut rng_state = seed;
            
            let mut output = vec![0.0f32; n];
            let scale = 1.0 / (1.0 - self.p as f32);
            
            for i in 0..n {
                // xorshift32 PRNG
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 17;
                rng_state ^= rng_state << 5;
                let rand_val = (rng_state as f32) / (u32::MAX as f32);
                
                if rand_val >= self.p as f32 {
                    output[i] = data[i] * scale;
                }
            }
            
            Tensor::from_slice(&output, shape.to_vec(), input.device())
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

/// Apply batch normalization.
pub fn batch_norm(
    input: &Tensor,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    eps: f64,
) -> Result<Tensor> {
    let (mean, var) = if training {
        // Compute batch statistics
        let mean = input.mean()?;
        let centered = input.sub(&mean.expand(input.shape_obj().clone())?)?;
        let var = centered.pow(2.0)?.mean()?;
        (mean, var)
    } else {
        // Use running statistics
        let mean = running_mean
            .cloned()
            .unwrap_or_else(|| Tensor::zeros(input.shape(), input.dtype(), input.device()));
        let var = running_var
            .cloned()
            .unwrap_or_else(|| Tensor::ones(input.shape(), input.dtype(), input.device()));
        (mean, var)
    };

    // Normalize
    let centered = input.sub(&mean.expand(input.shape_obj().clone())?)?;
    let std = var.add_scalar(eps)?.sqrt()?;
    let normalized = centered.div(&std.expand(input.shape_obj().clone())?)?;

    // Scale and shift
    match (weight, bias) {
        (Some(w), Some(b)) => {
            let scaled = normalized.mul(&w.expand(input.shape_obj().clone())?)?;
            scaled.add(&b.expand(input.shape_obj().clone())?)
        }
        (Some(w), None) => normalized.mul(&w.expand(input.shape_obj().clone())?),
        (None, Some(b)) => normalized.add(&b.expand(input.shape_obj().clone())?),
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
