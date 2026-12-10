//! Adam optimizer.

use ferrum_core::{Result, Tensor};

use crate::optimizer::Optimizer;

/// Adam configuration.
#[derive(Debug, Clone)]
pub struct AdamConfig {
    /// Learning rate.
    pub lr: f64,
    /// Exponential decay rate for first moment.
    pub beta1: f64,
    /// Exponential decay rate for second moment.
    pub beta2: f64,
    /// Term added for numerical stability.
    pub eps: f64,
    /// Weight decay (decoupled).
    pub weight_decay: f64,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            lr: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

impl AdamConfig {
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            ..Default::default()
        }
    }

    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

/// `Adam` with non-zero `weight_decay` is AdamW (Loshchilov & Hutter): the decay
/// `param -= lr * weight_decay * param` is applied directly to the parameter,
/// not added to the gradient, so it does not pass through the moment estimates.
/// This is the same update as `torch.optim.AdamW`.
pub type AdamW = Adam;

/// Everything `Adam` needs to continue exactly where it stopped: the step
/// count (for bias correction) and both moment estimates, one entry per
/// parameter (`None` before the parameter's first update).
#[derive(Debug, Clone)]
pub struct AdamState {
    pub step: u64,
    pub m: Vec<Option<Tensor>>,
    pub v: Vec<Option<Tensor>>,
}

/// Adam optimizer (Adaptive Moment Estimation).
///
/// Implements Adam with optional decoupled weight decay (AdamW):
///
/// m = beta1 * m + (1 - beta1) * grad
/// v = beta2 * v + (1 - beta2) * grad^2
/// m_hat = m / (1 - beta1^t)
/// v_hat = v / (1 - beta2^t)
/// param = param - lr * m_hat / (sqrt(v_hat) + eps)
///
/// Reference: Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)
pub struct Adam {
    params: Vec<Tensor>,
    config: AdamConfig,
    /// First moment estimates.
    m: Vec<Option<Tensor>>,
    /// Second moment estimates.
    v: Vec<Option<Tensor>>,
    /// Step counter for bias correction.
    step_count: u64,
}

impl Adam {
    /// Create new Adam optimizer.
    pub fn new(params: Vec<Tensor>, config: AdamConfig) -> Self {
        let n = params.len();
        Self {
            params,
            config,
            m: vec![None; n],
            v: vec![None; n],
            step_count: 0,
        }
    }

    /// The parameters, in the order given to `new`.
    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    pub fn config(&self) -> &AdamConfig {
        &self.config
    }

    /// Number of `step` calls so far.
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// The optimizer state. `step` replaces the moment tensors with new ones and
    /// never writes into them, so the returned state stays as it was when taken.
    pub fn state(&self) -> AdamState {
        AdamState { step: self.step_count, m: self.m.clone(), v: self.v.clone() }
    }

    /// Restore a state from `state()` (or a checkpoint). Errors if the number of
    /// entries or any moment's shape does not match the parameters.
    ///
    /// Each moment is moved to its parameter's device: a checkpoint loads on
    /// the CPU, and GPU parameters need their moments next to them.
    pub fn load_state(&mut self, mut state: AdamState) -> Result<()> {
        let n = self.params.len();
        if state.m.len() != n || state.v.len() != n {
            return Err(ferrum_core::FerrumError::InvalidShape {
                message: format!(
                    "Adam::load_state: {} parameters, state has {} first and {} second moments",
                    n,
                    state.m.len(),
                    state.v.len()
                ),
            });
        }
        for (i, p) in self.params.iter().enumerate() {
            for (name, t) in [("m", &state.m[i]), ("v", &state.v[i])] {
                if let Some(t) = t {
                    if t.shape() != p.shape() {
                        return Err(ferrum_core::FerrumError::InvalidShape {
                            message: format!(
                                "Adam::load_state: {name}[{i}] has shape {:?}, parameter has {:?}",
                                t.shape(),
                                p.shape()
                            ),
                        });
                    }
                }
            }
        }
        for (i, p) in self.params.iter().enumerate() {
            for slot in [&mut state.m[i], &mut state.v[i]] {
                if let Some(t) = slot.as_mut() {
                    if t.device() != p.device() {
                        *t = t.detach().to_device(p.device())?;
                    }
                }
            }
        }
        self.step_count = state.step;
        self.m = state.m;
        self.v = state.v;
        Ok(())
    }
}

impl Optimizer for Adam {
    /// The per-tensor (composed) update. Each line below is one f32 kernel
    /// on CUDA (one launch per line per parameter, 16 with weight decay),
    /// or one f32 pass on the CPU. Scalars are computed in f64 on the host
    /// and rounded to f32 when passed to the kernel: f32(x) below.
    /// t = step count after the increment; bc1 = 1 - beta1^t and
    /// bc2 = 1 - beta2^t in f64 (powi). Per element, in this order:
    ///
    /// ```text
    ///   (weight decay, only if weight_decay != 0)
    ///   d  = p * f32(lr * weight_decay)        mul_scalar
    ///   p  = p - d                             sub_inplace (sub)
    ///   (first moment)
    ///   m  = m * f32(beta1) + g * f32(1 - beta1)  mul_scalar, mul_scalar, add
    ///        first update of this parameter: m = g * f32(1 - beta1)
    ///   (second moment)
    ///   q  = g * g                             pow(2.0): the x * x special case
    ///   v  = v * f32(beta2) + q * f32(1 - beta2)  mul_scalar, mul_scalar, add
    ///        first update: v = q * f32(1 - beta2)
    ///   (bias correction, as multiplies)
    ///   mh = m * f32(1 / bc1)                  mul_scalar
    ///   vh = v * f32(1 / bc2)                  mul_scalar
    ///   (update; p is the decayed p from above)
    ///   u  = mh / (sqrt(vh) + f32(eps))        pow(0.5) = sqrtf, add_scalar, div
    ///   p  = p - u * f32(lr)                   mul_scalar, sub_inplace
    /// ```
    ///
    /// Every operation is rounded to f32 on its own (separate kernels: no
    /// fused multiply-add); sqrt and division are IEEE round-to-nearest
    /// (NVRTC defaults, no fast math). m and v are new tensors each step,
    /// never written in place, so a `state()` taken earlier does not change.
    /// The gradient g is whatever `param.grad()` holds: already scaled if
    /// `clip_grad_norm_` clipped it (see clip.rs).
    fn step(&mut self) -> Result<()> {
        // A trainable parameter with no gradient means backward never reached it.
        // Fail instead of skipping it silently. Frozen parameters are opted out by
        // setting requires_grad(false).
        for (i, param) in self.params.iter().enumerate() {
            if param.requires_grad() && param.grad().is_none() {
                return Err(ferrum_core::FerrumError::not_implemented(format!(
                    "Adam: parameter {i} (shape {:?}) requires grad but has no gradient. \
                     Backward did not reach it, or an op on its path has no backward. \
                     Freeze it with set_requires_grad(false) if that is intended.",
                    param.shape()
                )));
            }
            crate::check_grad_device("Adam", i, param)?;
        }

        self.step_count += 1;
        let t = self.step_count as f64;

        let lr = self.config.lr;
        let beta1 = self.config.beta1;
        let beta2 = self.config.beta2;
        let eps = self.config.eps;
        let weight_decay = self.config.weight_decay;

        // Bias correction terms
        let bias_correction1 = 1.0 - beta1.powi(t as i32);
        let bias_correction2 = 1.0 - beta2.powi(t as i32);

        for (i, param) in self.params.iter().enumerate() {
            if let Some(grad) = param.grad() {
                // Decoupled weight decay (AdamW style)
                if weight_decay != 0.0 {
                    let decay = param.mul_scalar(lr * weight_decay)?;
                    param.sub_inplace(&decay)?;
                }

                // Update first moment: m = beta1 * m + (1 - beta1) * grad
                let m = if let Some(ref prev_m) = self.m[i] {
                    prev_m
                        .mul_scalar(beta1)?
                        .add(&grad.mul_scalar(1.0 - beta1)?)?
                } else {
                    grad.mul_scalar(1.0 - beta1)?
                };
                self.m[i] = Some(m.clone());

                // Update second moment: v = beta2 * v + (1 - beta2) * grad^2
                let grad_sq = grad.pow(2.0)?;
                let v = if let Some(ref prev_v) = self.v[i] {
                    prev_v
                        .mul_scalar(beta2)?
                        .add(&grad_sq.mul_scalar(1.0 - beta2)?)?
                } else {
                    grad_sq.mul_scalar(1.0 - beta2)?
                };
                self.v[i] = Some(v.clone());

                // Bias-corrected estimates
                let m_hat = m.mul_scalar(1.0 / bias_correction1)?;
                let v_hat = v.mul_scalar(1.0 / bias_correction2)?;

                // Compute update: lr * m_hat / (sqrt(v_hat) + eps)
                let update = m_hat.div(&v_hat.sqrt()?.add_scalar(eps)?)?;
                let scaled_update = update.mul_scalar(lr)?;
                param.sub_inplace(&scaled_update)?;
            }
        }

        Ok(())
    }

    fn zero_grad(&mut self) {
        for param in &self.params {
            param.zero_grad();
        }
    }

    fn learning_rate(&self) -> f64 {
        self.config.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.config.lr = lr;
    }

    fn param_groups(&self) -> &[Vec<Tensor>] {
        std::slice::from_ref(&self.params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_core::Device;

    #[test]
    fn load_state_checks_shapes_and_keeps_cpu_moments_on_cpu() {
        let p = Tensor::zeros([2, 3], ferrum_core::DType::F32, Device::Cpu).with_requires_grad(true);
        let mut opt = Adam::new(vec![p], AdamConfig::new(0.1));
        let m = Tensor::ones([2, 3], ferrum_core::DType::F32, Device::Cpu);
        opt.load_state(AdamState { step: 3, m: vec![Some(m.clone())], v: vec![None] }).unwrap();
        assert_eq!(opt.step_count(), 3);
        assert_eq!(opt.state().m[0].as_ref().unwrap().device(), Device::Cpu);
        let bad = Tensor::ones([3, 2], ferrum_core::DType::F32, Device::Cpu);
        assert!(opt.load_state(AdamState { step: 1, m: vec![Some(bad)], v: vec![None] }).is_err());
    }

    #[test]
    fn test_adam_config() {
        let config = AdamConfig::new(0.001)
            .with_betas(0.9, 0.999)
            .with_weight_decay(1e-4);

        assert_eq!(config.lr, 0.001);
        assert_eq!(config.beta1, 0.9);
        assert_eq!(config.beta2, 0.999);
        assert_eq!(config.weight_decay, 1e-4);
    }
}
