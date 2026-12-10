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
///
/// On CUDA, when every parameter with a gradient, its gradient and its
/// moments are F32, contiguous and on one device, `step` updates them all
/// with one multi-tensor launch (`Tensor::cuda_multi_adamw`), the same
/// per-element arithmetic in the same order as the per-tensor path below.
/// Otherwise (the CPU, other dtypes, mixed devices), or with
/// `FERRUM_OPTIM_COMPOSED=1` in the environment (read once per process) or
/// [`Adam::set_multi_tensor`]`(false)`, it runs the per-tensor ops.
pub struct Adam {
    params: Vec<Tensor>,
    config: AdamConfig,
    /// First moment estimates.
    m: Vec<Option<Tensor>>,
    /// Second moment estimates.
    v: Vec<Option<Tensor>>,
    /// Step counter for bias correction.
    step_count: u64,
    /// Whether `step` and `clip_grad_norm_` may use the multi-tensor
    /// kernels.
    multi_tensor: bool,
    /// The clip scale from the last `clip_grad_norm_`, for the next `step`.
    pending_clip: Option<PendingClip>,
    /// Multi-tensor pointer tables, kept between steps (rebuilt only when
    /// a pointer, size or state flag changes): the norm's and the update's.
    norm_table: Option<ferrum_core::tensor::MtTable>,
    adam_table: Option<ferrum_core::tensor::MtTable>,
}

/// A clip scale waiting for the next `step`.
enum PendingClip {
    /// `[scale, clipped]` (F32) on the device, from the multi-tensor norm.
    Device(Tensor),
    /// `coef` (f64, < 1) from the per-tensor norm; applied as
    /// `g.mul_scalar(coef)`, i.e. g * f32(coef).
    Host(f64),
}

/// `FERRUM_OPTIM_COMPOSED=1`: no multi-tensor optimizer kernels in this
/// process (the default for every new `Adam`).
fn multi_tensor_default() -> bool {
    static COMPOSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*COMPOSED.get_or_init(|| std::env::var("FERRUM_OPTIM_COMPOSED").as_deref() == Ok("1"))
}

/// The parameters that get an update this step, with what the
/// multi-tensor kernels read.
struct MultiBatch {
    idx: Vec<usize>,
    grads: Vec<Tensor>,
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
            multi_tensor: multi_tensor_default(),
            pending_clip: None,
            norm_table: None,
            adam_table: None,
        }
    }

    /// Allow (true) or forbid (false) the multi-tensor CUDA kernels. The
    /// default is true unless `FERRUM_OPTIM_COMPOSED=1`.
    pub fn set_multi_tensor(&mut self, on: bool) {
        self.multi_tensor = on;
        self.pending_clip = None;
    }

    /// Whether the multi-tensor kernels are allowed (they run only when
    /// the tensors qualify; see the type's documentation).
    pub fn multi_tensor(&self) -> bool {
        self.multi_tensor
    }

    /// The parameters with a gradient and those gradients (made contiguous),
    /// when the multi-tensor kernels can take them all, with their moments
    /// when `with_moments`. `None`: use the per-tensor path.
    fn multi_batch(&self, with_moments: bool) -> Result<Option<MultiBatch>> {
        if !self.multi_tensor || !self.params.first().is_some_and(|p| p.device().is_cuda()) {
            return Ok(None);
        }
        let mut idx = Vec::new();
        let mut grads = Vec::new();
        for (i, p) in self.params.iter().enumerate() {
            if let Some(g) = p.grad() {
                if g.device() != p.device() || g.shape() != p.shape() {
                    return Ok(None);
                }
                idx.push(i);
                grads.push(if g.is_contiguous() { g } else { g.contiguous()? });
            }
        }
        if idx.is_empty() {
            return Ok(None);
        }
        let mut all: Vec<&Tensor> = idx.iter().map(|&i| &self.params[i]).chain(grads.iter()).collect();
        if with_moments {
            for &i in &idx {
                if self.m[i].is_some() != self.v[i].is_some() {
                    return Ok(None);
                }
                all.extend(self.m[i].iter().chain(self.v[i].iter()));
            }
        }
        if !Tensor::cuda_multi_tensor_supported(&all) {
            return Ok(None);
        }
        Ok(Some(MultiBatch { idx, grads }))
    }

    /// Compute the global L2 norm of this optimizer's gradients, return it,
    /// and have the next `step` clip with it, by the rule of
    /// [`crate::clip_grad_norm_`]: `coef = max_norm / (norm + 1e-6)` in f64,
    /// applied when `coef < 1`; a non-finite norm is an error, and so is
    /// `max_norm <= 0`.
    ///
    /// Unlike the free function, this never rewrites a gradient, on either
    /// path: `param.grad()` keeps the unclipped values, and `step` multiplies
    /// each gradient by f32(coef) as it reads it, before any other operation
    /// (the same single f32 multiply the free function does, at a different
    /// time). Steps that are not clipped multiply by nothing. `zero_grad`,
    /// `load_state` and `set_multi_tensor` drop a pending scale.
    ///
    /// The norm is read back to the host once per call on both paths: it is
    /// the return value and is checked before anything changes. On the
    /// multi-tensor path it is summed on the device (two launches, f32
    /// squares added in f64) and the scale stays on the device for `step`;
    /// on the per-tensor path it is `grad_norm` and the scale stays on the
    /// host.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN max_norm is an error too
    pub fn clip_grad_norm_(&mut self, max_norm: f64) -> Result<f64> {
        self.pending_clip = None;
        if !(max_norm > 0.0) {
            return Err(ferrum_core::FerrumError::InvalidShape { message: format!("clip_grad_norm_: max_norm must be > 0, got {max_norm}") });
        }
        let norm_err = |norm: f64| ferrum_core::FerrumError::InvalidShape { message: format!("clip_grad_norm_: gradient norm is {norm}") };
        if let Some(batch) = self.multi_batch(false)? {
            let grads: Vec<&Tensor> = batch.grads.iter().collect();
            let (norm, clip) = Tensor::cuda_multi_grad_norm(&grads, Some(max_norm), &mut self.norm_table)?;
            if !norm.is_finite() {
                return Err(norm_err(norm));
            }
            self.pending_clip = clip.map(PendingClip::Device);
            return Ok(norm);
        }
        let norm = crate::clip::grad_norm(&self.params)?;
        if !norm.is_finite() {
            return Err(norm_err(norm));
        }
        let coef = max_norm / (norm + 1e-6);
        if coef < 1.0 {
            self.pending_clip = Some(PendingClip::Host(coef));
        }
        Ok(norm)
    }

    /// Times the multi-tensor pointer tables were uploaded so far: (norm,
    /// update). Each is uploaded on first use and again only when a
    /// pointer, size or state flag in it changed.
    pub fn multi_table_builds(&self) -> (u64, u64) {
        (ferrum_core::tensor::MtTable::builds(&self.norm_table), ferrum_core::tensor::MtTable::builds(&self.adam_table))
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

    /// The optimizer state. The returned state stays as it was when taken:
    /// the per-tensor `step` replaces the moment tensors with new ones, and
    /// the multi-tensor `step` updates them in place only after copying any
    /// moment whose storage is shared (as it is while this state is alive).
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
        self.pending_clip = None;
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
    /// The gradient g is `param.grad()`, first multiplied by f32(coef) when
    /// the last `Adam::clip_grad_norm_` clipped (that method never rewrites
    /// the gradient; the free `clip_grad_norm_` does, before `step`).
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

        if let Some(batch) = self.multi_batch(true)? {
            // The scalars exactly as the per-tensor ops below round them:
            // computed in f64, passed to each kernel as f32.
            let scalars = ferrum_core::gpu::MtAdamwScalars {
                decay: (lr * weight_decay) as f32,
                b1: beta1 as f32,
                omb1: (1.0 - beta1) as f32,
                b2: beta2 as f32,
                omb2: (1.0 - beta2) as f32,
                ibc1: (1.0 / bias_correction1) as f32,
                ibc2: (1.0 / bias_correction2) as f32,
                eps: eps as f32,
                lr: lr as f32,
                has_wd: weight_decay != 0.0,
            };
            let clip = match self.pending_clip.take() {
                Some(PendingClip::Device(t)) => Some(t),
                Some(PendingClip::Host(coef)) => {
                    Some(Tensor::from_slice(&[coef as f32, 1.0f32], [2], self.params[batch.idx[0]].device())?)
                }
                None => None,
            };
            // Moments are updated in place: allocate them on a first update,
            // and copy any whose storage someone else holds (a state() still
            // alive, a load_state argument) so that holder sees no change.
            let mut has_state = Vec::with_capacity(batch.idx.len());
            for &i in &batch.idx {
                has_state.push(self.m[i].is_some());
                for slot in [&mut self.m[i], &mut self.v[i]] {
                    match slot {
                        Some(t) => {
                            t.make_storage_unique()?;
                        }
                        None => *slot = Some(self.params[i].cuda_uninit_like()?),
                    }
                }
            }
            let params: Vec<&Tensor> = batch.idx.iter().map(|&i| &self.params[i]).collect();
            let grads: Vec<&Tensor> = batch.grads.iter().collect();
            let m: Vec<&Tensor> = batch.idx.iter().map(|&i| self.m[i].as_ref().expect("set above")).collect();
            let v: Vec<&Tensor> = batch.idx.iter().map(|&i| self.v[i].as_ref().expect("set above")).collect();
            Tensor::cuda_multi_adamw(&params, &grads, &m, &v, &has_state, scalars, clip.as_ref(), &mut self.adam_table)?;
            return Ok(());
        }
        // A pending clip scale as f64 coef (g.mul_scalar(coef) = g * f32(coef)).
        let clip_coef = match self.pending_clip.take() {
            Some(PendingClip::Host(coef)) => Some(coef),
            Some(PendingClip::Device(t)) => {
                let c = t.to_vec::<f32>()?;
                (c[1] != 0.0).then_some(c[0] as f64)
            }
            None => None,
        };

        for (i, param) in self.params.iter().enumerate() {
            if let Some(grad) = param.grad() {
                // The clip scale from clip_grad_norm_, before anything else.
                let grad = match clip_coef {
                    Some(coef) => grad.mul_scalar(coef)?,
                    None => grad,
                };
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
        self.pending_clip = None;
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
