//! Gradient clipping that changes the gradients stored on the parameters, as
//! `torch.nn.utils.clip_grad_norm_` and `clip_grad_value_` do.
//!
//! (`amp::clip_grad_norm` / `clip_grad_value` take a slice of tensors and replace
//! its entries; they do not touch `param.grad()`.)

use ferrum_core::{FerrumError, Result, Tensor};

/// Global L2 norm of all gradients. Parameters without a gradient are
/// skipped.
///
/// CPU gradients are summed in f64 on the host. GPU gradients are squared
/// and summed on the device (f32) and only the total is read back, once:
/// reading every gradient to the host each step was a full device-to-host
/// copy of the model per step.
pub fn grad_norm(params: &[Tensor]) -> Result<f64> {
    let mut sum = 0.0f64;
    let mut device_total: Option<Tensor> = None;
    for p in params {
        if let Some(g) = p.grad() {
            if g.device().is_cpu() {
                for v in g.contiguous()?.to_vec::<f32>()? {
                    sum += (v as f64) * (v as f64);
                }
            } else {
                let sq = g.mul(&g)?.sum()?;
                device_total = Some(match device_total {
                    Some(t) if t.device() == sq.device() => t.add(&sq)?,
                    Some(t) => {
                        sum += t.item()?;
                        sq
                    }
                    None => sq,
                });
            }
        }
    }
    if let Some(t) = device_total {
        sum += t.item()?;
    }
    Ok(sum.sqrt())
}

/// How the norm and the clip are computed now (per tensor, composed ops):
///
/// ```text
///   per CUDA gradient g:  s_i = sum(g * g)      mul (f32), sum (f32 reduce
///                                                kernel) -> device scalar
///   device total:         T = s_0 + s_1 + ...   add (f32), in parameter order
///   host:                 sum = f64(T)          item(): one device-to-host
///                                                read, a sync, every call
///   (CPU gradients are squared and summed in f64 on the host instead)
///   total = sqrt(sum)                           f64, on the host
///   total not finite      -> Err, no gradient changed
///   coef  = max_norm / (total + 1e-6)           f64, on the host
///   coef < 1              -> every g = g * f32(coef)   mul_scalar, new tensor
///   coef >= 1             -> gradients untouched (no launch)
///   return total
/// ```
///
/// So the host reads the norm back once per call: it is the return value
/// (the training loop logs it) and the non-finite check needs it before any
/// gradient changes. In the language model that is 48 mul + 48 sum + 47
/// add launches, plus 48 mul_scalar when the step is clipped.
///
/// Scale every gradient by `min(1, max_norm / (total_norm + 1e-6))`, where
/// `total_norm` is the global L2 norm over all of them, and return
/// `total_norm` (before clipping). Same rule and epsilon as PyTorch's
/// `clip_grad_norm_` with `norm_type=2`. A non-finite norm is an error rather
/// than a silent NaN in every parameter.
pub fn clip_grad_norm_(params: &[Tensor], max_norm: f64) -> Result<f64> {
    if !(max_norm > 0.0) {
        return Err(FerrumError::InvalidShape { message: format!("clip_grad_norm_: max_norm must be > 0, got {max_norm}") });
    }
    let total = grad_norm(params)?;
    if !total.is_finite() {
        return Err(FerrumError::InvalidShape { message: format!("clip_grad_norm_: gradient norm is {total}") });
    }
    let coef = max_norm / (total + 1e-6);
    if coef < 1.0 {
        for p in params {
            if let Some(g) = p.grad() {
                p.set_grad(Some(g.mul_scalar(coef)?));
            }
        }
    }
    Ok(total)
}

/// Clamp every gradient element to `[-clip, clip]`.
pub fn clip_grad_value_(params: &[Tensor], clip: f64) -> Result<()> {
    for p in params {
        if let Some(g) = p.grad() {
            let c = clip as f32;
            let v: Vec<f32> = g.contiguous()?.to_vec::<f32>()?.into_iter().map(|x| x.clamp(-c, c)).collect();
            p.set_grad(Some(Tensor::from_slice(&v, g.shape().to_vec(), g.device())?));
        }
    }
    Ok(())
}
