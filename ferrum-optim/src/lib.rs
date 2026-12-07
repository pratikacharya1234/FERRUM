//! # FERRUM Optim
//!
//! Optimization algorithms for training neural networks.
//!
//! ```rust,ignore
//! use ferrum_optim::{SGD, Adam, Optimizer};
//!
//! let optimizer = Adam::new(model.parameters(), AdamConfig::default());
//!
//! // Training loop
//! optimizer.zero_grad();
//! let loss = model.forward(&input)?.sum()?;
//! loss.backward()?;
//! optimizer.step()?;
//! ```

pub mod adam;
pub mod amp;
pub mod clip;
pub mod optimizer;
pub mod quantize;
pub mod scheduler;
pub mod sgd;

pub mod prelude {
    pub use crate::adam::{Adam, AdamConfig, AdamState, AdamW};
    pub use crate::clip::{clip_grad_norm_, clip_grad_value_, grad_norm};
    pub use crate::amp::{GradScaler, Autocast, to_half, to_bfloat16, to_float, has_inf_or_nan};
    pub use crate::optimizer::Optimizer;
    pub use crate::quantize::{
        CalibrationStats, QuantizedLinear, QuantizedConv2d,
        quantize_tensor, dequantize_tensor, quantize_weight, calibrate,
    };
    pub use crate::scheduler::{
        LRScheduler, StepLR, MultiStepLR, ExponentialLR, 
        CosineAnnealingLR, CosineAnnealingWarmRestarts,
        LinearWarmupLR, OneCycleLR, ReduceLROnPlateau, PlateauMode, WarmupCosineLR,
    };
    pub use crate::sgd::{SGDConfig, SGD};
}

pub use prelude::*;

/// A parameter's gradient must be on the parameter's device: the update
/// combines the two, and a mismatch would otherwise surface as an opaque
/// error from deep inside the step.
pub(crate) fn check_grad_device(opt: &str, i: usize, param: &ferrum_core::Tensor) -> ferrum_core::Result<()> {
    if let Some(g) = param.grad() {
        if g.device() != param.device() {
            return Err(ferrum_core::FerrumError::InvalidShape {
                message: format!(
                    "{opt}: parameter {i} (shape {:?}) is on {:?} but its gradient is on {:?}",
                    param.shape(),
                    param.device(),
                    g.device()
                ),
            });
        }
    }
    Ok(())
}
