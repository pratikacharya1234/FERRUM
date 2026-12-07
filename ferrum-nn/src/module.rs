//! Module trait for neural network layers.
//!
//! The [`Module`] trait is the base abstraction for all neural network components.

use ferrum_core::{Device, FerrumError, Result, Tensor};

/// Base trait for neural network modules.
///
/// All layers and models implement this trait, enabling:
/// - Forward pass computation
/// - Parameter enumeration for optimizers
/// - Training/evaluation mode switching
pub trait Module: Send + Sync {
    /// Perform forward pass.
    fn forward(&self, input: &Tensor) -> Result<Tensor>;

    /// Get all learnable parameters.
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    /// Every tensor the module owns that has to live on its device: the
    /// parameters and any buffers (running statistics, constant tables).
    /// A module that owns tensors must override this; [`Module::to_device`]
    /// fails for a module whose `parameters()` are not all reached here.
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        Vec::new()
    }

    /// Move every tensor of the module to `device`.
    ///
    /// Parameters stay leaves: each is replaced by a detached copy on
    /// `device` with the same `requires_grad`, and any gradient it had is
    /// dropped. Call this before handing `parameters()` to an optimizer:
    /// the optimizer holds the tensors it was given, so parameters moved
    /// afterwards would leave it updating the old copies.
    ///
    /// Afterwards every parameter must be on `device`, or this errors.
    fn to_device(&mut self, device: Device) -> Result<()> {
        for t in self.tensors_mut() {
            *t = move_tensor(t, device)?;
        }
        if let Some(p) = self.parameters().iter().find(|p| p.device() != device) {
            return Err(FerrumError::InternalError {
                message: format!(
                    "{}::to_device({device:?}) left a parameter of shape {:?} on {:?}: \
                     tensors_mut() does not reach it",
                    self.name(),
                    p.shape(),
                    p.device()
                ),
            });
        }
        Ok(())
    }

    /// The one device all parameters live on, `None` for a module without
    /// parameters. Errors when they are spread over more than one device.
    fn device(&self) -> Result<Option<Device>> {
        parameters_device(self.name(), &self.parameters())
    }

    /// Set training mode.
    fn train(&mut self) {
        // Default: no-op
    }

    /// Set evaluation mode.
    fn eval(&mut self) {
        // Default: no-op
    }

    /// Check if in training mode.
    fn is_training(&self) -> bool {
        true
    }

    /// Get module name for debugging.
    fn name(&self) -> &str {
        "Module"
    }

    /// Count total number of parameters.
    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }
}

/// `t` on `device` as a leaf with the same `requires_grad`. A tensor already
/// on `device` is returned as is, so a no-op move keeps its identity and
/// gradient.
pub fn move_tensor(t: &Tensor, device: Device) -> Result<Tensor> {
    if t.device() == device {
        return Ok(t.clone());
    }
    let mut moved = t.detach().to_device(device)?;
    if t.requires_grad() {
        moved.set_requires_grad(true);
    }
    Ok(moved)
}

/// The one device of `params` (`None` if empty), or an error naming `owner`
/// and the two devices when they differ.
pub fn parameters_device(owner: &str, params: &[Tensor]) -> Result<Option<Device>> {
    let Some(first) = params.first() else { return Ok(None) };
    let device = first.device();
    if let Some((i, p)) = params.iter().enumerate().find(|(_, p)| p.device() != device) {
        return Err(FerrumError::InvalidShape {
            message: format!(
                "{owner}: parameters on more than one device: parameter 0 on {device:?}, \
                 parameter {i} (shape {:?}) on {:?}",
                p.shape(),
                p.device()
            ),
        });
    }
    Ok(Some(device))
}
