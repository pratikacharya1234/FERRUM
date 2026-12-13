//! Autograd-aware tensor operations.
//!
//! This module provides the interface between tensor operations and the
//! automatic differentiation system. It uses a callback-based design to
//! avoid circular dependencies between ferrum-core and ferrum-autograd.

use std::cell::RefCell;
use std::sync::Arc;

use crate::{Result, Shape, Tensor};

// ============================================================================
// BACKWARD FUNCTION TRAIT (defined here so ferrum-autograd can implement)
// ============================================================================

/// Trait for backward functions that compute gradients.
pub trait BackwardFn: Send + Sync {
    /// Name of this backward function for debugging.
    fn name(&self) -> &'static str;
    
    /// Compute gradients of inputs given output gradient.
    ///
    /// # Arguments
    /// * `saved_tensors` - Tensors saved during forward pass
    /// * `grad_output` - Gradient of loss w.r.t. output of the forward operation
    ///
    /// # Returns
    /// Vector of optional gradients for each input (None if input doesn't require grad)
    fn backward(
        &self,
        saved_tensors: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>>;

    /// [`Self::backward`], told which inputs need a gradient: `needs[i]` is
    /// false when input `i` does not require grad, and the function may then
    /// return `None` for it without computing it. `needs` is empty when the
    /// caller does not know; then every gradient is wanted. The default
    /// computes all of them; [`AddBackward`], [`SubBackward`],
    /// [`MulBackward`], [`DivBackward`] and [`MatMulBackward`] skip.
    fn backward_needed(
        &self,
        saved_tensors: &[Tensor],
        grad_output: &Tensor,
        needs: &[bool],
    ) -> Result<Vec<Option<Tensor>>> {
        let _ = needs;
        self.backward(saved_tensors, grad_output)
    }

    /// Clone into a boxed trait object.
    fn clone_box(&self) -> Box<dyn BackwardFn>;
}

/// Whether input `i` needs a gradient (`needs` empty: every input does).
#[inline]
pub fn input_needed(needs: &[bool], i: usize) -> bool {
    needs.get(i).copied().unwrap_or(true)
}

// ============================================================================
// AUTOGRAD CONTEXT (callback system for recording operations)
// ============================================================================

/// Callback type for recording operations to the computation graph.
pub type RecordCallback = Arc<
    dyn Fn(
        Box<dyn BackwardFn>,  // backward function
        &[u64],               // input tensor IDs
        u64,                  // output tensor ID
        Vec<Tensor>,          // saved tensors for backward (values, not routing)
        Vec<Tensor>,          // input tensors: receive gradients in backward
    )
    + Send
    + Sync,
>;

/// Callback type for backward pass.
pub type BackwardCallback = Arc<dyn Fn(&Tensor) -> Result<()> + Send + Sync>;

/// Thread-local autograd context.
struct AutogradContext {
    /// Callback to record operations (set by ferrum-autograd).
    record_fn: Option<RecordCallback>,
    /// Callback for backward pass (set by ferrum-autograd).
    backward_fn: Option<BackwardCallback>,
    /// Whether autograd is enabled.
    enabled: bool,
    /// Counter for tensor IDs.
    tensor_id_counter: u64,
}

impl AutogradContext {
    fn new() -> Self {
        Self {
            record_fn: None,
            backward_fn: None,
            enabled: false,
            tensor_id_counter: 0,
        }
    }
    
    fn next_tensor_id(&mut self) -> u64 {
        self.tensor_id_counter += 1;
        self.tensor_id_counter
    }
}

thread_local! {
    static AUTOGRAD_CTX: RefCell<AutogradContext> = RefCell::new(AutogradContext::new());
}

// ============================================================================
// PUBLIC API FOR AUTOGRAD REGISTRATION
// ============================================================================

/// Register the autograd callbacks (called by ferrum-autograd when tape is created).
pub fn register_autograd_callbacks(
    record_fn: RecordCallback,
    backward_fn: BackwardCallback,
) {
    AUTOGRAD_CTX.with(|ctx| {
        let mut ctx = ctx.borrow_mut();
        ctx.record_fn = Some(record_fn);
        ctx.backward_fn = Some(backward_fn);
        ctx.enabled = true;
    });
}

/// Unregister autograd callbacks.
pub fn unregister_autograd_callbacks() {
    AUTOGRAD_CTX.with(|ctx| {
        let mut ctx = ctx.borrow_mut();
        ctx.record_fn = None;
        ctx.backward_fn = None;
        ctx.enabled = false;
    });
}

/// Check if autograd is currently enabled.
pub fn is_autograd_enabled() -> bool {
    AUTOGRAD_CTX.with(|ctx| ctx.borrow().enabled)
}

/// Temporarily disable autograd (for inference).
pub fn set_autograd_enabled(enabled: bool) -> bool {
    AUTOGRAD_CTX.with(|ctx| {
        let mut ctx = ctx.borrow_mut();
        let was_enabled = ctx.enabled;
        ctx.enabled = enabled;
        was_enabled
    })
}

/// Get a new tensor ID.
pub fn new_tensor_id() -> u64 {
    AUTOGRAD_CTX.with(|ctx| ctx.borrow_mut().next_tensor_id())
}

/// Record an operation to the computation graph.
///
/// The output_tensor_id should be the tensor_id of the result tensor.
///
/// `inputs` are the tensors the op consumed, in the same order as the
/// gradients returned by `backward`; the tape uses them to route gradients
/// and keeps only the leaves. `saved_tensors` is what `backward` reads, and
/// nothing else: it stays in memory until the node's backward has run.
pub fn record_operation(
    backward_fn: Box<dyn BackwardFn>,
    inputs: &[&Tensor],
    output_tensor_id: u64,
    saved_tensors: Vec<Tensor>,
) {
    let input_tensor_ids: Vec<u64> = inputs.iter().map(|t| t.autograd_id()).collect();
    let input_tensors: Vec<Tensor> = inputs.iter().map(|t| (*t).clone()).collect();
    // First, check if enabled and get the callback (if any) without holding borrow
    let record_fn = AUTOGRAD_CTX.with(|ctx| {
        let ctx = ctx.borrow();
        if ctx.enabled {
            ctx.record_fn.clone()
        } else {
            None
        }
    });
    
    // Call the callback outside of the borrow
    if let Some(record) = record_fn {
        record(backward_fn, &input_tensor_ids, output_tensor_id, saved_tensors, input_tensors);
    }
}

/// Execute backward pass on a tensor.
pub fn execute_backward(tensor: &Tensor) -> Result<()> {
    // Get callback without holding borrow
    let backward_fn = AUTOGRAD_CTX.with(|ctx| {
        ctx.borrow().backward_fn.clone()
    });

    if let Some(backward) = backward_fn {
        backward(tensor)
    } else {
        // No autograd registered - just set gradient to ones for leaf tensors
        if tensor.requires_grad() {
            tensor.set_grad(Some(Tensor::ones(
                tensor.shape_obj().clone(),
                tensor.dtype(),
                tensor.device(),
            )));
        }
        Ok(())
    }
}

// ============================================================================
// NO_GRAD CONTEXT MANAGER
// ============================================================================

/// RAII guard for temporarily disabling gradient computation.
pub struct NoGradGuard {
    was_enabled: bool,
}

impl NoGradGuard {
    /// Create a new no-grad context.
    pub fn new() -> Self {
        let was_enabled = set_autograd_enabled(false);
        Self { was_enabled }
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        set_autograd_enabled(self.was_enabled);
    }
}

/// Execute a closure with gradient computation disabled.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = NoGradGuard::new();
    f()
}

// ============================================================================
// TENSOR BACKWARD IMPLEMENTATION
// ============================================================================

/// Trait providing backward() method for Tensor.
pub trait AutogradTensor {
    /// Compute gradients via backpropagation.
    ///
    /// This initiates the backward pass from this tensor (typically a scalar loss).
    /// Gradients are accumulated in all tensors that have `requires_grad=true`.
    fn backward(&self) -> Result<()>;
}

impl AutogradTensor for Tensor {
    fn backward(&self) -> Result<()> {
        // Verify this is a scalar
        if self.numel() != 1 {
            return Err(crate::error::FerrumError::InvalidShape {
                message: format!(
                    "backward() can only be called on scalar tensors, got shape {:?}",
                    self.shape()
                ),
            });
        }

        execute_backward(self)
    }
}

// ============================================================================
// COMMON BACKWARD FUNCTION IMPLEMENTATIONS
// ============================================================================

/// Addition backward: gradients flow through unchanged (with broadcast reduction).
#[derive(Clone)]
pub struct AddBackward {
    pub a_shape: Shape,
    pub b_shape: Shape,
}

impl BackwardFn for AddBackward {
    fn name(&self) -> &'static str { "add_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, _saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        let grad_a = if input_needed(needs, 0) { Some(reduce_to_shape(grad_output, &self.a_shape)?) } else { None };
        let grad_b = if input_needed(needs, 1) { Some(reduce_to_shape(grad_output, &self.b_shape)?) } else { None };
        Ok(vec![grad_a, grad_b])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Subtraction backward.
#[derive(Clone)]
pub struct SubBackward {
    pub a_shape: Shape,
    pub b_shape: Shape,
}

impl BackwardFn for SubBackward {
    fn name(&self) -> &'static str { "sub_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, _saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        let grad_a = if input_needed(needs, 0) { Some(reduce_to_shape(grad_output, &self.a_shape)?) } else { None };
        let grad_b =
            if input_needed(needs, 1) { Some(reduce_to_shape(&grad_output.neg()?, &self.b_shape)?) } else { None };
        Ok(vec![grad_a, grad_b])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// What the backward of a two-operand product reads: `b` for the gradient of
/// `a`, and `a` for the gradient of `b` (or `b` too, for a quotient). An operand
/// no needed gradient reads is not saved, only its shape is kept.
#[derive(Clone)]
pub struct SavedOperands {
    a_shape: Shape,
    b_shape: Shape,
    has_a: bool,
}

impl SavedOperands {
    fn new(a: &Tensor, b: &Tensor, save_a: bool, save_b: bool) -> (Self, Vec<Tensor>) {
        let mut saved = Vec::with_capacity(2);
        if save_a {
            saved.push(a.detach());
        }
        if save_b {
            saved.push(b.detach());
        }
        (Self { a_shape: a.shape_obj().clone(), b_shape: b.shape_obj().clone(), has_a: save_a }, saved)
    }

    fn a<'a>(&self, saved: &'a [Tensor]) -> Result<&'a Tensor> {
        saved.first().filter(|_| self.has_a).ok_or_else(Self::missing)
    }

    fn b<'a>(&self, saved: &'a [Tensor]) -> Result<&'a Tensor> {
        saved.get(self.has_a as usize).ok_or_else(Self::missing)
    }

    fn missing() -> crate::FerrumError {
        crate::FerrumError::AutogradError { message: "backward needs an operand the forward did not save".into() }
    }

    /// Which gradients to compute: those asked for (`needs`), or with an
    /// unknown `needs`, those whose operands were saved.
    fn wanted(&self, saved: &[Tensor], needs: &[bool]) -> (bool, bool) {
        if needs.is_empty() {
            (self.b(saved).is_ok(), self.a(saved).is_ok())
        } else {
            (input_needed(needs, 0), input_needed(needs, 1))
        }
    }
}

/// Multiplication backward: ∂(a*b)/∂a = b, ∂(a*b)/∂b = a
#[derive(Clone)]
pub struct MulBackward(SavedOperands);

impl MulBackward {
    /// The backward of `a * b` and the tensors to save for it.
    pub fn record(a: &Tensor, b: &Tensor) -> (Self, Vec<Tensor>) {
        let (ops, saved) = SavedOperands::new(a, b, b.requires_grad(), a.requires_grad());
        (Self(ops), saved)
    }
}

impl BackwardFn for MulBackward {
    fn name(&self) -> &'static str { "mul_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        let (want_a, want_b) = self.0.wanted(saved, needs);
        let grad_a = if want_a { Some(reduce_to_shape(&grad_output.mul(self.0.b(saved)?)?, &self.0.a_shape)?) } else { None };
        let grad_b = if want_b { Some(reduce_to_shape(&grad_output.mul(self.0.a(saved)?)?, &self.0.b_shape)?) } else { None };
        Ok(vec![grad_a, grad_b])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Division backward: ∂(a/b)/∂a = 1/b, ∂(a/b)/∂b = -a/b²
#[derive(Clone)]
pub struct DivBackward(SavedOperands);

impl DivBackward {
    /// The backward of `a / b` and the tensors to save for it.
    pub fn record(a: &Tensor, b: &Tensor) -> (Self, Vec<Tensor>) {
        let (ops, saved) = SavedOperands::new(a, b, b.requires_grad(), true);
        (Self(ops), saved)
    }
}

impl BackwardFn for DivBackward {
    fn name(&self) -> &'static str { "div_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        let (want_a, want_b) = self.0.wanted(saved, needs);
        let b = self.0.b(saved)?;
        let grad_a = if want_a { Some(reduce_to_shape(&grad_output.div(b)?, &self.0.a_shape)?) } else { None };
        let grad_b = if want_b {
            let b_sq = b.pow(2.0)?;
            Some(reduce_to_shape(&grad_output.mul(&self.0.a(saved)?.neg()?)?.div(&b_sq)?, &self.0.b_shape)?)
        } else {
            None
        };
        Ok(vec![grad_a, grad_b])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Matrix multiplication backward, for operands with at least 2 dimensions
/// (`Tensor::matmul` promotes 1-D operands before recording):
/// `grad_a = grad @ bᵀ`, `grad_b = aᵀ @ grad` (transposing the last two dims),
/// each summed over the batch dimensions its operand was broadcast along.
#[derive(Clone)]
pub struct MatMulBackward(SavedOperands);

impl MatMulBackward {
    /// The backward of `a @ b` and the tensors to save for it.
    pub fn record(a: &Tensor, b: &Tensor) -> (Self, Vec<Tensor>) {
        let (ops, saved) = SavedOperands::new(a, b, b.requires_grad(), a.requires_grad());
        (Self(ops), saved)
    }
}

impl BackwardFn for MatMulBackward {
    fn name(&self) -> &'static str { "matmul_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        let (want_a, want_b) = self.0.wanted(saved, needs);
        let grad_a = if want_a {
            Some(reduce_to_shape(&grad_output.matmul(&self.0.b(saved)?.transpose(-1, -2)?)?, &self.0.a_shape)?)
        } else {
            None
        };
        let grad_b = if want_b {
            Some(reduce_to_shape(&self.0.a(saved)?.transpose(-1, -2)?.matmul(grad_output)?, &self.0.b_shape)?)
        } else {
            None
        };
        Ok(vec![grad_a, grad_b])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Sum backward: gradient expands to input shape.
#[derive(Clone)]
pub struct SumBackward {
    pub input_shape: Shape,
}

impl BackwardFn for SumBackward {
    fn name(&self) -> &'static str { "sum_backward" }
    
    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let grad = grad_output.expand(self.input_shape.clone())?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Backward of a permutation view: the gradient is permuted back by the inverse.
#[derive(Clone)]
pub struct PermuteBackward {
    pub inverse_perm: Vec<usize>,
}

impl BackwardFn for PermuteBackward {
    fn name(&self) -> &'static str { "permute_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.permute(&self.inverse_perm)?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Backward of a reshape: the gradient is reshaped back to the input shape.
#[derive(Clone)]
pub struct ReshapeBackward {
    pub input_shape: Vec<usize>,
}

impl BackwardFn for ReshapeBackward {
    fn name(&self) -> &'static str { "reshape_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.reshape(self.input_shape.clone())?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Backward of a broadcast: sums the gradient over the broadcast dimensions
/// (leading dims added by expand, and size-1 input dims that were expanded).
#[derive(Clone)]
pub struct ExpandBackward {
    pub input_shape: Vec<usize>,
}

impl BackwardFn for ExpandBackward {
    fn name(&self) -> &'static str { "expand_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let mut g = grad_output.clone();
        let extra = g.ndim() - self.input_shape.len();
        for _ in 0..extra {
            g = g.sum_dim(0, false)?;
        }
        for (d, &size) in self.input_shape.iter().enumerate() {
            if size == 1 && g.shape()[d] != 1 {
                g = g.sum_dim(d as i64, true)?;
            }
        }
        Ok(vec![Some(g)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Backward of an op that returns its input's values unchanged (e.g. contiguous copy).
#[derive(Clone)]
pub struct IdentityBackward;

impl BackwardFn for IdentityBackward {
    fn name(&self) -> &'static str { "identity_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.clone())])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Fail loudly when an op with no backward would silently drop gradients.
///
/// Call this at the top of any op that builds its output without recording it
/// on the tape. It only fires while autograd is recording and an input needs a
/// gradient, so inference is unaffected.
pub fn require_backward(op: &str, inputs: &[&Tensor]) -> Result<()> {
    if is_autograd_enabled() && inputs.iter().any(|t| t.requires_grad()) {
        return Err(crate::FerrumError::not_implemented(format!(
            "autograd: `{op}` has no backward implemented, so its gradient would be \
             silently dropped. Run it outside the gradient tape, or do not require \
             gradients on its inputs."
        )));
    }
    Ok(())
}

/// Scalar multiply backward: gradient is scaled by the same scalar.
#[derive(Clone)]
pub struct ScaleBackward {
    pub scalar: f64,
}

impl BackwardFn for ScaleBackward {
    fn name(&self) -> &'static str { "scale_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.mul_scalar(self.scalar)?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Scalar add backward: the gradient passes through unchanged.
#[derive(Clone)]
pub struct AddScalarBackward;

impl BackwardFn for AddScalarBackward {
    fn name(&self) -> &'static str { "add_scalar_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.clone())])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Mean backward: gradient is 1/n expanded to input shape.
#[derive(Clone)]
pub struct MeanBackward {
    pub input_shape: Shape,
}

impl BackwardFn for MeanBackward {
    fn name(&self) -> &'static str { "mean_backward" }
    
    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let n = self.input_shape.numel() as f64;
        let grad = grad_output.mul_scalar(1.0 / n)?.expand(self.input_shape.clone())?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Sum along dimension backward: gradient expands back to input shape.
#[derive(Clone)]
pub struct SumDimBackward {
    pub input_shape: Shape,
    pub dim: usize,
    pub keepdim: bool,
}

impl BackwardFn for SumDimBackward {
    fn name(&self) -> &'static str { "sum_dim_backward" }
    
    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // If keepdim was false, we need to unsqueeze before expanding
        let grad = if self.keepdim {
            grad_output.expand(self.input_shape.clone())?
        } else {
            // Unsqueeze the gradient at the reduced dimension
            let grad_unsqueezed = grad_output.unsqueeze(self.dim as i64)?;
            grad_unsqueezed.expand(self.input_shape.clone())?
        };
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Concatenation backward: split gradient back to original tensors.
#[derive(Clone)]
pub struct CatBackward {
    pub dim: usize,
    pub sizes: Vec<usize>,
}

impl BackwardFn for CatBackward {
    fn name(&self) -> &'static str { "cat_backward" }
    
    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Split the gradient along the concatenation dimension
        let mut grads = Vec::with_capacity(self.sizes.len());
        let mut offset = 0;
        
        for &size in &self.sizes {
            // Use narrow to extract the slice
            let grad_slice = grad_output.narrow(self.dim, offset, size)?;
            grads.push(Some(grad_slice));
            offset += size;
        }
        
        Ok(grads)
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Power backward: ∂(x^n)/∂x = n * x^(n-1)
#[derive(Clone)]
pub struct PowBackward {
    pub exponent: f64,
}

impl BackwardFn for PowBackward {
    fn name(&self) -> &'static str { "pow_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let input = &saved[0];
        let grad = grad_output
            .mul_scalar(self.exponent)?
            .mul(&input.pow(self.exponent - 1.0)?)?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Exp backward: ∂exp(x)/∂x = exp(x)
#[derive(Clone)]
pub struct ExpBackward;

impl BackwardFn for ExpBackward {
    fn name(&self) -> &'static str { "exp_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let exp_output = &saved[0]; // We save exp(x), not x
        let grad = grad_output.mul(exp_output)?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Log backward: ∂log(x)/∂x = 1/x
#[derive(Clone)]
pub struct LogBackward;

impl BackwardFn for LogBackward {
    fn name(&self) -> &'static str { "log_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let input = &saved[0];
        let grad = grad_output.div(input)?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// ReLU backward: gradient passes through where input > 0.
#[derive(Clone)]
pub struct ReLUBackward;

impl BackwardFn for ReLUBackward {
    fn name(&self) -> &'static str { "relu_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // grad where input > 0, else 0 (one kernel on CUDA).
        Ok(vec![Some(saved[0].relu_backward(grad_output)?)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Sigmoid backward: ∂σ(x)/∂x = σ(x) * (1 - σ(x))
#[derive(Clone)]
pub struct SigmoidBackward;

impl BackwardFn for SigmoidBackward {
    fn name(&self) -> &'static str { "sigmoid_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let sig_out = &saved[0]; // We save sigmoid(x), not x
        let one_minus_sig = sig_out.neg()?.add_scalar(1.0)?;
        let grad = grad_output.mul(sig_out)?.mul(&one_minus_sig)?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Tanh backward: ∂tanh(x)/∂x = 1 - tanh²(x)
#[derive(Clone)]
pub struct TanhBackward;

impl BackwardFn for TanhBackward {
    fn name(&self) -> &'static str { "tanh_backward" }
    
    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let tanh_out = &saved[0]; // We save tanh(x), not x
        let tanh_sq = tanh_out.pow(2.0)?;
        let grad = grad_output.mul(&tanh_sq.neg()?.add_scalar(1.0)?)?;
        Ok(vec![Some(grad)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Negation backward: ∂(-x)/∂x = -1
#[derive(Clone)]
pub struct NegBackward;

impl BackwardFn for NegBackward {
    fn name(&self) -> &'static str { "neg_backward" }
    
    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.neg()?)])
    }
    
    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Backward of an elementwise op whose local derivative was computed during the
/// forward pass and saved as `saved[0]` (same shape as the input):
/// `grad_input = grad_output * derivative`.
///
/// Used by ops whose forward is a host loop (GELU, dropout, |x|, smooth-L1):
/// computing the derivative next to the value keeps the two consistent, and
/// for dropout it is how the forward mask is reused.
#[derive(Clone)]
pub struct ElementwiseBackward {
    pub op: &'static str,
}

impl BackwardFn for ElementwiseBackward {
    fn name(&self) -> &'static str { self.op }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.mul(&saved[0])?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Build the output of a host-computed elementwise op and, when a gradient is
/// needed, record it with [`ElementwiseBackward`].
///
/// `derivative` is only called when the op is recorded, so inference pays
/// nothing for it. It must return one value per element, in the same
/// (row-major) order as `values`.
pub fn elementwise_f32(
    op: &'static str,
    input: &Tensor,
    values: Vec<f32>,
    derivative: impl FnOnce() -> Vec<f32>,
) -> Result<Tensor> {
    let shape = input.shape().to_vec();
    let device = input.device();
    let out = Tensor::from_slice(&values, shape.clone(), device)?;
    record_elementwise(op, input, out, || Tensor::from_slice(&derivative(), shape, device))
}

/// Whether an op on `input` must be recorded on the tape.
pub fn needs_grad(input: &Tensor) -> bool {
    is_autograd_enabled() && input.requires_grad()
}

/// Record `out`, an elementwise function of `input` computed anywhere (a
/// host loop or a device kernel), with [`ElementwiseBackward`].
/// `derivative` gives `d out / d input` (same shape, on `input`'s device)
/// and is only called when the op is recorded.
pub fn record_elementwise(
    op: &'static str,
    input: &Tensor,
    out: Tensor,
    derivative: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    if !needs_grad(input) {
        return Ok(out);
    }
    let deriv = derivative()?;
    let out = out.into_op_output();
    record_operation(
        Box::new(ElementwiseBackward { op }),
        &[input],
        out.autograd_id(),
        vec![deriv],
    );
    Ok(out)
}

/// GELU / SiLU backward on CUDA ([`Tensor::cuda_activation_backward`]):
/// `grad * op'(x)`, the derivative recomputed from the saved input.
#[derive(Clone)]
pub struct ActivationBackward {
    pub op: crate::gpu::GpuActivation,
}

impl BackwardFn for ActivationBackward {
    fn name(&self) -> &'static str {
        match self.op {
            crate::gpu::GpuActivation::Gelu => "gelu_backward",
            crate::gpu::GpuActivation::Silu => "silu_backward",
        }
    }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(saved[0].cuda_activation_backward(grad_output, self.op)?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record `out = op(input)` from [`Tensor::cuda_activation`].
pub fn record_activation(input: &Tensor, out: Tensor, op: crate::gpu::GpuActivation) -> Result<Tensor> {
    if !needs_grad(input) {
        return Ok(out);
    }
    let out = out.into_op_output();
    record_operation(Box::new(ActivationBackward { op }), &[input], out.autograd_id(), vec![input.detach()]);
    Ok(out)
}

/// Softmax backward along `dim`, from the saved output `y = softmax(x)`:
/// `grad_x = y * (grad_y - sum(grad_y * y, dim))`.
#[derive(Clone)]
pub struct SoftmaxBackward {
    /// Non-negative axis (as recorded by `record_softmax`).
    pub dim: i64,
}

impl BackwardFn for SoftmaxBackward {
    fn name(&self) -> &'static str { "softmax_backward" }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let y = &saved[0];
        // Last axis on the GPU: one fused kernel. Other axes, and the CPU,
        // compose the primitive ops below (mul, sum_dim, sub, mul).
        let last = y.shape().len() as i64 - 1;
        if y.device().is_cuda()
            && grad_output.device().is_cuda()
            && (self.dim == last || self.dim == -1)
            && y.dtype() == crate::DType::F32
            && grad_output.dtype() == crate::DType::F32
            && y.shape() == grad_output.shape()
        {
            return Ok(vec![Some(y.cuda_softmax_backward_last_dim(grad_output)?)]);
        }
        let dot = grad_output.mul(y)?.sum_dim(self.dim, true)?;
        let grad = grad_output.sub(&dot)?.mul(y)?;
        Ok(vec![Some(grad)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record a softmax along `dim` (non-negative) whose output `out` was computed
/// on the host. Returns `out` unchanged when no gradient is needed.
pub fn record_softmax(input: &Tensor, out: Tensor, dim: usize) -> Result<Tensor> {
    if !(is_autograd_enabled() && input.requires_grad()) {
        return Ok(out);
    }
    let out = out.into_op_output();
    record_operation(
        Box::new(SoftmaxBackward { dim: dim as i64 }),
        &[input],
        out.autograd_id(),
        vec![out.detach()],
    );
    Ok(out)
}

/// Fused attention softmax backward on CUDA
/// ([`Tensor::cuda_attn_softmax_backward`]): `dx = softmax_backward(y, dy)
/// * f32(scale)` in one launch. Input: `x` (0). Saved: the forward output
/// `y`. The mask gets no gradient. Nothing runs when `x`'s gradient is not
/// needed.
#[derive(Clone)]
pub struct AttnSoftmaxBackward {
    /// The forward's scale, rounded to f32 by the kernel (as `mul_scalar`).
    pub scale: f64,
}

impl BackwardFn for AttnSoftmaxBackward {
    fn name(&self) -> &'static str { "attn_softmax_backward" }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        if !input_needed(needs, 0) {
            return Ok(vec![None]);
        }
        Ok(vec![Some(saved[0].cuda_attn_softmax_backward(grad_output, self.scale)?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record a fused attention softmax whose output `out` came from
/// [`Tensor::cuda_attn_softmax`] on `input` with `scale` and `mask`.
/// Records nothing (returns `out` unchanged) when `input` does not require
/// grad. The mask must not require grad: it gets none (an error if it
/// does, rather than a silently missing gradient).
pub fn record_attn_softmax(input: &Tensor, mask: Option<&Tensor>, scale: f64, out: Tensor) -> Result<Tensor> {
    if mask.is_some_and(|m| m.requires_grad()) {
        return Err(crate::FerrumError::InvalidShape {
            message: "attn_softmax: the fused kernel gives the mask no gradient; it must not require grad".into(),
        });
    }
    if !(is_autograd_enabled() && input.requires_grad()) {
        return Ok(out);
    }
    let out = out.into_op_output();
    record_operation(Box::new(AttnSoftmaxBackward { scale }), &[input], out.autograd_id(), vec![out.detach()]);
    Ok(out)
}

/// Fused rotary embedding backward on CUDA ([`Tensor::cuda_rope`] with
/// `backward`): `dx = dy*cos + rot^T(dy*sin)`. Input: `x` (0). Saved: the
/// `cos` and `sin` tables, which get no gradient. One launch, and none when
/// `x`'s gradient is not needed.
#[derive(Clone)]
pub struct RopeBackward;

impl BackwardFn for RopeBackward {
    fn name(&self) -> &'static str { "rope_backward" }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        if !input_needed(needs, 0) {
            return Ok(vec![None]);
        }
        Ok(vec![Some(grad_output.cuda_rope(&saved[0], &saved[1], true)?)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record a fused rotary embedding whose output `out` came from
/// [`Tensor::cuda_rope`] on `input` with the tables `cos` and `sin`.
/// Records nothing (returns `out` unchanged) when `input` does not require
/// grad. The tables must not require grad: they get none (an error if they
/// do, rather than a silently missing gradient).
pub fn record_rope(input: &Tensor, cos: &Tensor, sin: &Tensor, out: Tensor) -> Result<Tensor> {
    if cos.requires_grad() || sin.requires_grad() {
        return Err(crate::FerrumError::InvalidShape { message: "rope: the fused kernel gives cos and sin no gradient; they must not require grad".into() });
    }
    if !(is_autograd_enabled() && input.requires_grad()) {
        return Ok(out);
    }
    let out = out.into_op_output();
    record_operation(Box::new(RopeBackward), &[input], out.autograd_id(), vec![cos.detach(), sin.detach()]);
    Ok(out)
}

/// Fused RMSNorm backward on CUDA ([`Tensor::cuda_rms_norm_backward`]).
/// Inputs: the norm input `x` (0) and the weight (1). Saved: `x`, the
/// weight and the forward's per-row `rstd`. Only the gradients of inputs
/// that require grad are computed: without the weight's, dw (and its
/// second launch) is skipped; without x's, dx is not written.
#[derive(Clone)]
pub struct RmsNormBackward;

impl BackwardFn for RmsNormBackward {
    fn name(&self) -> &'static str { "rms_norm_backward" }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.backward_needed(saved, grad_output, &[])
    }

    fn backward_needed(&self, saved: &[Tensor], grad_output: &Tensor, needs: &[bool]) -> Result<Vec<Option<Tensor>>> {
        let (dx, dw) = saved[0].cuda_rms_norm_backward(
            &saved[1],
            &saved[2],
            grad_output,
            input_needed(needs, 0),
            input_needed(needs, 1),
        )?;
        Ok(vec![dx, dw])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record a fused RMSNorm whose output `out` and per-row `rstd` came from
/// [`Tensor::cuda_rms_norm`] on `input` and `weight`. Returns `out`
/// unchanged when neither input requires grad.
pub fn record_rms_norm(input: &Tensor, weight: &Tensor, out: Tensor, rstd: Tensor) -> Result<Tensor> {
    if !(is_autograd_enabled() && (input.requires_grad() || weight.requires_grad())) {
        return Ok(out);
    }
    let out = out.into_op_output();
    record_operation(
        Box::new(RmsNormBackward),
        &[input, weight],
        out.autograd_id(),
        vec![input.detach(), weight.detach(), rstd],
    );
    Ok(out)
}

/// Log-softmax backward along `dim`, from the saved output `y = log_softmax(x)`:
/// `grad_x = grad_y - exp(y) * sum(grad_y, dim)`.
///
/// `exp(y)` is the softmax, recovered without dividing by anything, so the
/// gradient stays finite even where the softmax underflows to 0.
#[derive(Clone)]
pub struct LogSoftmaxBackward {
    pub dim: i64,
}

impl BackwardFn for LogSoftmaxBackward {
    fn name(&self) -> &'static str { "log_softmax_backward" }

    fn backward(&self, saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let softmax = saved[0].exp()?;
        let total = grad_output.sum_dim(self.dim, true)?;
        let grad = grad_output.sub(&softmax.mul(&total)?)?;
        Ok(vec![Some(grad)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record a log-softmax along `dim` (non-negative) whose output `out` was
/// computed on the host. Returns `out` unchanged when no gradient is needed.
pub fn record_log_softmax(input: &Tensor, out: Tensor, dim: usize) -> Result<Tensor> {
    if !(is_autograd_enabled() && input.requires_grad()) {
        return Ok(out);
    }
    let out = out.into_op_output();
    record_operation(
        Box::new(LogSoftmaxBackward { dim: dim as i64 }),
        &[input],
        out.autograd_id(),
        vec![out.detach()],
    );
    Ok(out)
}

/// Embedding backward: scatter-add each output row's gradient into the row of
/// the weight it was looked up from. Rows never looked up, and the padding row,
/// get a zero gradient (as in PyTorch).
#[derive(Clone)]
pub struct EmbeddingBackward {
    /// Row of the weight used for each output row, in output order.
    pub indices: Arc<Vec<usize>>,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
    pub padding_idx: Option<usize>,
    /// The same indices as an I64 tensor on the GPU, when the lookup ran
    /// there: the gradient is then scattered by a kernel and `indices` is
    /// empty.
    pub device_indices: Option<Tensor>,
}

impl EmbeddingBackward {
    fn scatter<T: Copy + Default + std::ops::AddAssign>(&self, grad: &[T]) -> Vec<T> {
        let dim = self.embedding_dim;
        let mut out = vec![T::default(); self.num_embeddings * dim];
        for (row, &idx) in self.indices.iter().enumerate() {
            if self.padding_idx == Some(idx) {
                continue;
            }
            let dst = &mut out[idx * dim..(idx + 1) * dim];
            for (d, &g) in dst.iter_mut().zip(&grad[row * dim..(row + 1) * dim]) {
                *d += g;
            }
        }
        out
    }
}

impl BackwardFn for EmbeddingBackward {
    fn name(&self) -> &'static str { "embedding_backward" }

    fn backward(&self, _saved: &[Tensor], grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        if let Some(idx) = &self.device_indices {
            let grad = Tensor::cuda_embedding_backward(grad_output, idx, self.num_embeddings, self.padding_idx)?;
            return Ok(vec![Some(grad)]);
        }
        let shape = [self.num_embeddings, self.embedding_dim];
        let grad = match grad_output.dtype() {
            crate::DType::F32 => {
                Tensor::from_slice(&self.scatter(&grad_output.to_vec::<f32>()?), shape, grad_output.device())?
            }
            crate::DType::F64 => {
                Tensor::from_slice(&self.scatter(&grad_output.to_vec::<f64>()?), shape, grad_output.device())?
            }
            dtype => {
                return Err(crate::FerrumError::UnsupportedDType { operation: "embedding_backward", dtype })
            }
        };
        Ok(vec![Some(grad)])
    }

    fn clone_box(&self) -> Box<dyn BackwardFn> {
        Box::new(self.clone())
    }
}

/// Record an embedding lookup whose output `out` (shape `[*indices, dim]`) was
/// gathered on the host from `weight` (`[num_embeddings, dim]`). Returns `out`
/// unchanged when the weight needs no gradient.
pub fn record_embedding(
    weight: &Tensor,
    out: Tensor,
    indices: Vec<usize>,
    padding_idx: Option<usize>,
) -> Result<Tensor> {
    if !(is_autograd_enabled() && weight.requires_grad()) {
        return Ok(out);
    }
    let shape = weight.shape();
    let out = out.into_op_output();
    record_operation(
        Box::new(EmbeddingBackward {
            indices: Arc::new(indices),
            num_embeddings: shape[0],
            embedding_dim: shape[1],
            padding_idx,
            device_indices: None,
        }),
        &[weight],
        out.autograd_id(),
        vec![],
    );
    Ok(out)
}

/// Record an embedding lookup that ran on the GPU: `indices` is the I64
/// index tensor on the weight's device, and the backward scatters on the
/// device too.
pub fn record_embedding_on_device(
    weight: &Tensor,
    out: Tensor,
    indices: Tensor,
    padding_idx: Option<usize>,
) -> Result<Tensor> {
    if !needs_grad(weight) {
        return Ok(out);
    }
    let shape = weight.shape();
    let out = out.into_op_output();
    record_operation(
        Box::new(EmbeddingBackward {
            indices: Arc::new(Vec::new()),
            num_embeddings: shape[0],
            embedding_dim: shape[1],
            padding_idx,
            device_indices: Some(indices),
        }),
        &[weight],
        out.autograd_id(),
        vec![],
    );
    Ok(out)
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/// Reduce gradient to match target shape (for broadcasting).
fn reduce_to_shape(grad: &Tensor, target_shape: &Shape) -> Result<Tensor> {
    let grad_shape = grad.shape_obj();
    
    // If shapes already match, return as-is
    if grad_shape == target_shape {
        return Ok(grad.clone());
    }
    
    let grad_dims = grad_shape.dims();
    let target_dims = target_shape.dims();
    
    // Handle scalar target case - sum everything
    if target_dims.is_empty() {
        return grad.sum();
    }
    
    // If gradient is scalar, broadcast it up to target shape
    if grad_dims.is_empty() {
        return grad.expand(target_shape.clone());
    }
    
    // For shapes with same number of dimensions but different sizes due to broadcasting,
    // we need to sum along the broadcast dimensions
    let mut result = grad.clone();
    
    // Handle extra leading dimensions in gradient
    let offset = grad_dims.len().saturating_sub(target_dims.len());
    
    // Sum over extra leading dimensions one at a time
    for _ in 0..offset {
        // Sum over the leading axis, then drop it: sum_along_axis keeps the
        // dimension, so without dropping it the next pass would sum a size-1 axis.
        result = sum_along_axis(&result, 0)?;
        let rest: Vec<usize> = result.shape()[1..].to_vec();
        result = result.reshape(rest)?;
    }
    
    // Now handle dimensions that were broadcast (size 1 in target)
    let result_dims = result.shape();
    if result_dims.len() == target_dims.len() {
        // Sum along dimensions where target has size 1 but result doesn't
        for i in (0..target_dims.len()).rev() {
            if target_dims[i] == 1 && result.shape()[i] != 1 {
                result = sum_along_axis(&result, i)?;
            }
        }
    }
    
    // Final check - if shapes still don't match, try reshape
    if result.shape() != target_dims && result.numel() == target_shape.numel() {
        result = result.reshape(target_shape.clone())?;
    }
    
    Ok(result)
}

/// Sum along a specific axis, keeping dimensions.
fn sum_along_axis(tensor: &Tensor, axis: usize) -> Result<Tensor> {
    use crate::dtype::DType;
    use crate::shape::Shape;
    
    let shape = tensor.shape();
    if axis >= shape.len() {
        return Err(crate::error::FerrumError::InvalidShape {
            message: format!("axis {} out of bounds for shape {:?}", axis, shape),
        });
    }
    
    // Calculate output shape with dimension at axis reduced to 1
    let mut new_shape: Vec<usize> = shape.to_vec();
    new_shape[axis] = 1;
    let new_shape = Shape::from(new_shape);
    
    // Calculate strides for iteration
    let pre_axis_size: usize = shape[..axis].iter().product();
    let axis_size = shape[axis];
    let post_axis_size: usize = shape[axis + 1..].iter().product();
    if post_axis_size == 0 || pre_axis_size == 0 {
        // Handle edge case of empty dimensions
        return tensor.reshape(new_shape);
    }
    if tensor.device().is_cuda() {
        // Stay on the device (reduce_dim kernel) instead of the host loop below.
        return tensor.sum_dim(axis as i64, true);
    }
    
    match tensor.dtype() {
        DType::F32 => {
            let src = tensor.to_vec::<f32>()?;
            let mut dst = vec![0.0f32; pre_axis_size * post_axis_size];
            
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
            
            Tensor::from_slice(&dst, new_shape, tensor.device())
        }
        DType::F64 => {
            let src = tensor.to_vec::<f64>()?;
            let mut dst = vec![0.0f64; pre_axis_size * post_axis_size];
            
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
            
            Tensor::from_slice(&dst, new_shape, tensor.device())
        }
        _ => {
            Err(crate::error::FerrumError::UnsupportedDType {
                operation: "sum_along_axis",
                dtype: tensor.dtype(),
            })
        }
    }
}
