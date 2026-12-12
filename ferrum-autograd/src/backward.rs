//! Backward pass implementation for automatic differentiation.
//!
//! This module implements the core backward algorithm that traverses
//! the computation graph in reverse topological order.

use std::collections::HashMap;

use ferrum_core::{Result, Tensor};

use crate::graph::{ComputationGraph, Node, NodeId};

/// Compute gradients via reverse-mode automatic differentiation.
///
/// This function implements backpropagation by:
/// 1. Starting from the output with gradient = 1
/// 2. Traversing nodes in reverse topological order
/// 3. Accumulating gradients for nodes with multiple outputs
/// 4. Storing gradients in the leaves that require them
///
/// The nodes `output` depends on are consumed: each node, the tensors it saved
/// and the gradient of its output are freed once its backward has run. Only
/// leaves keep a gradient, and a second backward through the same nodes is an
/// error. Nodes `output` does not depend on stay in the graph. `retain_graph`
/// keeps the nodes and what they saved, so backward can run through them again;
/// the gradients are the same either way.
///
/// # Arguments
///
/// * `output` - The scalar loss tensor
/// * `graph` - The computation graph recorded during forward pass
///
/// # Algorithm
///
/// ```text
/// grad_table[output] = 1.0
/// for node in reverse_topological_order(graph):
///     grad_output = grad_table[node.output]
///     grad_inputs = node.backward(grad_output)
///     for (input, grad_input) in zip(node.inputs, grad_inputs):
///         grad_table[input] += grad_input
/// ```
pub fn backward(output: &Tensor, graph: &ComputationGraph, retain_graph: bool) -> Result<()> {
    // Disable autograd during backward pass to prevent recording gradient operations
    let _guard = ferrum_core::autograd_ops::NoGradGuard::new();

    // Verify output is scalar
    if output.numel() != 1 {
        return Err(ferrum_core::FerrumError::InvalidShape {
            message: format!(
                "backward() expects scalar output, got shape {:?}",
                output.shape()
            ),
        });
    }

    let Some(root) = graph.get_node_for_tensor(output.autograd_id()) else {
        // `output` was not produced by a recorded op (e.g. it is a leaf).
        if output.requires_grad() && !graph.is_empty() {
            output.set_grad(Some(Tensor::ones(output.shape_obj().clone(), output.dtype(), output.device())));
        }
        return Ok(());
    };

    // Take the nodes `output` depends on out of the graph: each is dropped,
    // with the tensors it saved, as soon as its backward has run. Ids
    // increase in creation order and an input's producer is always older, so
    // decreasing id is a reverse topological order, and the same one on every
    // run (the order decides how gradients reaching one tensor are summed).
    let mut nodes = graph.take_ancestors(root, retain_graph)?;

    // Gradient of each node's output, removed when the node consumes it.
    let mut grad_table: HashMap<NodeId, Tensor> = HashMap::new();
    grad_table.insert(root, Tensor::ones(output.shape_obj().clone(), output.dtype(), output.device()));

    while let Some((id, node)) = nodes.pop_last() {
        let Some(grad_output) = grad_table.remove(&id) else {
            continue; // No gradient to propagate
        };
        // Attribute this node's GPU calls, gradient accumulation included,
        // to the layer that recorded it.
        let _scope = ferrum_core::gpu::layer_scope(node.scope);

        // Compute gradients for the inputs that require grad; an input
        // that does not (a constant: RoPE tables, mask, rotation) gets none.
        let input_grads = node.backward_needed(&grad_output)?;
        if input_grads.len() != node.needs_grad.len() && !node.needs_grad.is_empty() {
            return Err(ferrum_core::FerrumError::AutogradError {
                message: format!(
                    "{}: backward returned {} gradients for {} inputs",
                    node.function.name(),
                    input_grads.len(),
                    node.needs_grad.len()
                ),
            });
        }

        // This node is done: free its output's gradient and what it saved
        // before the sums below allocate.
        drop(grad_output);
        let Node { leaf_inputs, input_node_ids, .. } = node;

        // Route each input gradient by position: to the node that produced
        // the input, or, for a leaf, to its `.grad()`. Intermediate results
        // do not keep a gradient.
        for (i, grad) in input_grads.into_iter().enumerate() {
            let Some(grad) = grad else { continue };
            if let Some(Some(input_id)) = input_node_ids.get(i) {
                let sum = match grad_table.remove(input_id) {
                    Some(existing) => existing.add(&grad)?,
                    None => grad,
                };
                grad_table.insert(*input_id, sum);
            } else if let Some(Some(leaf)) = leaf_inputs.get(i) {
                let sum = match leaf.grad() {
                    Some(existing) => existing.add(&grad)?,
                    None => grad,
                };
                leaf.set_grad(Some(sum));
            }
        }
    }

    Ok(())
}

/// Gradient checker for testing backward implementations.
///
/// Uses finite differences to numerically verify analytical gradients.
pub struct GradChecker {
    /// Step size for finite differences.
    epsilon: f64,
    /// Relative tolerance for comparison.
    rtol: f64,
    /// Absolute tolerance for comparison.
    atol: f64,
}

impl GradChecker {
    /// Create a new gradient checker with default tolerances.
    pub fn new() -> Self {
        Self {
            epsilon: 1e-5,
            rtol: 1e-3,
            atol: 1e-5,
        }
    }

    /// Set the finite difference step size.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Set the relative tolerance.
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Set the absolute tolerance.
    pub fn with_atol(mut self, atol: f64) -> Self {
        self.atol = atol;
        self
    }

    /// Check gradient of a scalar function at a point.
    ///
    /// # Arguments
    ///
    /// * `f` - Function that takes a tensor and returns a scalar
    /// * `x` - Point to check gradient at
    /// * `analytical_grad` - The analytically computed gradient
    ///
    /// # Returns
    ///
    /// `true` if gradients match within tolerance, `false` otherwise.
    pub fn check<F>(&self, f: F, x: &Tensor, analytical_grad: &Tensor) -> Result<bool>
    where
        F: Fn(&Tensor) -> Result<Tensor>,
    {
        let x_data = x.to_vec::<f32>()?;
        let analytical_data = analytical_grad.to_vec::<f32>()?;
        let mut numerical_data = vec![0.0f32; x_data.len()];

        // Compute numerical gradient via central differences
        for i in 0..x_data.len() {
            // f(x + eps)
            let mut x_plus = x_data.clone();
            x_plus[i] += self.epsilon as f32;
            let x_plus_tensor = Tensor::from_slice(&x_plus, x.shape(), x.device())?;
            let f_plus = f(&x_plus_tensor)?.item()?;

            // f(x - eps)
            let mut x_minus = x_data.clone();
            x_minus[i] -= self.epsilon as f32;
            let x_minus_tensor = Tensor::from_slice(&x_minus, x.shape(), x.device())?;
            let f_minus = f(&x_minus_tensor)?.item()?;

            // Central difference
            numerical_data[i] = ((f_plus - f_minus) / (2.0 * self.epsilon)) as f32;
        }

        // Compare numerical and analytical gradients
        for (n, a) in numerical_data.iter().zip(analytical_data.iter()) {
            let diff = (n - a).abs();
            let tol = self.atol as f32 + self.rtol as f32 * a.abs();
            if diff > tol {
                eprintln!(
                    "Gradient mismatch: numerical={}, analytical={}, diff={}",
                    n, a, diff
                );
                return Ok(false);
            }
        }

        Ok(true)
    }
}

impl Default for GradChecker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_core::Device;

    #[test]
    fn test_grad_checker_quadratic() {
        // f(x) = x^2, f'(x) = 2x
        // Use larger tolerance for finite differences
        let checker = GradChecker::new().with_rtol(1e-2).with_atol(1e-3);

        let x = Tensor::from_slice(&[2.0f32], [1], Device::Cpu).unwrap();
        let grad = Tensor::from_slice(&[4.0f32], [1], Device::Cpu).unwrap(); // 2 * 2 = 4

        let result = checker
            .check(|t| t.pow(2.0)?.sum(), &x, &grad)
            .unwrap();

        assert!(result);
    }

    #[test]
    fn test_grad_checker_exp() {
        // f(x) = exp(x), f'(x) = exp(x)
        // Use larger tolerance for finite differences
        let checker = GradChecker::new().with_rtol(1e-2).with_atol(1e-3);

        let x = Tensor::from_slice(&[1.0f32], [1], Device::Cpu).unwrap();
        let grad = Tensor::from_slice(&[std::f32::consts::E], [1], Device::Cpu).unwrap();

        let result = checker.check(|t| t.exp()?.sum(), &x, &grad).unwrap();

        assert!(result);
    }
}
