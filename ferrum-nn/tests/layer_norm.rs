//! LayerNorm against hand-checked float64 reference values.
//! Reference: each row normalized over its last dim; eps = 1e-5.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::AutogradTensor;
use ferrum_core::{Device, Tensor};
use ferrum_nn::module::Module;
use ferrum_nn::norm::layer_norm;
use ferrum_nn::transformer::LayerNorm;

const X: [f32; 6] = [1.0, 2.0, 3.0, 101.0, 102.0, 103.0];

fn t(v: &[f32], s: &[usize], grad: bool) -> Tensor {
    let x = Tensor::from_slice(v, s.to_vec(), Device::Cpu).unwrap();
    if grad { x.with_requires_grad(true) } else { x }
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < tol, "{what}: got {got:?}, want {want:?}");
    }
}

#[test]
fn uniform_weight_sum_loss() {
    // Output rows are both [-1.224736, 0, 1.224736].
    let x = t(&X, &[2, 3], true);
    let w = t(&[1.0, 1.0, 1.0], &[3], true);
    let b = t(&[0.0, 0.0, 0.0], &[3], true);
    GradientTape::with_tape(|_| -> ferrum_core::Result<()> {
        let y = layer_norm(&x, &w, &b, 1e-5)?;
        assert_close(
            &y.to_vec::<f32>()?,
            &[-1.224736, 0.0, 1.224736, -1.224736, 0.0, 1.224736],
            1e-4,
            "output",
        );
        y.sum()?.backward()
    }).unwrap();
    // Sum loss: input grad is zero (normalized rows sum to zero).
    assert_close(&x.grad().unwrap().to_vec::<f32>().unwrap(), &[0.0; 6], 1e-4, "dx");
    assert_close(&w.grad().unwrap().to_vec::<f32>().unwrap(), &[-2.4495, 0.0, 2.4495], 1e-3, "dw");
    assert_close(&b.grad().unwrap().to_vec::<f32>().unwrap(), &[2.0, 2.0, 2.0], 1e-4, "db");
}

#[test]
fn nonuniform_weight_weighted_loss() {
    // weight [0.5, 2, -1], bias [0.1, -0.2, 0.3], loss = sum(c * y), c = [[1,2,3],[4,5,6]].
    let x = t(&X, &[2, 3], true);
    let w = t(&[0.5, 2.0, -1.0], &[3], true);
    let b = t(&[0.1, -0.2, 0.3], &[3], true);
    let c = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], false);
    GradientTape::with_tape(|_| -> ferrum_core::Result<()> {
        let y = layer_norm(&x, &w, &b, 1e-5)?;
        assert_close(
            &y.to_vec::<f32>()?,
            &[-0.512368, -0.2, -0.924736, -0.512368, -0.2, -0.924736],
            1e-4,
            "output",
        );
        y.mul(&c)?.sum()?.backward()
    }).unwrap();
    assert_close(
        &x.grad().unwrap().to_vec::<f32>().unwrap(),
        &[-2.143255, 4.286575, -2.14332, -4.898869, 9.797885, -4.899016],
        2e-3,
        "dx",
    );
    assert_close(&w.grad().unwrap().to_vec::<f32>().unwrap(), &[-6.12368, 0.0, 11.02262], 1e-3, "dw");
    assert_close(&b.grad().unwrap().to_vec::<f32>().unwrap(), &[5.0, 7.0, 9.0], 1e-4, "db");
}

#[test]
fn transformer_layernorm_module_is_differentiable() {
    let ln = LayerNorm::new(3);
    let x = t(&X, &[2, 3], true);
    GradientTape::with_tape(|_| -> ferrum_core::Result<()> {
        ln.forward(&x)?.sum()?.backward()
    }).unwrap();
    // Parameters get gradients, and the module matches the functional op.
    let params = ln.parameters();
    assert!(params.iter().all(|p| p.grad().is_some()), "weight and bias need grads");
    let y_mod = ln.forward(&t(&X, &[2, 3], false)).unwrap().to_vec::<f32>().unwrap();
    assert_close(&y_mod, &[-1.224736, 0.0, 1.224736, -1.224736, 0.0, 1.224736], 1e-4, "module output");
}
