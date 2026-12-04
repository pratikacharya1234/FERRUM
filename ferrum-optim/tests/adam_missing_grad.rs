//! Adam must not skip a trainable parameter silently when it has no gradient.

use ferrum_core::{DType, Device, Tensor};
use ferrum_optim::adam::{Adam, AdamConfig};
use ferrum_optim::optimizer::Optimizer;

fn param(v: f32) -> Tensor {
    Tensor::from_slice(&[v], [1], Device::Cpu).unwrap().with_requires_grad(true)
}

#[test]
fn trainable_param_without_grad_is_an_error() {
    let p = param(1.0);
    let mut opt = Adam::new(vec![p.clone()], AdamConfig::new(0.1));
    let err = opt.step().expect_err("missing gradient must fail");
    assert!(err.to_string().contains("requires grad but has no gradient"), "{err}");
    // The check runs before any update, so the value is untouched.
    assert_eq!(p.to_vec::<f32>().unwrap(), vec![1.0]);
}

#[test]
fn frozen_param_is_opted_out() {
    let trainable = param(1.0);
    let mut frozen = param(5.0);
    frozen.set_requires_grad(false);
    trainable.set_grad(Some(Tensor::ones([1], DType::F32, Device::Cpu)));
    let mut opt = Adam::new(vec![trainable.clone(), frozen.clone()], AdamConfig::new(0.1));
    opt.step().expect("frozen parameter with no grad is allowed");
    assert!(trainable.to_vec::<f32>().unwrap()[0] < 1.0, "trainable param should update");
    assert_eq!(frozen.to_vec::<f32>().unwrap(), vec![5.0]);
}
