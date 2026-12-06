//! The same computation must give bit-identical gradients every time. Before
//! 0.5.0 the backward pass visited nodes in HashMap order, which changes
//! between graphs, so the order in which several gradients reaching one
//! tensor were summed changed too, and float addition is not associative.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};

/// `x` feeds three products whose gradients are 1e8, 1 and -1e8: summed in
/// one order the 1 is lost (f32), in another it survives.
fn grad_bits() -> Vec<u32> {
    GradientTape::with_tape(|_| -> Result<Vec<u32>> {
        let x = Tensor::from_slice(&[0.5f32, -1.25], vec![2], Device::Cpu)?.with_requires_grad(true);
        let c = |v: f32| Tensor::from_slice(&[v, v], vec![2], Device::Cpu);
        let y = x.mul(&c(1e8)?)?.add(&x.mul(&c(1.0)?)?)?.add(&x.mul(&c(-1e8)?)?)?;
        y.sum()?.backward()?;
        Ok(x.grad().unwrap().to_vec::<f32>()?.into_iter().map(f32::to_bits).collect())
    })
    .unwrap()
}

#[test]
fn repeated_backward_gives_identical_gradients() {
    let first = grad_bits();
    for i in 0..50 {
        assert_eq!(grad_bits(), first, "run {i} differs from run 0");
    }
}
