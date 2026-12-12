//! What the tape keeps alive, and until when.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{AutogradTensor, Device, Result, Tensor};

fn leaf(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, vec![v.len()], Device::Cpu).unwrap().with_requires_grad(true)
}

/// Backward empties the graph, and only leaves keep a gradient (a view of an
/// intermediate used to keep one too).
#[test]
fn backward_frees_nodes_and_intermediate_gradients() {
    GradientTape::with_tape(|tape| -> Result<()> {
        let x = leaf(&[1.0, 2.0, 3.0, 4.0]);
        let view = x.mul(&x)?.reshape(vec![2, 2])?;
        let loss = view.exp()?.sum()?;
        assert!(!tape.is_empty());
        loss.backward()?;
        assert!(tape.is_empty(), "{} nodes left", tape.len());
        assert!(view.grad().is_none());
        let want: Vec<f32> = [1.0f32, 2.0, 3.0, 4.0].iter().map(|v| 2.0 * v * (v * v).exp()).collect();
        for (g, w) in x.grad().unwrap().to_vec::<f32>()?.iter().zip(want) {
            assert!((g - w).abs() <= 1e-5 * w.abs(), "{g} vs {w}");
        }
        Ok(())
    })
    .unwrap();
}

/// A second backward through consumed nodes is an error and changes no
/// gradient; an independent loss on the same tape still works.
#[test]
fn second_backward_errors_and_independent_losses_accumulate() {
    GradientTape::with_tape(|_| -> Result<()> {
        let x = leaf(&[1.0, 2.0]);
        let shared = x.mul(&x)?;
        let (a, b) = (shared.sum()?, shared.exp()?.sum()?);
        let other = x.mul_scalar(3.0)?.sum()?;
        a.backward()?;
        assert_eq!(x.grad().unwrap().to_vec::<f32>()?, [2.0, 4.0]);
        for again in [&a, &b] {
            let err = again.backward().unwrap_err().to_string();
            assert!(err.contains("already consumed"), "{err}");
            assert_eq!(x.grad().unwrap().to_vec::<f32>()?, [2.0, 4.0]);
        }
        other.backward()?;
        assert_eq!(x.grad().unwrap().to_vec::<f32>()?, [5.0, 7.0]);
        Ok(())
    })
    .unwrap();
}
