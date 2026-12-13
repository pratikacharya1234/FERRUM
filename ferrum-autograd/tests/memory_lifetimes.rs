//! What the tape keeps alive, and until when.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::autograd_ops::{BackwardFn, DivBackward, MatMulBackward, MulBackward};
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

/// A retained graph gives the same gradient bits, can be used again (adding to
/// `.grad()`), and is freed by a last plain backward.
#[test]
fn retained_graph_can_be_used_again() {
    let run = |retain: usize| -> Result<(Vec<f32>, usize)> {
        GradientTape::with_tape(|tape| {
            let x = leaf(&[0.3, -1.7, 2.9, 0.1]);
            let loss = x.mul(&x)?.reshape(vec![2, 2])?.matmul(&x.exp()?.reshape(vec![2, 2])?)?.sum()?;
            let n = tape.len();
            for _ in 0..retain {
                tape.backward_retain_graph(&loss)?;
                assert_eq!(tape.len(), n);
            }
            if retain != 1 {
                loss.backward()?;
                assert!(tape.is_empty());
            }
            Ok((x.grad().unwrap().to_vec::<f32>()?, n))
        })
    };
    let bits = |v: &[f32], k: f32| v.iter().map(|x| (x * k).to_bits()).collect::<Vec<_>>();
    let once = run(0).unwrap().0;
    assert_eq!(bits(&run(1).unwrap().0, 1.0), bits(&once, 1.0), "retained vs consumed");
    let four = run(3).unwrap().0;
    for (a, b) in four.iter().zip(&once) {
        assert!((a - 4.0 * b).abs() <= 1e-5 * b.abs() * 4.0, "{a} vs 4 x {b}");
    }
}

/// `gradient` answers for leaves and refuses an intermediate result, whose
/// gradient is not kept, instead of returning zeros for it.
#[test]
fn gradient_of_an_intermediate_is_an_error() {
    GradientTape::with_tape(|tape| -> Result<()> {
        let x = leaf(&[1.0, 2.0]);
        let y = x.mul(&x)?;
        for mid in [y.reshape(vec![2, 1])?, y.clone()] {
            let loss = mid.sum()?;
            assert!(tape.gradient(&loss, &[&x, &mid]).unwrap_err().to_string().contains("input 1"));
        }
        let loss = y.sum()?;
        assert_eq!(tape.gradient(&loss, &[&x])?[0].to_vec::<f32>()?, [2.0, 4.0]);
        Ok(())
    })
    .unwrap();
}

/// A product saves an operand only when the other one needs a gradient, and
/// the gradients are those of saving both.
#[test]
fn products_save_only_what_their_backward_reads() {
    let t = |grad: bool, v: f32| {
        Tensor::from_slice(&[v, 2.0, 3.0, 4.0], vec![2, 2], Device::Cpu).unwrap().with_requires_grad(grad)
    };
    let g = t(false, 0.5);
    type Case = (Box<dyn BackwardFn>, Vec<Tensor>);
    let record = |op: usize, a: &Tensor, b: &Tensor| -> Case {
        match op {
            0 => { let (f, s) = MulBackward::record(a, b); (Box::new(f), s) }
            1 => { let (f, s) = MatMulBackward::record(a, b); (Box::new(f), s) }
            _ => { let (f, s) = DivBackward::record(a, b); (Box::new(f), s) }
        }
    };
    for op in 0..3 {
        let (full, saved) = record(op, &t(true, 1.0), &t(true, 5.0));
        assert_eq!(saved.len(), 2);
        let want = full.backward(&saved, &g).unwrap();
        for needs in [[true, false], [false, true]] {
            let (f, saved) = record(op, &t(needs[0], 1.0), &t(needs[1], 5.0));
            assert_eq!(saved.len(), if op == 2 && needs[1] { 2 } else { 1 }, "op {op} {needs:?}");
            let got = f.backward_needed(&saved, &g, &needs).unwrap();
            for i in 0..2 {
                assert_eq!(got[i].is_some(), needs[i]);
                if let Some(x) = &got[i] {
                    assert_eq!(x.to_vec::<f32>().unwrap(), want[i].as_ref().unwrap().to_vec::<f32>().unwrap());
                }
            }
        }
    }
}
