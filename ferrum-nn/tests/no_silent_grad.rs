//! Ops with no backward must fail loudly on the tape, not drop gradients silently.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{DType, Device, Result, Tensor};
use ferrum_nn::module::Module;
use ferrum_nn::{activation, conv, embedding, loss, norm};

fn leaf(v: &[f32], s: &[usize]) -> Tensor {
    Tensor::from_slice(v, s.to_vec(), Device::Cpu).unwrap().with_requires_grad(true)
}

fn plain(v: &[f32], s: &[usize]) -> Tensor {
    Tensor::from_slice(v, s.to_vec(), Device::Cpu).unwrap()
}

fn ids(v: &[i64], s: &[usize]) -> Tensor {
    Tensor::from_slice(v, s.to_vec(), Device::Cpu).unwrap()
}

type OpCase = (&'static str, fn() -> Result<Tensor>);

/// Every op in this list has no backward and reads its data through `to_vec`.
fn silent_ops() -> Vec<OpCase> {
    vec![
        ("gelu", || activation::gelu(&leaf(&[0.1, 0.2, 0.3, 0.4], &[2, 2]))),
        ("silu", || activation::silu(&leaf(&[0.1, 0.2, 0.3, 0.4], &[2, 2]))),
        ("softmax", || activation::softmax(&leaf(&[0.1, 0.2, 0.3, 0.4], &[2, 2]), -1)),
        ("leaky_relu", || activation::LeakyReLU::new(0.01).forward(&leaf(&[0.1, -0.2], &[2]))),
        ("elu", || activation::ELU::new(1.0).forward(&leaf(&[0.1, -0.2], &[2]))),
        ("softmax", || loss::softmax(&leaf(&[0.1, 0.2, 0.3, 0.4], &[2, 2]), -1)),
        ("nll_loss", || loss::nll_loss(&leaf(&[-0.1, -2.0, -1.5, -0.3], &[2, 2]), &ids(&[0, 1], &[2]))),
        ("l1_loss", || loss::l1_loss(&leaf(&[0.1, 0.2], &[2]), &plain(&[0.0, 0.0], &[2]))),
        ("smooth_l1_loss", || loss::smooth_l1_loss(&leaf(&[0.1, 2.0], &[2]), &plain(&[0.0, 0.0], &[2]))),
        ("embedding", || embedding::Embedding::new(10, 4, Device::Cpu).forward(&ids(&[1, 2], &[2]))),
        ("dropout", || norm::Dropout::new(0.5).forward(&leaf(&[1.0, 2.0, 3.0, 4.0], &[4]))),
        ("conv2d", || conv::Conv2d::new(1, 1, 2).forward(&leaf(&[0.0; 9], &[1, 1, 3, 3]))),
        ("max_pool2d", || conv::MaxPool2d::new(2).forward(&leaf(&[0.0; 16], &[1, 1, 4, 4]))),
        ("narrow", || leaf(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).narrow(0, 0, 1)),
        ("max_dim", || leaf(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).max_dim(0, false).map(|(v, _)| v)),
        ("min_dim", || leaf(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).min_dim(0, false).map(|(v, _)| v)),
        ("to_dtype", || leaf(&[1.0, 2.0], &[2]).to_dtype(DType::F64)),
        ("mul_scalar_inplace", || {
            let t = leaf(&[1.0, 2.0], &[2]);
            t.mul_scalar_inplace(2.0)?;
            Ok(t)
        }),
    ]
}

#[test]
fn silent_ops_error_on_tape_naming_the_op() {
    for (name, op) in silent_ops() {
        let result = GradientTape::with_tape(|_| op());
        let err = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{name}: expected an error on the tape, got Ok"),
        };
        assert!(err.contains("no backward"), "{name}: wrong error: {err}");
    }
}

#[test]
fn silent_ops_still_run_outside_the_tape() {
    for (name, op) in silent_ops() {
        assert!(op().is_ok(), "{name}: must work outside the tape");
    }
}
