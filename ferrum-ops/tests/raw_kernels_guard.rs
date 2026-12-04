//! Raw matmul kernels build tensors without recording on the tape. They must give
//! the same values as `Tensor::matmul` and must error when a gradient is needed.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{Device, Result, Tensor};
use ferrum_ops::matmul::{matmul_parallel, matmul_tiled};

fn t(v: &[f32], s: &[usize], grad: bool) -> Tensor {
    let x = Tensor::from_slice(v, s.to_vec(), Device::Cpu).unwrap();
    if grad { x.with_requires_grad(true) } else { x }
}

const A: [f32; 6] = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75];
const B: [f32; 6] = [1.0, 2.0, -0.5, 0.25, 3.0, -1.5];

#[test]
fn raw_kernels_match_matmul_outside_tape() {
    let want = t(&A, &[2, 3], false).matmul(&t(&B, &[3, 2], false)).unwrap().to_vec::<f32>().unwrap();
    for (name, got) in [
        ("tiled", matmul_tiled(&t(&A, &[2, 3], false), &t(&B, &[3, 2], false)).unwrap()),
        ("parallel", matmul_parallel(&t(&A, &[2, 3], false), &t(&B, &[3, 2], false)).unwrap()),
    ] {
        assert_eq!(got.to_vec::<f32>().unwrap(), want, "{name}");
    }
}

#[test]
fn raw_kernels_error_when_gradient_needed() {
    for name in ["tiled", "parallel"] {
        let result = GradientTape::with_tape(|_| -> Result<Tensor> {
            let a = t(&A, &[2, 3], true);
            let b = t(&B, &[3, 2], false);
            if name == "tiled" { matmul_tiled(&a, &b) } else { matmul_parallel(&a, &b) }
        });
        let err = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{name}: expected an error on the tape"),
        };
        assert!(err.contains("no backward"), "{name}: wrong error: {err}");
    }
}
