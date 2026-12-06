//! Quantized layers are inference-only: they must error when a gradient is needed
//! and must still run outside the tape.

use ferrum_autograd::tape::GradientTape;
use ferrum_core::{Device, Result, Tensor};
use ferrum_optim::quantize::{CalibrationStats, QuantizedConv2d, QuantizedLinear};

fn cpu(v: &[f32], s: &[usize], grad: bool) -> Tensor {
    let x = Tensor::from_slice(v, s.to_vec(), Device::Cpu).unwrap();
    if grad { x.with_requires_grad(true) } else { x }
}

fn layer() -> QuantizedLinear {
    let w = cpu(&[0.5, -1.0, 0.25, 1.5, 0.75, -0.5], &[2, 3], false);
    let stats_in = CalibrationStats::from_data(&[-2.0, 2.0]);
    let stats_out = CalibrationStats::from_data(&[-4.0, 4.0]);
    QuantizedLinear::from_linear(&w, None, stats_in, stats_out).unwrap()
}

#[test]
fn quantized_linear_runs_outside_tape() {
    // FP32 reference: x @ W^T with W = [[0.5,-1,0.25],[1.5,0.75,-0.5]], x = [1, 0.5, -1]
    // gives [-0.25, 2.375]. The 8-bit quantization step is 4/255 for the input range
    // [-2, 2] and 2.5/255 for the weights, so the error stays well under 0.05.
    let y = layer().forward(&cpu(&[1.0, 0.5, -1.0], &[1, 3], false)).unwrap();
    assert_eq!(y.shape(), &[1, 2]);
    let got = y.to_vec::<f32>().unwrap();
    for (g, w) in got.iter().zip([-0.25f32, 2.375]) {
        assert!((g - w).abs() < 0.05, "quantized output {got:?}, want [-0.25, 2.375]");
    }
}

#[test]
fn quantized_linear_errors_when_gradient_needed() {
    let l = layer();
    let result = GradientTape::with_tape(|_| -> Result<Tensor> {
        l.forward(&cpu(&[1.0, 0.5, -1.0], &[1, 3], true))
    });
    let err = match result {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected an error on the tape"),
    };
    assert!(err.contains("no backward"), "wrong error: {err}");
}

#[test]
fn quantized_linear_errors_when_bias_gradient_is_needed() {
    let w = cpu(&[0.5, -1.0, 0.25, 1.5, 0.75, -0.5], &[2, 3], false);
    let bias = cpu(&[0.0, 0.0], &[2], true);
    let stats_in = CalibrationStats::from_data(&[-2.0, 2.0]);
    let stats_out = CalibrationStats::from_data(&[-4.0, 4.0]);
    let layer = QuantizedLinear::from_linear(&w, Some(&bias), stats_in, stats_out).unwrap();
    let result = GradientTape::with_tape(|_| -> Result<Tensor> {
        layer.forward(&cpu(&[1.0, 0.5, -1.0], &[1, 3], false))
    });
    assert!(result.unwrap_err().to_string().contains("no backward"));
}

#[test]
fn quantized_conv2d_errors_when_bias_gradient_is_needed() {
    let w = cpu(&[1.0], &[1, 1, 1, 1], false);
    let bias = cpu(&[0.0], &[1], true);
    let stats_in = CalibrationStats::from_data(&[-2.0, 2.0]);
    let stats_out = CalibrationStats::from_data(&[-4.0, 4.0]);
    let layer = QuantizedConv2d::from_conv2d(&w, Some(&bias), 1, 0, 1, 1, stats_in, stats_out).unwrap();
    let result = GradientTape::with_tape(|_| -> Result<Tensor> {
        layer.forward(&cpu(&[1.0, 0.5, -1.0, 0.0], &[1, 1, 2, 2], false))
    });
    assert!(result.unwrap_err().to_string().contains("no backward"));
}
