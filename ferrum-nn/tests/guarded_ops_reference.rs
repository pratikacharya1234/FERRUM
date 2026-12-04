//! Guarded ops: (1) forward values match PyTorch (fixture from
//! `tests/fixtures/gen_guarded_ops_reference.py`), and (2) each op errors when a
//! gradient is needed (it has no backward, so it must not drop the gradient silently).
//! RNN cells are covered in-crate (src/rnn.rs) because they expose no `parameters()`.

use std::collections::HashMap;

use ferrum_autograd::tape::GradientTape;
use ferrum_core::AutogradTensor;
use ferrum_core::{DType, Device, Result, Tensor};
use ferrum_nn::activation::{log_softmax, softmax};
use ferrum_nn::loss;
use ferrum_nn::transformer::PositionalEncoding;
use ferrum_nn::activation::{gelu, silu, ELU, LeakyReLU};
use ferrum_nn::conv::{AdaptiveAvgPool2d, AvgPool2d, Conv1d, Conv2d, MaxPool2d};
use ferrum_nn::embedding::Embedding;
use ferrum_nn::norm::Dropout;
use ferrum_nn::transformer::MultiHeadAttention;
use ferrum_nn::Module;

const REFERENCE: &str = include_str!("fixtures/guarded_ops_reference.txt");
const TOL: f64 = 1e-4;

fn parse() -> HashMap<String, Vec<f64>> {
    REFERENCE
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut parts = l.split_whitespace();
            let key = parts.next().unwrap().to_string();
            (key, parts.map(|p| p.parse::<f64>().unwrap()).collect())
        })
        .collect()
}

fn cpu(v: &[f64], shape: &[usize]) -> Tensor {
    let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    Tensor::from_slice(&f, shape.to_vec(), Device::Cpu).unwrap()
}

/// Overwrite a parameter's values in place (it shares storage with the layer).
fn set(p: &Tensor, v: &[f64]) {
    assert_eq!(p.numel(), v.len(), "parameter length");
    let target = cpu(v, p.shape());
    p.mul_scalar_inplace(0.0).unwrap();
    p.add_inplace(&target).unwrap();
}

fn check(name: &str, got: &[f32], fx: &HashMap<String, Vec<f64>>) {
    let want = &fx[&format!("y_{name}")];
    assert_eq!(got.len(), want.len(), "{name}: length {} want {}", got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (*g as f64 - w).abs() <= TOL * w.abs().max(1.0),
            "{name}[{i}]: got {g}, want {w}"
        );
    }
}

/// The op must error (not silently drop the gradient) when its input requires grad.
fn expect_grad_error<T>(name: &str, x_vals: &[f64], shape: &[usize], op: impl Fn(&Tensor) -> Result<T>) {
    let result = GradientTape::with_tape(|_| -> Result<()> {
        let x = cpu(x_vals, shape).with_requires_grad(true);
        op(&x).map(|_| ())
    });
    match result {
        Err(e) => assert!(e.to_string().contains("no backward"), "{name}: wrong error: {e}"),
        Ok(()) => panic!("{name}: expected an error when a gradient is needed"),
    }
}

// ---------- forward values ----------

#[test]
fn conv_forward_matches_pytorch() {
    let fx = parse();
    let mut c1 = Conv1d::new(2, 3, 3).padding(1);
    for (i, p) in c1.parameters().iter().enumerate() {
        set(p, &fx[&format!("p{i}_conv1d")]);
    }
    let x = cpu(&fx["x_conv1d"], &[2, 2, 5]);
    check("conv1d", &c1.forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);

    let mut c2 = Conv2d::new(2, 2, 3).padding(1);
    for (i, p) in c2.parameters().iter().enumerate() {
        set(p, &fx[&format!("p{i}_conv2d")]);
    }
    let x = cpu(&fx["x_conv2d"], &[1, 2, 4, 4]);
    check("conv2d", &c2.forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
}

#[test]
fn pooling_forward_matches_pytorch() {
    let fx = parse();
    let x = cpu(&fx["x_maxpool"], &[1, 2, 4, 4]);
    check("maxpool", &MaxPool2d::with_stride(3, 1).forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
    let x = cpu(&fx["x_avgpool"], &[1, 2, 4, 4]);
    check("avgpool", &AvgPool2d::new(2).forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
    let x = cpu(&fx["x_adaptive"], &[1, 2, 5, 4]);
    check("adaptive", &AdaptiveAvgPool2d::new((2, 3)).forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
}

#[test]
fn embedding_forward_matches_pytorch() {
    let fx = parse();
    let table = cpu(&fx["p0_embedding"], &[5, 3]);
    let emb = Embedding::from_pretrained(table, false).unwrap();
    let idx: Vec<i64> = fx["x_embedding"].iter().map(|&v| v as i64).collect();
    let indices = Tensor::from_slice(&idx, vec![4], Device::Cpu).unwrap();
    check("embedding", &emb.forward(&indices).unwrap().to_vec::<f32>().unwrap(), &fx);
}

#[test]
fn activation_forward_matches_pytorch() {
    let fx = parse();
    let x = cpu(&fx["x_gelu"], &[2, 3]);
    check("gelu", &gelu(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
    let x = cpu(&fx["x_silu"], &[2, 3]);
    check("silu", &silu(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
    let x = cpu(&fx["x_leaky"], &[2, 3]);
    check("leaky", &LeakyReLU::new(0.1).forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
    let x = cpu(&fx["x_elu"], &[2, 3]);
    check("elu", &ELU::new(1.0).forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
    // Dropout in eval mode is the identity.
    let mut d = Dropout::new(0.5);
    d.eval();
    let x = cpu(&fx["x_gelu"], &[2, 3]);
    check("dropout_eval", &d.forward(&x).unwrap().to_vec::<f32>().unwrap(), &{
        let mut m = fx.clone();
        m.insert("y_dropout_eval".into(), fx["x_gelu"].clone());
        m
    }, );
}

#[test]
fn tensor_guarded_ops_forward_match_pytorch() {
    let fx = parse();
    let x = cpu(&fx["x_narrow"], &[3, 4]);
    check("narrow", &x.narrow(1, 1, 2).unwrap().to_vec::<f32>().unwrap(), &fx);

    let x = cpu(&fx["x_maxdim_values"], &[3, 4]);
    let (v, i) = x.max_dim(1, false).unwrap();
    check("maxdim_values", &v.to_vec::<f32>().unwrap(), &fx);
    check("maxdim_indices", &i.to_vec::<i64>().unwrap().iter().map(|&k| k as f32).collect::<Vec<_>>(), &fx);

    let x = cpu(&fx["x_mindim_values"], &[3, 4]);
    let (v, i) = x.min_dim(0, true).unwrap();
    check("mindim_values", &v.to_vec::<f32>().unwrap(), &fx);
    check("mindim_indices", &i.to_vec::<i64>().unwrap().iter().map(|&k| k as f32).collect::<Vec<_>>(), &fx);

    let x = cpu(&fx["x_to_f64"], &[2, 3]);
    let d = x.to_dtype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    for (g, w) in d.iter().zip(&fx["y_to_f64"]) {
        assert!((g - w).abs() <= TOL * w.abs().max(1.0), "to_f64: got {g}, want {w}");
    }

    let x = cpu(&fx["x_mul_scalar_inplace"], &[2, 3]);
    x.mul_scalar_inplace(2.5).unwrap();
    check("mul_scalar_inplace", &x.to_vec::<f32>().unwrap(), &fx);
}

#[test]
fn positional_encoding_forward_matches_pytorch() {
    let fx = parse();
    let pe = PositionalEncoding::new(4, 5);
    let x = cpu(&fx["x_posenc"], &[2, 3, 4]);
    check("posenc", &pe.forward(&x).unwrap().to_vec::<f32>().unwrap(), &fx);
}

#[test]
fn attention_forward_matches_pytorch() {
    let fx = parse();
    let mha = MultiHeadAttention::new(4, 2);
    // parameters(): q (w, b), k (w, b), v (w, b), out (w, b); Linear weights are [in, out].
    let params = mha.parameters();
    assert_eq!(params.len(), 8, "attention parameter count");
    for (i, p) in params.iter().enumerate() {
        set(p, &fx[&format!("p{i}_attention")]);
    }
    let x = cpu(&fx["x_attention"], &[1, 3, 4]);
    let y = mha.forward_attn(&x, &x, &x, None).unwrap();
    check("attention", &y.to_vec::<f32>().unwrap(), &fx);
}

// ---------- each guarded op errors when a gradient is needed ----------

#[test]
fn guarded_ops_error_when_gradient_needed() {
    let fx = parse();
    let x12 = &fx["x_narrow"]; // [3, 4]
    let x23 = &fx["x_gelu"]; // [2, 3]

    let mut c1 = Conv1d::new(2, 3, 3).padding(1);
    expect_grad_error("conv1d", &fx["x_conv1d"], &[2, 2, 5], |x| c1.forward(x));
    let mut c2 = Conv2d::new(2, 2, 3).padding(1);
    expect_grad_error("conv2d", &fx["x_conv2d"], &[1, 2, 4, 4], |x| c2.forward(x));
    let mp = MaxPool2d::with_stride(3, 1);
    expect_grad_error("maxpool", &fx["x_maxpool"], &[1, 2, 4, 4], |x| mp.forward(x));
    let ap = AvgPool2d::new(2);
    expect_grad_error("avgpool", &fx["x_avgpool"], &[1, 2, 4, 4], |x| ap.forward(x));
    let aa = AdaptiveAvgPool2d::new((2, 3));
    expect_grad_error("adaptive", &fx["x_adaptive"], &[1, 2, 5, 4], |x| aa.forward(x));
    let mha = MultiHeadAttention::new(4, 2);
    expect_grad_error("attention", &fx["x_attention"], &[1, 3, 4], |x| mha.forward_attn(x, x, x, None));

    expect_grad_error("gelu", x23, &[2, 3], gelu);
    expect_grad_error("silu", x23, &[2, 3], silu);
    let leaky = LeakyReLU::new(0.1);
    expect_grad_error("leaky", x23, &[2, 3], |x| leaky.forward(x));
    let elu = ELU::new(1.0);
    expect_grad_error("elu", x23, &[2, 3], |x| elu.forward(x));
    let mut train_drop = Dropout::new(0.5);
    train_drop.train();
    expect_grad_error("dropout_train", x23, &[2, 3], |x| train_drop.forward(x));

    expect_grad_error("narrow", x12, &[3, 4], |x| x.narrow(1, 1, 2));
    expect_grad_error("max_dim", x12, &[3, 4], |x| x.max_dim(1, false));
    expect_grad_error("min_dim", x12, &[3, 4], |x| x.min_dim(0, true));
    expect_grad_error("to_dtype", x12, &[3, 4], |x| x.to_dtype(DType::F64));
    expect_grad_error("mul_scalar_inplace", x12, &[3, 4], |x| x.mul_scalar_inplace(2.0));
    // to_device to the same device is an identity that keeps the autograd id, so the
    // gradient still reaches the leaf (not dropped). The CPU -> CUDA path is guarded
    // before its upload; it cannot run without CUDA, so it is not tested here.
    let dx = GradientTape::with_tape(|_| -> Result<Vec<f32>> {
        let x = cpu(x12, &[3, 4]).with_requires_grad(true);
        let y = x.to_device(Device::Cpu)?.mul_scalar(3.0)?.sum()?;
        y.backward()?;
        Ok(x.grad().expect("dx").to_vec::<f32>()?)
    })
    .unwrap();
    assert!(dx.iter().all(|&g| (g - 3.0).abs() < 1e-6), "to_device identity grad: {dx:?}");

    let pe = PositionalEncoding::new(4, 5);
    expect_grad_error("posenc", &fx["x_posenc"], &[2, 3, 4], |x| pe.forward(x));

    let target = cpu(&fx["x_gelu"], &[2, 3]); // any target of the same shape
    expect_grad_error("l1_loss", x23, &[2, 3], |x| loss::l1_loss(x, &target));
    expect_grad_error("smooth_l1_loss", x23, &[2, 3], |x| loss::smooth_l1_loss(x, &target));
    let labels = Tensor::from_slice(&[2i64, 0], vec![2], Device::Cpu).unwrap();
    expect_grad_error("nll_loss", x23, &[2, 3], |x| loss::nll_loss(x, &labels));
    expect_grad_error("activation::softmax", x23, &[2, 3], |x| softmax(x, -1));
    expect_grad_error("loss::softmax", x23, &[2, 3], |x| loss::softmax(x, -1));
    expect_grad_error("activation::log_softmax", x23, &[2, 3], |x| log_softmax(x, -1));
    expect_grad_error("loss::log_softmax", x23, &[2, 3], |x| loss::log_softmax(x, -1));

    // Embedding's guard is on its weight: a weight that needs a gradient must error.
    let table = fx["p0_embedding"].clone();
    let idx = Tensor::from_slice(&[2i64, 0, 4, 4], vec![4], Device::Cpu).unwrap();
    let result = GradientTape::with_tape(|_| -> Result<()> {
        let w = cpu(&table, &[5, 3]).with_requires_grad(true);
        Embedding::from_pretrained(w, false)?.forward(&idx).map(|_| ())
    });
    match result {
        Err(e) => assert!(e.to_string().contains("no backward"), "embedding: wrong error: {e}"),
        Ok(()) => panic!("embedding: expected an error when the weight needs a gradient"),
    }
}
