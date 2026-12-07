//! `Module::to_device` coverage, on the CPU: for every layer that owns
//! tensors, `tensors_mut()` must reach every tensor `parameters()` returns,
//! or `to_device` would leave a parameter behind. The move itself to a GPU
//! is checked by `gpu_smoke` (`to_device: <layer>`).

use std::collections::HashSet;

use ferrum_core::{Device, Tensor};
use ferrum_nn::*;

fn ids(ts: &[Tensor]) -> HashSet<u64> {
    ts.iter().map(|t| t.autograd_id()).collect()
}

fn check(name: &str, mut m: Box<dyn Module>) {
    let params = m.parameters();
    let reached: HashSet<u64> = m.tensors_mut().iter().map(|t| t.autograd_id()).collect();
    let missing: Vec<_> = params.iter().filter(|p| !reached.contains(&p.autograd_id())).map(|p| p.shape().to_vec()).collect();
    assert!(missing.is_empty(), "{name}: tensors_mut() misses parameters of shape {missing:?}");
    assert_eq!(ids(&params).len(), params.len(), "{name}: parameters() repeats a tensor");

    // A move to the device the module is already on keeps every tensor.
    m.to_device(Device::Cpu).unwrap_or_else(|e| panic!("{name}: to_device(Cpu): {e}"));
    assert_eq!(ids(&m.parameters()), ids(&params), "{name}: no-op move replaced a parameter");
    let want = if params.is_empty() { None } else { Some(Device::Cpu) };
    assert_eq!(m.device().unwrap(), want, "{name}: device()");
    for p in m.parameters() {
        assert!(p.requires_grad(), "{name}: parameter of shape {:?} lost requires_grad", p.shape());
    }
}

#[test]
fn every_layer_reaches_all_its_parameters() {
    let layers: Vec<(&str, Box<dyn Module>)> = vec![
        ("Linear", Box::new(Linear::new(3, 4))),
        ("Linear no bias", Box::new(Linear::with_bias(3, 4, false))),
        ("Conv1d", Box::new(Conv1d::new(2, 3, 3))),
        ("Conv2d", Box::new(Conv2d::new(2, 3, 3))),
        ("Embedding", Box::new(Embedding::new(5, 3, Device::Cpu))),
        ("RMSNorm", Box::new(RMSNorm::new(4, 1e-5))),
        ("LayerNorm", Box::new(LayerNorm::new(vec![4], 1e-5))),
        ("BatchNorm1d", Box::new(BatchNorm1d::new(4))),
        ("RNN", Box::new(RNN::new(3, 4, 2))),
        ("LSTM", Box::new(LSTM::new(3, 4, 2))),
        ("GRU", Box::new(GRU::new(3, 4, 2))),
        ("MultiHeadAttention", Box::new(MultiHeadAttention::new(8, 2))),
        ("TransformerEncoderLayer", Box::new(TransformerEncoderLayer::new(8, 2, 16))),
        ("TransformerLayerNorm", Box::new(TransformerLayerNorm::new(4))),
        ("CausalSelfAttention", Box::new(CausalSelfAttention::new(8, 2).unwrap())),
        ("SwiGLU", Box::new(SwiGLU::new(8, 16))),
        ("PositionalEncoding", Box::new(PositionalEncoding::new(8, 16))),
        ("BasicBlock", Box::new(BasicBlock::new(3, 4, 2))),
        ("MLP", Box::new(MLP::new(&[3, 5, 2]))),
        (
            "Sequential",
            Box::new(Sequential::new().add(Linear::new(3, 4)).add(ReLU::new()).add(Linear::new(4, 2))),
        ),
        // Layers without parameters.
        ("ReLU", Box::new(ReLU::new())),
        ("GELU", Box::new(GELU::new())),
        ("Dropout", Box::new(Dropout::new(0.1))),
        ("MaxPool2d", Box::new(MaxPool2d::new(2))),
    ];
    for (name, m) in layers {
        check(name, m);
    }
}

#[test]
fn buffers_are_reached_too() {
    // BatchNorm1d's running statistics are not parameters but must move.
    let mut bn = BatchNorm1d::new(4);
    let running = ids(&[bn.running_mean(), bn.running_var()]);
    let reached: HashSet<u64> = bn.tensors_mut().iter().map(|t| t.autograd_id()).collect();
    assert!(running.is_subset(&reached));
}

/// A module whose `tensors_mut` forgets a parameter: `to_device` must say so
/// rather than leave it behind. (Run with a target the parameter is not on.)
struct Forgetful {
    w: Tensor,
}

impl Module for Forgetful {
    fn forward(&self, x: &Tensor) -> ferrum_core::Result<Tensor> {
        Ok(x.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.w.clone()]
    }
    fn name(&self) -> &str {
        "Forgetful"
    }
}

#[test]
fn to_device_reports_an_unreached_parameter() {
    let mut m = Forgetful { w: Tensor::zeros([2], ferrum_core::DType::F32, Device::Cpu) };
    // Cuda(0) is never the CPU tensor's device, so the check fires whether
    // or not a GPU is present (nothing is moved: tensors_mut is empty).
    let err = m.to_device(Device::Cuda(0)).expect_err("unreached parameter");
    assert!(err.to_string().contains("tensors_mut() does not reach it"), "{err}");
}
