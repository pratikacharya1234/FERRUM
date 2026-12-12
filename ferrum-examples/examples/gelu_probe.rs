//! Diagnostic: writes `saved derivative * grad` and the one-kernel GELU
//! backward for 100,003 inputs to OUT.ref and OUT.bwd as raw f32.
use ferrum::core::{gpu::GpuActivation, Device, Tensor};

fn main() -> ferrum::core::Result<()> {
    let out = std::env::args().nth(1).expect("OUT");
    ferrum_cuda::CudaDevice::new(0).expect("cuda");
    ferrum_cuda::backend::register_gpu_backend();
    let n = 100_003usize;
    let unit = |i: usize, k: u64| (((i as u64 + 1).wrapping_mul(k) >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
    let x: Vec<f32> = (0..n).map(|i| unit(i, 0x9E3779B97F4A7C15) * [0.1, 1.0, 10.0, 100.0][i % 4]).collect();
    let g: Vec<f32> = (0..n).map(|i| unit(i, 0xBF58476D1CE4E5B9)).collect();
    let (x, g) = (Tensor::from_slice(&x, [n], Device::Cuda(0))?, Tensor::from_slice(&g, [n], Device::Cuda(0))?);
    let reference = g.mul(&x.cuda_activation(GpuActivation::Gelu, true)?.1.unwrap())?;
    let bwd = x.cuda_activation_backward(&g, GpuActivation::Gelu)?;
    for (t, e) in [(reference, "ref"), (bwd, "bwd")] {
        let b: Vec<u8> = t.to_vec::<f32>()?.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{out}.{e}"), b).expect("write");
    }
    Ok(())
}
