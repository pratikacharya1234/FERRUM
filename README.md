<p align="center">
  <img src="assets/logo.svg" alt="FERRUM Logo" width="200"/>
</p>

<h1 align="center">FERRUM</h1>

<p align="center">
  <strong>A deep learning framework in pure Rust, with runtime-loaded CUDA</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-1.75%2B-orange.svg" alt="Rust"></a>
  <img src="https://img.shields.io/badge/tests-257%20passed%20%7C%2019%20GPU--skipped-brightgreen.svg" alt="Tests: 257 passed, 19 GPU-skipped">
</p>

---

FERRUM is an **experimental** deep learning framework written entirely in Rust:

1. **A training stack** — tensors, tape-based autograd, `ferrum-nn` layers,
   SGD/Adam — that trains MLP-style models end to end on CPU (XOR at 100%
   accuracy, checked by a test; a CIFAR-10 MLP on real data reached 39.5% test
   accuracy after 3 epochs on a 5000-image subset in the latest run, 40.7% in
   the one before, vs a 10% random baseline; weights are randomly initialised,
   so it varies between runs). Results are checked against PyTorch float32
   references.
2. **A CUDA compute layer** — the CUDA Driver API, cuBLAS, and NVRTC loaded
   at runtime via `dlopen`, so no CUDA toolkit is needed at compile time.
   **No CUDA code path has been run for 0.3.0.** It compiles; whether it works
   is unknown. See [Known Limitations](#known-limitations).

What changed in 0.3.0, including breaking changes and changed values, is in
[CHANGELOG.md](CHANGELOG.md).

---

## What Works Today

- **Tensor system (CPU)**: n-dim tensors, broadcasting, views, F32/F64/I32/I64/F16/Bool,
  creation ops, indexing, reductions, `cat`/`stack`/`squeeze`/`unsqueeze`.
- **Autograd**: tape-based reverse-mode AD. Backward passes checked against
  PyTorch for `add`, `sub`, `mul`, `div` (with broadcast gradient reduction),
  `matmul`, `sum`, `mean`, `sum_dim`, `cat`, `pow`, `sqrt`, `exp`, `log`,
  `relu`, `sigmoid`, `tanh`, `neg`, the views `transpose`, `permute`,
  `reshape`, `squeeze`, `unsqueeze`, `expand`, `contiguous`, and `layer_norm`,
  `batch_norm`, `gelu` (exact erf), `softmax`, `log_softmax`, dropout (the
  backward reuses the forward mask), `mse_loss`, `bce_loss`,
  `cross_entropy_loss`, `l1_loss`, `smooth_l1_loss`. Gradients from an input
  used more than once are summed; `no_grad` stops recording.
- **No silent gradient loss**: ops with no backward return an error when a
  gradient is needed, instead of returning a detached result.
- **End-to-end training (CPU)**: `Linear` (any number of leading dims) + the
  activations above (including GELU and dropout, checked by a test) +
  `SGD`/`Adam`. Optimizer steps update parameters in place
  through shared storage.
- **Forward values matching PyTorch** (no backward yet) for conv, pooling,
  embedding, attention, LSTM/GRU cells, SiLU, LeakyReLU, ELU, NLL loss,
  and FP16/bfloat16 conversion. `RNNCell` is built from differentiable ops:
  its output and input gradient match PyTorch; its weight gradients are not
  checked.
- **CUDA via dlopen**: driver API (`libcuda.so.1`), cuBLAS (`libcublas.so`),
  NVRTC-compiled kernels, a GPU memory pool. Not run for 0.3.0.
- **Data utilities**: `Dataset`, `DataLoader`, samplers, transforms.
- **Tests** (clean clone, `cargo test --workspace --locked --no-fail-fast`,
  Linux x86_64, no GPU): **257 passed, 0 failed, 28 ignored, 19 GPU-skipped.**
  The 28 ignored are doc examples marked `ignore`. The 19 GPU-skipped are
  `ferrum-cuda` unit tests that return early when no CUDA device is found:
  libtest reports them as `ok`, so its own total is 276 passed, but they test
  nothing without a GPU.

## Known Limitations

Read this before choosing FERRUM for anything real:

1. **No CUDA code path has been run for 0.3.0.** It was built and tested on a
   machine without an NVIDIA GPU, so every GPU path is unexercised: GPU op
   dispatch, the in-place optimizer updates on GPU, `to_device`, the cuBLAS and
   NVRTC kernels, and `examples/gpu_smoke.rs` itself. The 0.3.0 fixes for
   aliased and strided in-place ops are CPU-only; on GPU, an in-place op whose
   source overlaps its target is a race. Use `Device::Cpu`.
2. **The raw `ferrum-cuda` matmul is not gradient-guarded.**
   `ferrum_cuda::cudarc_backend::dispatch_matmul` (feature `cudarc`) takes
   `Tensor`s and returns a result with no gradient and no error, unlike the
   guarded `ferrum-ops` kernels. The lower-level entry points
   (`kernels::matmul`, `CudaTensor::matmul`, `cublas_matmul_f32`/`_f16`) work
   outside autograd entirely, and `kernels::matmul` falls back to the CPU when
   cuBLAS fails, without saying so. Use `Tensor::matmul` for anything that needs
   a gradient.
3. **`--no-default-features` is broken.**
   `cargo build -p ferrum-core --no-default-features` fails to compile:
   `storage.rs` implements `Send`/`Sync` for `CudaFns`, which exists only with
   the `cuda` feature. Every other crate enables `ferrum-core`'s default
   features, so `cargo build --workspace --no-default-features` compiles and
   passes its tests, but there is no build without the `cuda` code.
4. **Only MLP-style models train.** Conv, pooling, embedding, attention,
   LSTM/GRU cells, the sequence RNN/LSTM/GRU layers, SiLU, LeakyReLU, ELU, NLL
   loss, `narrow`, `max_dim`/`min_dim`, `to_dtype`, quantization and
   FP16/bfloat16 conversion have no backward. They
   return an error when autograd is recording and an input requires a gradient;
   outside training they work. For a classifier, use `log_softmax` with
   `cross_entropy_loss` and one-hot targets. `log_softmax` is computed as
   `log(softmax(x))`, so a log-probability below about −103 (where f32 `exp`
   underflows to 0) becomes `-inf`; keep logits in a sane range.
5. **CPU `matmul` is a naive triple loop.** The tiled/parallel/BLAS variants in
   `ferrum-ops` exist but are not wired into `Tensor::matmul`. CPU training is
   correct but slow — fine for examples, not for real workloads.
6. **The MNIST example is forward-only** on synthetic data (no backward pass,
   no optimizer step). It demonstrates the API, not learning. Use the XOR and
   CIFAR-10 examples for real training.
7. **`ferrum-serialize` has no tests.** Treat save/load as unverified.
8. **Untested configurations.** 0.3.0 was tested only with `cargo test
   --workspace` (debug profile, default features) and the CIFAR-10 example, on
   Linux x86_64 with Rust 1.100.1. Not tested:
   - any GPU, and the `cudarc` feature of `ferrum-cuda`;
   - the `openblas` and `simd` features of `ferrum-ops`, `metal`, and the
     `nccl`/`gloo`/`mpi` features of `ferrum-distributed`;
   - the declared minimum Rust version (1.75);
   - macOS, Windows, and non-x86_64 targets;
   - `cargo test --release`;
   - multi-process distributed training;
   - concurrent use of tensors from several threads, beyond the in-place lock
     tests in `ferrum-core/tests/inplace_alias.rs`;
   - the CI workflow itself, including its PyTorch fixture-regeneration job.
9. **FP16 matmul uses a CUDA-12-deprecated algorithm constant**
   (`CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99`), chosen from earlier measurements
   that have not been reproduced for 0.3.0. See `ferrum-cuda/src/cublas.rs`.

---

## Quick Start

```bash
git clone https://github.com/pratikacharya1234/FERRUM.git
cd FERRUM
cargo build --release
cargo test --workspace
```

### Train XOR (verified: 100% accuracy)

```bash
cargo run --release --example train_xor_autograd
```

The core pattern, from that example:

```rust
use ferrum::prelude::*;
use ferrum_autograd::tape::GradientTape;
use ferrum_optim::{Optimizer, SGDConfig, SGD};

let w1 = Tensor::randn([2, 4], DType::F32, Device::Cpu).with_requires_grad(true);
let b1 = Tensor::zeros([4], DType::F32, Device::Cpu).with_requires_grad(true);
// ... more parameters ...
let mut optimizer = SGD::new(vec![w1.clone(), b1.clone()], SGDConfig::new(0.5));

for _epoch in 0..1000 {
    GradientTape::with_tape(|_tape| -> Result<()> {
        optimizer.zero_grad();
        let hidden = x.matmul(&w1)?.add(&b1)?.tanh()?; // bias broadcasts
        // ... forward to a scalar loss ...
        loss.backward()?;
        Ok(())
    })?;
    optimizer.step()?;
}
```

### Train CIFAR-10 (real data, MLP)

```bash
curl -L -o cifar-10-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
mkdir -p data && tar xzf cifar-10-binary.tar.gz -C data
cargo run --release --example cifar10
```

Uses `ferrum_nn::Linear`, differentiable cross-entropy, and Adam on real
CIFAR-10 images. Configure via `CIFAR10_DIR`, `CIFAR10_TRAIN`, `CIFAR10_TEST`,
`CIFAR10_EPOCHS`. Runs on CPU (see limitation #1), so it defaults to a
5000-image subset.

### GPU benchmarks (requires NVIDIA GPU; not run for 0.3.0)

```bash
cargo run --release --example gpu_smoke   # correctness gate: run this first
cargo run --release --example bench
```

---

## Architecture

```
ferrum (facade)
 ├── ferrum-core      Tensor, Shape, DType, Device, Storage (CPU + CUDA alloc)
 ├── ferrum-cuda      CUDA Driver API, cuBLAS, NVRTC fusion — all via dlopen
 ├── ferrum-autograd  Gradient tape, backward pass
 ├── ferrum-ops       Standalone matmul variants (naive/tiled/parallel/BLAS)
 ├── ferrum-nn        Layers: Linear, Conv, RNN/LSTM/GRU, Transformer, norms
 ├── ferrum-optim     SGD, Adam, LR schedulers, grad scaler
 ├── ferrum-data      DataLoader, datasets, samplers, transforms
 ├── ferrum-distributed  ProcessGroup, DDP scaffolding (TCP/Gloo-style)
 ├── ferrum-serialize Safetensors-style save/load (untested)
 └── ferrum-examples  XOR, CIFAR-10, MNIST (forward-only), GPU bench, grad probe
```

`Device::default()` returns `Cuda(0)` when a GPU is detected, else `Cpu`.
Given limitation #1, pass `Device::Cpu` explicitly for training today.

---

## Roadmap (honest ordering)

1. **Run the CUDA paths** — run `gpu_smoke`, the GPU in-place ops and GPU
   training on real hardware; guard `ferrum-cuda`'s matmul; make a CPU-only
   (`--no-default-features`) build compile.
2. **`cublasLt` matmul** — workspace + heuristic algorithm search for FP16
   matmul (only after item 1 has measured the current path).
3. **CPU BLAS matmul** — wire `ferrum-ops`' faster matmuls into `Tensor::matmul`.
4. **Backward coverage for conv/recurrent/attention and the other guarded
   ops** — make them trainable, with gradient checks.
5. **Serialization tests**, ONNX export, NCCL — after the above.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The highest-impact areas are exactly
the roadmap items above.

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Acknowledgments

Inspired by PyTorch, Candle (HuggingFace), and Burn (Tracel).
Built by [Pratik Acharya](https://github.com/pratikacharya1234).
