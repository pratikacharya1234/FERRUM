# FERRUM Implementation Status

**Status**: Experimental — working CPU training stack; CUDA layer and GPU dispatch exist but are unverified on GPU hardware
**Last Updated**: December 4, 2026

This document states what is *verified*, what merely *exists*, and what is
*known broken*. "Verified" means we ran it and looked at the output, not that
code compiles.

---

## Executive Summary

FERRUM has two working halves:

1. **CPU training stack** (`ferrum-core` + `ferrum-autograd` + `ferrum-nn` +
   `ferrum-optim`): trains real models end to end. Verified: XOR at 100%
   accuracy, and CIFAR-10 (real data, 5000-image subset, MLP + Adam, 3 epochs):
   train loss 1.93 → 1.40, test accuracy 34.8% → 39.8% vs 10% random baseline.
2. **Raw CUDA layer** (`ferrum-cuda`): CUDA Driver API + cuBLAS + NVRTC loaded
   via `dlopen` at runtime. No GPU benchmark or correctness run is recorded
   in the repository, so its performance and correctness are unverified.

**The two halves are connected in code**: `Tensor` ops on `Device::Cuda`
dispatch to cuBLAS + NVRTC kernels through a registered backend
(`ferrum_cuda::register_gpu_backend()`). `examples/gpu_smoke.rs` is the
correctness gate for that path, but no run of it is recorded in the
repository, so **GPU compute and GPU training are unverified**. Earlier
versions of this document reported A100 results; they were removed because
nothing in the repository backs them. F32 only; unimplemented ops fail loudly
instead of silently computing on CPU.

---

## Test Summary

This document no longer lists test counts: they went stale with every change.
Run `cargo test --workspace`; the counts measured for each release are in
[CHANGELOG.md](CHANGELOG.md). `cargo test` never runs GPU code: GPU-dependent
tests return early when no CUDA device is present.

What the tests do **not** cover: GPU execution correctness (CI has no GPU),
backward passes for conv/recurrent/attention layers, serialization round-trips,
and multi-process distributed runs.

---

## Module Status

Statuses: **Verified** (ran it, checked output) · **Exists** (implemented +
unit-tested, end-to-end unproven) · **Broken/Missing** (known not to work).

| Module | Status | Detail |
|---|---|---|
| `ferrum-core` tensors (CPU) | Verified | Full op set on CPU; naive matmul (slow, correct) |
| `ferrum-core` CUDA storage | Verified | alloc / zero-fill / HtoD / DtoH via dlopen |
| `ferrum-core` CUDA compute | Exists (unverified on GPU) | Ops dispatch to a registered `GpuBackend` (cuBLAS + NVRTC kernels, F32); loud errors otherwise. Includes autograd backward on GPU |
| `ferrum-autograd` | Verified | For the primitive op set listed below |
| `ferrum-cuda` cuBLAS/NVRTC | Exists (unverified on GPU) | No benchmark or GPU run recorded in the repository |
| `ferrum-nn` Linear + activations | Verified | Trains end to end (XOR, CIFAR-10 example) |
| `ferrum-nn` Conv/RNN/LSTM/GRU/Transformer | Exists | Forward + shape tests only; trainability undemonstrated |
| `ferrum-optim` SGD/Adam | Verified | In-place updates through shared storage confirmed |
| `ferrum-optim` schedulers/AMP | Exists | Unit-tested math; not used in a real training run |
| `ferrum-data` | Exists | Unit-tested; CIFAR-10 example uses its own loader |
| `ferrum-distributed` | Exists | Simulated/local collectives; no real multi-node run |
| `ferrum-serialize` | Exists | **Zero tests** |

### Autograd: ops with verified backward passes

`add`, `sub`, `mul`, `div` (all with broadcast gradient reduction to each
operand's shape), `matmul`, `sum`, `mean`, `sum_dim`, `cat`, `pow`, `exp`,
`log`, `relu`, `sigmoid`, `tanh`, `neg`; and in `ferrum-nn`, `gelu` (exact
erf), `softmax`, `log_softmax`, `Dropout` / `dropout_with_mask` (backward
reuses the forward mask), `l1_loss`, `smooth_l1_loss`. The `ferrum-nn` ops are
checked against PyTorch, values and input gradients, in
`ferrum-nn/tests/backward_reference.rs`.

Verified empirically by `examples/grad_probe.rs`, which checks gradient
existence and shape for the patterns used in training. Run it after touching
autograd or layer code:

```bash
cargo run --release --example grad_probe
```

---

## Known Issues (current, honest)

1. **GPU op dispatch and GPU training are unverified.** Run
   `examples/gpu_smoke.rs` on a CUDA machine and keep its log before relying
   on GPU results. Two bugs in that path are fixed in code:
   - `CudaDevice::new` created a second CUDA context, invalidating cached
     kernel handles; it now reuses the current context.
   - NVRTC kernels were compiled with `--use_fast_math`, whose `powf` is NaN
     for negative bases, so Adam's `grad.pow(2.0)` would NaN the weights.
     Fast math is off; `pow(2.0)` is `x*x`.
2. **CPU matmul is a naive triple loop.** `ferrum-ops` has tiled/parallel/BLAS
   variants that are not wired into `Tensor::matmul`.
3. **`expand` is not tracked by autograd.** A pre-expanded operand receives a
   gradient with the expanded shape. Use implicit broadcasting instead —
   `AddBackward`/`SubBackward` reduce gradients correctly. (The XOR example
   used the broken pattern until 2026-07-24; now fixed. A separate `expand`
   bug — strides computed as if the source were contiguous, breaking
   expand-of-a-view and panicking in chained reduction backwards — was also
   fixed 2026-07-24.)
4. **Transposed views share their base tensor's autograd id.** This is why
   `Linear` stores its weight `[in_features, out_features]` and multiplies
   without `t()`. Any new code that does `x.matmul(&w.t()?)` on a parameter
   will silently deposit a transposed gradient on `w`. Fixed in `Linear` on
   2026-07-24 (gradients were transposed before that — `Linear` was
   untrainable).
5. **The MNIST example does not train.** Forward-only on synthetic data; kept
   as an API demo. XOR and CIFAR-10 are the real training examples.
6. **FP16 matmul uses deprecated algo 99 deliberately** (see
   `ferrum-cuda/src/cublas.rs`; no benchmark is recorded in the repository).
7. **`ferrum-serialize` is untested.**

---

## GPU-First Claim — Current Reality

`Device::default()` does return `Cuda(0)` when a GPU is present. But because
compute ops are CPU-only, defaulting tensors onto the GPU makes them unusable
for training today. **Pass `Device::Cpu` explicitly** until GPU op dispatch
lands. The "GPU-first" design goal stands; the implementation is not there yet.

---

## Roadmap (ordered by impact)

1. **Verify GPU dispatch on hardware**: run `examples/gpu_smoke.rs` and a
   CIFAR-10 GPU run, and commit the logs.
2. **`cublasLt`**: workspace + `cublasLtMatmulAlgoGetHeuristic` for FP16
   matmul.
3. **CPU BLAS matmul** in `Tensor::matmul`.
4. **Backward coverage** for conv/recurrent/attention layers, with gradient
   checks in `grad_probe` style.
5. **Serialization tests**, ONNX, NCCL.

---

## Repository

**GitHub**: https://github.com/pratikacharya1234/FERRUM
**License**: Apache 2.0

For contributions see [CONTRIBUTING.md](CONTRIBUTING.md).
