<p align="center">
  <img src="assets/logo.svg" alt="FERRUM Logo" width="200"/>
</p>

<h1 align="center">FERRUM</h1>

<p align="center">
  <strong>A deep learning framework in pure Rust, with runtime-loaded CUDA</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-1.83%2B-orange.svg" alt="Rust"></a>
  <img src="https://img.shields.io/badge/tests-273%20passed%20%7C%2019%20GPU--skipped-brightgreen.svg" alt="Tests: 273 passed, 19 GPU-skipped">
</p>

---

FERRUM is an **experimental** deep learning framework written entirely in Rust:

1. **A training stack** — tensors, tape-based autograd, `ferrum-nn` layers,
   SGD/Adam — that trains MLP-style models and small decoder-only transformers
   end to end on CPU (XOR at 100%
   accuracy, checked by a test; a CIFAR-10 MLP on real data reached 39.5% test
   accuracy after 3 epochs on a 5000-image subset in the latest run, 40.7% in
   the one before, vs a 10% random baseline; weights are randomly initialised,
   so it varies between runs). Results are checked against PyTorch float32
   references.
2. **A CUDA compute layer** — the CUDA Driver API, cuBLAS, and NVRTC loaded
   at runtime via `dlopen`, so no CUDA toolkit is needed at compile time.
   Commit bb747d0 passed every GPU check on an A100. It trains the 1M-parameter
   Shakespeare model at 0.17× PyTorch's tokens/s on the same GPU, with
   matching losses. Commit f39a901 passed the smoke test on a T4. See
   [GPU status](#gpu-status).

This README describes the `ferrum-0.5.0` branch (unreleased). What changed in
each release, including breaking changes and the 0.3.0 bugs that 0.4.0 fixes,
is in [CHANGELOG.md](CHANGELOG.md).

---

## What Works Today

- **Tensor system (CPU)**: n-dim tensors, broadcasting, views, F32/F64/I32/I64/F16/Bool,
  creation ops, indexing, reductions, `cat`/`stack`/`squeeze`/`unsqueeze`.
- **Autograd**: tape-based reverse-mode AD. Backward passes checked against
  PyTorch for `add`, `sub`, `mul`, `div` (with broadcast gradient reduction),
  `matmul` (batched, broadcasting, and 1-D operands), `sum`, `mean`, `sum_dim`, `cat`, `pow`, `sqrt`, `exp`, `log`,
  `relu`, `sigmoid`, `tanh`, `neg`, the views `transpose`, `permute`,
  `reshape`, `squeeze`, `unsqueeze`, `expand`, `contiguous`, and `layer_norm`,
  `batch_norm`, `gelu` (exact erf), `silu`, `softmax`, `log_softmax`
  (log-sum-exp, finite for any logit gap), `Embedding`, dropout (the
  backward reuses the forward mask), `mse_loss`, `bce_loss`,
  `cross_entropy_loss`, `l1_loss`, `smooth_l1_loss`. Gradients from an input
  used more than once are summed; `no_grad` stops recording.
- **No silent gradient loss**: ops with no backward return an error when a
  gradient is needed, instead of returning a detached result.
- **End-to-end training (CPU)**: `Linear` (any number of leading dims) + the
  activations above (including GELU and dropout, checked by a test) +
  `SGD`/`Adam`. Optimizer steps update parameters in place
  through shared storage.
- **Decoder-only transformer layers**: `Embedding`, `RMSNorm`,
  `RotaryEmbedding`, `CausalSelfAttention` (multi-head, causal, rotary, any
  batch size) and `SwiGLU`. A 2-layer model built from them matches PyTorch
  float32 from identical weights: logits within 1e-5, loss within 1e-6, every
  parameter gradient within 1e-5 and every parameter after one AdamW step
  within 1e-6 (relative; `ferrum-examples/tests/tiny_transformer.rs`).
- **Forward values matching PyTorch** (no backward yet) for conv, pooling,
  `MultiHeadAttention` (use `CausalSelfAttention` to train), LSTM/GRU cells,
  LeakyReLU, ELU, NLL loss,
  and FP16/bfloat16 conversion. `RNNCell` is built from differentiable ops:
  its output and input gradient match PyTorch; its weight gradients are not
  checked.
- **CUDA via dlopen**: driver API (`libcuda.so.1`), cuBLAS (`libcublas.so`),
  NVRTC-compiled kernels, a GPU memory pool. See [GPU status](#gpu-status).
- **Data utilities**: `Dataset`, `DataLoader`, samplers, transforms.
- **Tests** (clean clone of the commit after bb747d0, `cargo test
  --workspace --locked --no-fail-fast`, Linux x86_64, no GPU, 2026-12-07):
  **307 passed, 0 failed, 28 ignored, 19 GPU-skipped**, no compiler
  warnings. The 28 ignored are doc examples marked `ignore`. The 19
  GPU-skipped are `ferrum-cuda` unit tests that return early when no CUDA
  device is found: libtest reports them as `ok`, so its own total is 326
  passed, but they test nothing without a GPU.

## GPU status

Results come only from `colab_gpu_check.sh` logs, each for one commit on one
GPU. Nothing else here is a GPU claim.

| Log | Commit | GPU | Summary |
|---|---|---|---|
| `gpu_check_20261207-074758Z.log` | bb747d0 | NVIDIA A100-SXM4-80GB (Colab) | 16 passed, 0 failed |
| `gpu_check_20261207-001443Z.log` | f39a901 | Tesla T4 (Colab) | 10 passed, 1 failed, 3 skipped |

**A100, bb747d0:**
- `gpu_smoke`: 111 passed, 0 failed (every dispatched op against the CPU,
  gradients included, and 20 `train_shakespeare` steps GPU against CPU).
- `ferrum-cuda` unit tests: 48 passed, all 19 GPU tests ran. This includes
  `fusion::tests::test_fuse_and_compile`, the test that failed on the T4.
- `train_shakespeare`, 200 steps, 1.0M parameters, batch 16 × 128 tokens:
  **FERRUM 22,539 tokens/s, PyTorch 2.14.1 130,588 tokens/s on the same
  GPU: 0.17×.** Same weights and batches. The mean loss of steps 191–200 is
  2.0225 (FERRUM) and 2.0283 (PyTorch); the pass threshold is 2.15. The
  per-step losses differ by at most 1.2e-2.
- Matmul alone is not the gap. Raw cuBLAS SGEMM through FERRUM runs at
  1.00–1.27× PyTorch's GFLOP/s for the five shapes tested. `Tensor::matmul`
  runs at 0.62× (FP32) and 0.34× (TF32) at 1024³, and 0.99× and 0.97× at
  8192³: a fixed cost per call that large matrices hide.
- CIFAR-10, 3 epochs on 5,000 images: 39.5% test accuracy.

**T4, f39a901:** `gpu_smoke` 76 passed, 0 failed. One `ferrum-cuda` unit
test failed: `fusion::tests::test_fuse_and_compile`, NVRTC error `"input_0"
has already been declared`. It was fixed in bb747d0 and passed on the A100.
The three skipped checks are TF32 matmuls; the T4 has no TF32. CIFAR-10:
39.8% test accuracy.

**Older runs:** commit 19c9231 (0.2.0) passed `gpu_smoke` 41/41 on a T4.
Early 0.5.0 failed on an L4 at `neg`. Both were fixed before f39a901.

### Why training is 0.17× PyTorch (after bb747d0, not yet run on a GPU)

The model is small (5 layers, 128 wide), so a step is mostly overhead. Per
training step, counted with `gpu_profile` against `tools/cuda_stub`. The stub
is a stand-in for the CUDA libraries that does no math, so these are call
counts, not timings:

| Per step | batch 16 | batch 64 | batch 256 |
|---|---|---|---|
| cuBLAS calls, bb747d0 | 2,688 | 10,368 | 41,088 |
| cuBLAS calls, now | 168 | 168 | 168 |
| `cuMemAlloc` + `cuMemFree`, bb747d0 | 1,701 + 1,701 | same | same |
| `cuMemAlloc` + `cuMemFree`, now | 0 + 0 (1,701 from the cache) | same | same |
| NVRTC kernel launches | about 1,600 | about 1,600 | about 1,600 |
| host-to-device copies | 28 (1.2 MB) | 28 (2.9 MB) | 28 (9.4 MB) |
| device-to-host copies | 2 (8 B) | 2 | 2 |
| explicit syncs | 0 | 0 | 0 |

- **Batched matmul made one cuBLAS call per matrix** (128 + 160 × batch
  calls per step), so this cost grew with every token. It is now one
  `cublasSgemmStridedBatched` call.
- **There was no caching allocator for tensors.** Every tensor was a
  `cuMemAlloc`, and every drop was a `cuMemFree`, which can synchronize the
  device. `ferrum-cuda`'s `MemoryPool` existed but tensor storage did not use
  it. Storage now keeps freed blocks on per-size free lists
  (`FERRUM_CUDA_CACHE=0` turns this off; `ferrum_core::gpu::empty_cache()`
  releases them).
- Not changed yet: about 1,600 kernel launches per step (a few more when
  gradient clipping scales), each of which looks up
  `cuLaunchKernel` with `dlopen`/`dlsym`; and the causal mask and RoPE
  tables, uploaded on every forward pass (most of the 28 copies).

How much time each fix saves is not known until the next GPU log.
`colab_gpu_check.sh` now times one step by category (cuBLAS, NVRTC kernels,
copies, alloc/free, host; `gpu_profile --profile`). It also runs FERRUM and
PyTorch at batch 16, 64 and 256 and fits step time = fixed + per-token cost
for each.

## Known Limitations

Read this before choosing FERRUM for anything real:

1. **GPU training is 0.17× PyTorch's speed** on the A100 at bb747d0 (see
   [GPU status](#gpu-status)); the fixes since have not run on a GPU yet. Some ops still run on the host for CUDA tensors: `cat`,
   `argmax`/`argmin`, `max_dim`/`min_dim`, conv, the older
   `MultiHeadAttention`, and `clip_grad_value_`; the causal mask and RoPE
   tables are built on the host and uploaded on every forward. They give
   correct results but copy data between host and device. The 0.3.0 fixes for
   aliased and strided in-place ops are CPU-only; on GPU, an in-place op
   whose source overlaps its target is a race.
2. **The raw `ferrum-cuda` matmul is not gradient-guarded.**
   `ferrum_cuda::cudarc_backend::dispatch_matmul` (feature `cudarc`) takes
   `Tensor`s and returns a result with no gradient and no error, unlike the
   guarded `ferrum-ops` kernels. The lower-level entry points
   (`kernels::matmul`, `CudaTensor::matmul`, `cublas_matmul_f32`/`_f16`) work
   outside autograd entirely, and `kernels::matmul` falls back to the CPU when
   cuBLAS fails, without saying so. Use `Tensor::matmul` for anything that needs
   a gradient.
3. **Distributed collectives are simulated only.** `ferrum-distributed`'s
   `ProcessGroup` always uses an in-process stand-in: `all_reduce`, `reduce`,
   `broadcast` and `barrier` do nothing, and the gather/scatter ops copy the
   first tensor. Nothing is sent between processes, so `DistributedDataParallel`
   does not average gradients across workers. A TCP `GlooCollectives` type
   exists but no `ProcessGroup` uses it, and the `nccl`/`gloo`/`mpi` features
   are untested. Train on one process.
4. **Some layers still have no backward.** Conv, pooling, the older
   `MultiHeadAttention` and positional encoding, LSTM/GRU cells, the sequence
   RNN/LSTM/GRU layers, LeakyReLU, ELU, NLL loss, `narrow`,
   `max_dim`/`min_dim`, `to_dtype`, quantization and FP16/bfloat16 conversion
   return an error when autograd is recording and an input requires a
   gradient; outside training they work. MLPs and the decoder layers above
   train. For a classifier, use `log_softmax` with `cross_entropy_loss` and
   one-hot targets.
5. **CPU `matmul` reaches about 70–90% of PyTorch's speed** at matrix sizes
   from 256 up (both multithreaded); see [CPU matmul
   performance](#cpu-matmul-performance). The standalone `matmul_tiled` /
   `matmul_parallel` in `ferrum-ops` are still slow (about 1–2 GFLOP/s).
6. **The MNIST example is forward-only** on synthetic data (no backward pass,
   no optimizer step). It demonstrates the API, not learning. Use the XOR and
   CIFAR-10 examples for real training.
7. **`ferrum-serialize` is tested only through training checkpoints**: a
   bit-exact round trip of f32 and I64 tensors, identical bytes for identical
   contents, and the resume test of the Shakespeare trainer. F64, F16, BF16,
   I32, U8 and Bool tensors are not tested.
8. **Untested configurations.** The `ferrum-0.5.0` branch was tested with
   `cargo test --workspace` (debug profile, default features) on Linux x86_64
   with Rust 1.100.1 and with the minimum, Rust 1.83, and with
   `cargo test -p ferrum-core --no-default-features` (82 passed). It was
   built, all targets, with the `metal`, `simd`, `openblas`, `gloo` and `mpi`
   features. Not tested:
   - any GPU, and the `cudarc` feature of `ferrum-cuda` (does not compile, #10);
   - what the `openblas` and `simd` features of `ferrum-ops`, `metal`, and
     the `gloo`/`mpi` features of `ferrum-distributed` do (built only), and
     the `nccl` feature (does not compile, #10);
   - macOS, Windows, and non-x86_64 targets;
   - `cargo test --release`;
   - multi-process distributed training;
   - concurrent use of tensors from several threads, beyond the in-place lock
     tests in `ferrum-core/tests/inplace_alias.rs`;
   - the CI workflow itself on GitHub (its fixture check and Rust 1.83 steps
     were run locally).
9. **FP16 matmul uses a CUDA-12-deprecated algorithm constant**
   (`CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99`), chosen from earlier measurements
   that have not been reproduced since. Up to 0.5.0 the FP16 path also passed
   its operands in the wrong order (see [GPU status](#gpu-status)), so those
   measurements did not compute `A·B`. See `ferrum-cuda/src/cublas.rs`.
10. **Two GPU features do not compile, so `cargo build --all-features`
    fails.** Neither needs a GPU or a CUDA toolkit to build; their code no
    longer matches the APIs it calls. Neither has been run on any GPU. CI
    builds every other feature (`ferrum/metal`, `ferrum-core/metal`,
    `ferrum-ops/simd`, `ferrum-ops/openblas`, `ferrum-distributed/gloo`,
    `ferrum-distributed/mpi`).
    - `ferrum-distributed/nccl` (`src/nccl_backend.rs`), 28 errors:
      `no method named as_ptr found for &Tensor` (6) and `for &mut Tensor` (3),
      `no method named as_mut_ptr found for &mut Tensor` (5) (E0599);
      `NcclResult doesn't implement Debug` (10, E0277); `mismatched types:
      expected f64, found f32` (2) and `expected i32, found usize` (2) (E0308).
    - `ferrum-cuda/cudarc` (`src/cudarc_backend.rs`, cudarc 0.19.8), 6 errors:
      `unresolved import cudarc::cublas::result::GemmConfig` and
      `unresolved imports cudarc::driver::CudaDevice, CudaDeviceBuilder`
      (E0432); `no method named launch found for struct CudaFunction` (3) and
      `no method named device found for &CudaSlice<f32>` (E0599).

---

## Quick Start

Requires Rust 1.83 or newer (`rust-version` in `Cargo.toml`; CI builds with 1.83).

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

### Train a 1M-parameter character LM on Tiny Shakespeare (CPU)

```bash
curl -L -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
RAYON_NUM_THREADS=4 cargo run --release -p ferrum-examples --example train_shakespeare -- \
    --data input.txt --out run-ferrum
```

A decoder-only transformer (`ferrum_examples::lm`: RMSNorm, RoPE causal
attention, SwiGLU; 5 layers, d_model 128, 4 heads, 1,006,208 parameters)
trained for 2000 steps of 16×128 characters with AdamW, gradient clipping at
1.0 and warmup + cosine learning rate. `run-ferrum/` gets `metrics.jsonl`
(loss per step, validation loss every 100 steps), `checkpoint.ckpt`
(`--resume` continues bit-for-bit) and `sample.txt`. The flags are listed at
the top of `ferrum-examples/examples/train_shakespeare.rs`.

Expected validation loss: about 4.20 at step 0, 2.28 at step 100 and
**1.52–1.55 at step 2000**. On this machine it is 1.5321, identical to the
last digit in three full runs on three builds (before and after each speed
change), as are all 21 evaluations and the sample. The PyTorch twin,
`ferrum-examples/examples/train_shakespeare.py` (`--data input.txt --out
run-torch --threads 4`), starts from the same weights and sees the same
batches: the two losses agree to 1e-6 over the first steps, PyTorch ends at
1.5412, and the largest gap between the curves (sampled every 100 steps) is
0.017.

Runtime, measured 2026-12-06 on the Intel Core i5-7360U described below
(2 cores, 4 threads, `RAYON_NUM_THREADS=4`; browser closed, desktop and an
idle Steam client running), commit 76afac4: **18 minutes** for the whole
command (17 min 48 s, evaluations and checkpoints included) and 0.6 GB peak
memory. Steady training runs at **4,481 tokens/s** (median of 3 runs of
steps 11–40: 4,485, 4,481, 4,414). PyTorch 2.15.0 (CPU wheel) on the same
threads runs at 12,762 tokens/s and takes 6.5 minutes, so FERRUM is 2.8×
slower. At the start of 0.5.0 work FERRUM took 58 minutes (1,315 tokens/s);
see the 0.5.0 changelog for what changed.

### GPU check (requires NVIDIA GPU; logs from an A100 and a T4, see GPU status)

```bash
cargo run --release --example gpu_smoke          # correctness gate: run this first
cargo run --release --example gpu_matmul_bench   # vs gpu_matmul_bench.py (PyTorch)
cargo run --release --example train_shakespeare -- --data input.txt --device cuda
cargo run --release --example gpu_profile -- --data input.txt --profile   # calls and time per step
bash colab_gpu_check.sh                          # all of the above + PyTorch, batch sweep, CIFAR-10; one log
```

### CPU matmul performance

`Tensor::matmul` (used by `Linear` and attention) runs on the
[`gemm`](https://crates.io/crates/gemm) crate: packed SIMD kernels,
multithreaded on rayon's pool, reading strided operands without copying. Set
the thread count with `RAYON_NUM_THREADS`.

Measured 2026-12-05 on an Intel Core i5-7360U (2 cores, 4 threads, AVX2,
16 GB RAM), Linux, `ferrum-0.4.0` at commit d801527 built with `--release`,
against PyTorch 2.15.0 (CPU wheel) with `torch.set_num_threads` set to the same
count. Browsers were closed; the desktop and an idle Steam client were running.
GFLOP/s (2·M·N·K per product), from 5 runs of each framework alternating with
5-second pauses; each run is the median of at least 3 timed products after a
warm-up. Higher is better.

| Shape | Threads | FERRUM median | FERRUM best | PyTorch median | PyTorch best | FERRUM / PyTorch (median) |
|---|---:|---:|---:|---:|---:|---:|
| 64×64 @ 64×64 | 1 | 71.5 | 71.7 | 69.5 | 69.9 | 1.03 |
| 64×64 @ 64×64 | 2 | 71.1 | 71.6 | 68.0 | 68.4 | 1.05 |
| 64×64 @ 64×64 | 4 | 70.4 | 71.7 | 59.6 | 60.0 | 1.18 |
| 256×256 @ 256×256 | 1 | 88.9 | 89.6 | 101.9 | 102.1 | 0.87 |
| 256×256 @ 256×256 | 2 | 138.8 | 139.3 | 174.3 | 174.5 | 0.80 |
| 256×256 @ 256×256 | 4 | 142.4 | 142.5 | 166.2 | 166.5 | 0.86 |
| 512×512 @ 512×512 | 1 | 87.2 | 88.4 | 100.8 | 103.0 | 0.87 |
| 512×512 @ 512×512 | 2 | 153.0 | 154.9 | 168.9 | 169.5 | 0.91 |
| 512×512 @ 512×512 | 4 | 148.2 | 154.1 | 175.3 | 175.4 | 0.85 |
| 1024×1024 @ 1024×1024 | 1 | 80.6 | 81.6 | 102.7 | 103.2 | 0.78 |
| 1024×1024 @ 1024×1024 | 2 | 142.5 | 143.7 | 181.2 | 181.7 | 0.79 |
| 1024×1024 @ 1024×1024 | 4 | 150.6 | 150.7 | 175.5 | 176.0 | 0.86 |
| 512×256 @ 256×1024 | 1 | 85.9 | 87.5 | 103.7 | 105.0 | 0.83 |
| 512×256 @ 256×1024 | 2 | 150.2 | 150.6 | 179.2 | 179.6 | 0.84 |
| 512×256 @ 256×1024 | 4 | 149.4 | 149.8 | 175.4 | 176.8 | 0.85 |
| 8×128×256 @ 256×256 | 1 | 84.2 | 85.6 | 103.7 | 105.5 | 0.81 |
| 8×128×256 @ 256×256 | 2 | 142.5 | 143.1 | 182.3 | 183.1 | 0.78 |
| 8×128×256 @ 256×256 | 4 | 143.9 | 144.3 | 178.8 | 179.1 | 0.81 |
| 32×128×64 @ 32×64×128 | 1 | 72.3 | 73.1 | 89.9 | 90.4 | 0.80 |
| 32×128×64 @ 32×64×128 | 2 | 115.2 | 116.0 | 158.9 | 159.4 | 0.72 |
| 32×128×64 @ 32×64×128 | 4 | 115.3 | 117.5 | 160.7 | 161.2 | 0.72 |

FERRUM reaches 72–91% of PyTorch's speed from 256² up, at every thread count,
and is slightly faster at 64². Both gain little from 2 to 4 threads: the CPU
has 2 physical cores. Before 0.4.0, `Tensor::matmul` was a naive loop at
0.3–1.4 GFLOP/s and had no batched form.

To reproduce:

```bash
RAYON_NUM_THREADS=4 cargo run --release -p ferrum-examples --example matmul_bench
python ferrum-examples/examples/matmul_bench.py 4   # needs torch
```

---

## Architecture

```
ferrum (facade)
 ├── ferrum-core      Tensor, Shape, DType, Device, Storage (CPU + CUDA alloc)
 ├── ferrum-cuda      CUDA Driver API, cuBLAS, NVRTC fusion — all via dlopen
 ├── ferrum-autograd  Gradient tape, backward pass
 ├── ferrum-ops       Standalone matmul variants (tiled/parallel/BLAS; slow)
 ├── ferrum-nn        Layers: Linear, Conv, RNN/LSTM/GRU, RMSNorm, RoPE attention, SwiGLU
 ├── ferrum-optim     SGD, Adam, LR schedulers, grad scaler
 ├── ferrum-data      DataLoader, datasets, samplers, transforms
 ├── ferrum-distributed  ProcessGroup, DDP scaffolding (collectives simulated only)
 ├── ferrum-serialize Safetensors-style save/load, training checkpoints
 └── ferrum-examples  XOR, CIFAR-10, Shakespeare char LM, MNIST (forward-only), GPU bench, grad probe
```

`Device::default()` returns `Cuda(0)` when a GPU is detected, else `Cpu`.
Given limitation #1, pass `Device::Cpu` explicitly for training today.

---

## Roadmap (honest ordering)

1. **Run the CUDA paths** — run `gpu_smoke`, the GPU in-place ops and GPU
   training on real hardware; guard `ferrum-cuda`'s matmul.
2. **`cublasLt` matmul** — workspace + heuristic algorithm search for FP16
   matmul (only after item 1 has measured the current path).
3. **Multi-threaded CPU matmul** — close the gap to PyTorch on several threads;
   route or retire the slow `ferrum-ops` kernels.
4. **Backward coverage for conv/recurrent/attention and the other guarded
   ops** — make them trainable, with gradient checks.
5. **Real distributed collectives** (Gloo over TCP, then NCCL), serialization
   tests, ONNX export — after the above.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The highest-impact areas are exactly
the roadmap items above.

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Acknowledgments

Inspired by PyTorch, Candle (HuggingFace), and Burn (Tracel).
Built by [Pratik Acharya](https://github.com/pratikacharya1234).
