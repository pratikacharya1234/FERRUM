# Changelog

All notable changes to FERRUM. Versions follow [SemVer](https://semver.org/);
while the version is 0.x, a minor release may break the API.

## Unreleased (perf-b3)

Measurement only; no kernel changed.

- Evidence (T4, batch 256, log `gpu_check_20261208-075333Z.log` at 255d63f):
  mul (220 calls, 246 ms), add (224, 128 ms) and copy_strided (168, 51 ms)
  are 78% of the profiled step.
- Per-launch attribution, on only in the attribution steps: every kernel
  launch and cuBLAS call records op, phase, layer, input shapes and
  strides, `contig`/`bcast`/`strided` flags, output shape, grid x block,
  and the bytes it must read plus write. `gpu_profile` aggregates by
  (phase, layer, op, operands, flags) and prints the top 30 by GPU time
  (`--launch-top`) with calls, ms per call, achieved GB/s and percent of
  peak, a sum check against the launch counter, and a `PROFILE_LAUNCHES`
  line. The peak is `2 x memory clock x bus width / 8` from
  `CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE` and `_GLOBAL_MEMORY_BUS_WIDTH`,
  printed with the GPU name; `--peak-gbs` now only overrides it (the
  softmax floors use the same value instead of a fixed 320 GB/s).
- `DeviceProperties` gains `memory_clock_khz`, `memory_bus_width_bits` and
  `peak_memory_bandwidth()`. The CUDA stub reports A100 80GB values.

## Unreleased (perf-b2)

Stage 1 of the per-token work: softmax only. No other kernel changed.

- Evidence (T4, batch 256, log `gpu_check_20261208-071219Z.log` at 84124b7):
  softmax was 5 calls, 76.8 ms per step, 15.4 ms per call, 11.1% of the
  profiled step. It runs on the attention scores, `[B, H, T, T]` =
  `[256, 4, 128, 128]` F32, along the last axis (rows of 128). Reading x and
  writing y once is 134 MB, a floor of 0.42 ms per call at a T4's 320 GB/s;
  the old kernel took about 37x that. `gpu_profile` now prints the shape,
  dtype, axis and this floor for softmax, log_softmax and softmax_backward
  (`--peak-gbs`, default 320; perf-b3 reads it from the device).
- Forward, last axis: a row-parallel kernel replaces the one-thread-per-row
  kernel: one warp per row up to 1,024 elements, one 256-thread block per
  row above, coalesced loads, warp-shuffle reductions, max-subtracted.
  softmax and log_softmax share it. Other axes keep the old kernel.
- Backward, last axis on the GPU: `dx = y * (g - sum(g * y))` is one fused
  kernel instead of four launches (mul, sum_dim, sub, mul). Per step this
  removes 15 launches (20 -> 5): a batch-16 step makes 1,583 kernel launches
  without gradient clipping and 1,631 with it (1,598 and 1,646 before).
- `gpu_smoke`: 27 new checks (151 in all): softmax forward and gradient
  against the CPU for rows of 1, 5, 32, 33, 128, 1000 and 4097, large values
  (about 5e4, which overflow without the max subtraction), rows of equal
  values, a causal-masked `[2,3,16,16]`, log_softmax with rows of 4097, and
  a check that the backward is one launch.

No speed claim: the next Colab log decides.

## Unreleased (perf-b1)

Measurement only; no kernel changed.

- Per-op attribution: every kernel launch and cuBLAS call is tagged with its
  op, and with the phase (forward, backward, optimizer) and layer type set by
  `ferrum_core::gpu::phase_scope` / `layer_scope`. The autograd graph keeps
  each op's layer for its backward. `gpu_profile` prints the top 15 ops by
  launch count and by GPU time, launches by phase and layer, and a
  `PROFILE_OPS` line. Attribution is off by default and off for the timed
  steps: scopes, layer capture and `record_op` then only check a flag.
- `colab_gpu_check.sh` profiles one step at batch 16 and at batch 256, each
  with its own tables and `PROFILE_OPS` line, and checks at both sizes that
  the groups sum to the launch counter. The batch sweep runs `gpu_profile
  --no-ops`.
- Correction to 0.5.1: a step does not make a fixed 1,612 kernel launches.
  It makes **1,598 without gradient clipping and 1,646 with it** (clipping
  scales the 48 parameter gradients, one launch each). The 1,612 in the
  0.5.1 notes and GPU logs is the **average over the 20 measured steps**
  (1612.4: 6 of 20 steps clipped).
- `colab_gpu_check.sh`: a TF32 check skipped on a GPU below compute
  capability 8.0 is NA (not applicable) and no longer makes the RESULT
  NOT PASSED; it reads `ALL APPLICABLE CHECKS PASSED (N not applicable on
  this GPU)`. Tested against the saved T4, A100 and L4 logs.

## 0.5.1 — 2026-12-07

GPU fixes and GPU training. Run on an NVIDIA A100 at 6be8679 (two
`colab_gpu_check.sh` logs, 17 of 17 checks passed in each) and on a Tesla T4
at a5d1eb0 (14 passed, 0 failed, the 3 TF32 checks skipped because a T4 has
no TF32; `gpu_smoke` 124 of 124), and earlier on a T4 at f39a901; see the
README's "GPU status".

### Fixed

- **`neg` on CUDA**: `Tensor::neg` went through `scalar_op` with an op name
  the CUDA dispatch did not handle, and returned an error.
- **FP16 GEMM**: `gemm_ex`/`hgemm` passed the operands in the wrong order for
  row-major data; they now use the same order as `sgemm`, with
  `CUBLAS_COMPUTE_32F`.
- **CUDA graph capture**: it resolved `cuStreamEndCapture_v2`, which does not
  exist; it now uses `cuStreamEndCapture` and `cuGraphInstantiateWithFlags`.
- **Fused-kernel codegen**: a generated kernel declared a local with the same
  name as a parameter (NVRTC: `"input_0" has already been declared`).
- **`norm::LayerNorm` and `BatchNorm1d` weights now train**: their weight and
  bias were created without `requires_grad`.
- Batched/broadcast `Tensor::matmul`, RoPE and the causal mask on CUDA
  tensors.
- `cat`, `argmax`, `argmin`, `max_dim`, `min_dim` and `to_dtype` read CUDA
  memory directly from the host, which is invalid. They have no GPU kernel:
  they now copy each input to the host with `cuMemcpyDtoH`, compute there
  and upload the result. `eye`, `arange` and `linspace` are built on the
  host and uploaded, with no device-to-host copy. `gpu_smoke` checks each
  against the CPU and counts its device-to-host copies exactly (one per
  input for the first six, none for the last three).

### Changed

- `Tensor::matmul` on CUDA is full FP32 by default. It used to set cuBLAS's
  deprecated `CUBLAS_TENSOR_OP_MATH`, which allows FP16 down-conversion.
  TF32 is opt-in: `ferrum_cuda::set_allow_tf32(true)` or
  `FERRUM_ALLOW_TF32=1`.

### Added

- `Module::to_device` for every `ferrum-nn` layer, `Sequential` and the
  transformer blocks; `Module::device()` errors when parameters are on more
  than one device. Optimizers check gradient devices; checkpoints load onto
  a chosen device (`load_checkpoint_to`).
- On-device CUDA kernels for softmax, log_softmax, GELU, SiLU and embedding
  (forward and backward), with no host round trip.
- Strided batched GEMM: both-batched `Tensor::matmul` on CUDA is one
  `cublasSgemmStridedBatched` call instead of one cuBLAS call per matrix.
- A caching allocator for CUDA tensor storage: freed blocks are reused by
  size. `FERRUM_CUDA_CACHE=0` disables it; `ferrum_core::gpu::empty_cache()`
  releases the cached blocks.
- CUDA call counters (`ferrum_core::gpu::stats()`, with an optional timing
  mode, `FERRUM_GPU_PROFILE=1`) and the `gpu_profile` example, which reports
  calls, bytes and time per training step; `tools/cuda_stub` for counting
  calls without a GPU.
- `train_shakespeare --device cuda`, and `--device` in its PyTorch twin.
- `colab_gpu_check.sh` and `GPU_CHECK.md`: one command that builds and runs
  `gpu_smoke` (124 checks, GPU against CPU with gradients), the `ferrum-cuda`
  GPU tests, a matmul benchmark, 200 Shakespeare training steps and a batch
  sweep in FERRUM and PyTorch on the same GPU, a one-step profile and
  CIFAR-10 (`FERRUM_SKIP_CIFAR=1` turns it off), and writes one log.

## 0.5.0

This release trains a small language model end to end on the CPU: a
1M-parameter character-level decoder on Tiny Shakespeare, with checkpoints
that resume bit-for-bit and a PyTorch twin that starts from the same weights
and sees the same batches. It also makes CPU training 3.4× faster.

### Changed behaviour

- **Gradients are bit-reproducible.** The autograd engine visited nodes in
  `HashMap` order, so when several gradients reached one tensor (residual
  streams, shared weights) they were summed in a different order on each
  backward. Nodes are now visited in creation order. Gradients can differ
  from 0.4.0 in the last bits; the same program now gives the same bits on
  every run.
- **`ferrum-serialize` writes tensors in name order**, so saving equal
  contents twice gives identical files. The encoding is unchanged and older
  files still load.

### Added

- `ferrum-data::text`: a `Tokenizer` trait and `CharTokenizer` (sorted
  character vocabulary; unknown characters and ids are errors),
  `split_by_position` (first fraction trains, the rest validates),
  `SplitMix64`, and `WindowSampler`, the data loader for language modelling:
  random `[batch, seq]` input/target windows from a seed, resumable through
  `rng_state` / `set_rng_state`.
- `ferrum-optim`: `AdamW` (alias of `Adam`, whose weight decay is already
  decoupled) with `state()` / `load_state()`; `clip::clip_grad_norm_`,
  `clip_grad_value_` and `grad_norm`, which change `param.grad()` in place as
  `torch.nn.utils` does; `WarmupCosineLR` (linear warmup, cosine to `min_lr`,
  the same as PyTorch's `SequentialLR(LinearLR, CosineAnnealingLR)`).
- `ferrum-serialize`: training checkpoints (`Checkpoint { tensors, scalars }`)
  with named `u64` scalars, written to `<path>.tmp` and renamed into place.
- `ferrum-examples::lm`: a tiny decoder LM (RMSNorm, RoPE causal attention,
  SwiGLU) and a `Trainer` with AdamW, clipping, the warmup-cosine schedule,
  fixed-window validation, checkpoint save/resume (weights, AdamW moments,
  step, sampler state, config and vocabulary, all checked on resume) and
  temperature sampling.
- `examples/train_shakespeare.rs` and its PyTorch twin `train_shakespeare.py`:
  per-step JSON metrics (`metrics.jsonl`: loss, lr, grad_norm, tokens/s,
  elapsed; validation and train-eval loss every 100 steps), checkpoints,
  `--stop-at` / `--resume`, and a text sample at the end. The README gives
  the command, the expected loss and the runtime.
- The workspace and every crate are at version 0.5.0 (0.4.0 was released
  with the version still at 0.3.0).

### Tests

- Against PyTorch (`ferrum-optim/tests/train_step_reference.rs`): AdamW over 8
  steps, gradient clipping, the learning-rate schedule, and 12 steps of all
  three together; worst relative error 2.4e-7.
- Exact resume: `ferrum-examples/tests/checkpoint_resume.rs` (8 straight steps
  equal 4 + save + resume + 4 in loss bits, weights and validation loss), the
  optimizer state round trip, a bit-exact checkpoint round trip, and
  identical bytes for identical checkpoints.
- `ferrum-autograd/tests/deterministic_backward.rs`, and unit tests for the
  tokenizer, split, sampler and the new elementwise kernel.
- `ferrum-examples/tests/metrics_and_sample.rs`: every `metrics.jsonl` line
  is one JSON object with exactly the documented fields (non-finite values
  are written as `null`, so a diverged run still parses), and `sample` gives
  the same text for the same model and seed.
- Over a full 2000-step run the FERRUM and PyTorch validation losses differ
  by at most 0.017 (1.5321 and 1.5412 at the end). The validation loss itself
  is checked against PyTorch only by that run.

### Performance

`train_shakespeare` on a 2-core i5-7360U with 4 threads, median of 3 runs of
steady training. Every change gives the same losses, gradients and sample bits
as before it.

| Change | tokens/s |
|---|---:|
| 0.4.0 | 1,315 |
| Elementwise ops (`add`, `mul`, ...) work row by row and split large outputs across threads, instead of recomputing an N-d index per element on one thread | 2,799 |
| `contiguous` copies use the same kernel | 3,712 |
| Outputs that are fully overwritten (elementwise, scalar ops, matmul) are no longer zero-filled first | 4,436 |

The whole 2000-step run went from 58 minutes to 18 (4,481 tokens/s in the
final measurement). PyTorch 2.15.0 on the same threads does 12,762 tokens/s.
Splitting elementwise work into one piece per thread, to reduce rayon's
spin-waiting, was tried and not kept: it was 0.8–1.1% slower in an
interleaved comparison.

### Dependencies

- Updated crates with RustSec advisories: `openssl` 0.10.82, `rand` 0.8.8 /
  0.9.5, `crossbeam-epoch` 0.9.21, `anyhow` 1.0.105, `memmap2` 0.9.12,
  `rustix` 1.1.6, `webpki-root-certs` 1.0.12; `tar` 0.4.46 (Dependabot).
  `cargo audit` reports no vulnerabilities; `bincode` and `paste` are
  reported unmaintained.

### Known limits

- `cargo build --all-features` fails, as in 0.4.0. Two GPU features do not
  compile; neither needs a GPU or CUDA toolkit to build, and neither has been
  run on any GPU:
  - `ferrum-distributed/nccl`: `libc` is now declared (that was 4 errors);
    28 remain because the backend calls `Tensor::as_ptr` / `as_mut_ptr`,
    which no longer exist (14, E0599), formats `NcclResult` with `{:?}`
    without `Debug` (10, E0277), and passes `f32` for `f64` and `usize` for
    `i32` (4, E0308).
  - `ferrum-cuda/cudarc`: written for an older cudarc; with 0.19.8,
    `GemmConfig`, `CudaDevice` and `CudaDeviceBuilder` no longer exist (E0432),
    nor `CudaFunction::launch` (3) or `CudaSlice::device` (E0599).

  CI now builds every other feature (`metal`, `simd`, `openblas`, `gloo`,
  `mpi`).

## 0.4.0 — 2026-12-05

### Bugs in 0.3.0, fixed here

If you use 0.3.0, check whether these affect you. The first two give wrong
numbers without an error.

- **`matmul` on a row slice gave wrong values, silently.** The CPU kernel
  ignored a tensor's storage offset, so a view that starts past row 0 of its
  storage (`narrow` along dim 0, and `squeeze`/`unsqueeze`/`reshape` of such a
  view) was multiplied as if it started at row 0. `narrow` errors on the
  gradient tape, so this hit inference and code outside the tape. Copying the
  view with `to_vec` / `from_slice` first avoids it in 0.3.0.
- **`log_softmax` underflowed, and cross-entropy built on it returned NaN.**
  `log_softmax` was `log(softmax(x))`: once one logit led another by about 100
  (f32 `exp` underflow) that entry became `-inf` instead of a large negative
  number. `cross_entropy_loss(log_softmax(x), onehot)` then returned `NaN`
  (`0 · -inf` for the non-target classes) and its gradient was `NaN`;
  `nll_loss` returned `inf`. Smaller gaps were computed correctly.
- **The backward of a matrix-vector product failed** with a shape error
  (`t()` on the 1-D operand). Loud, not silent.
- **`init_process_group` could not be retried.** A failed call (e.g.
  `rank >= world_size`) left the group marked initialized, so every later call
  returned `AlreadyInitialized` until `destroy_process_group`.
- **`cargo build -p ferrum-core --no-default-features` did not compile**
  (`Send`/`Sync` impls for a CUDA-only type were not feature-gated).
- **The declared minimum Rust version was wrong.** `rust-version` said 1.75,
  but the 0.3.0 lockfile needs 1.81 (`half` 2.7; `rayon` 1.11 needs 1.80).
- `Embedding::with_padding_idx` dropped `requires_grad` from the weight. In
  0.3.0 `Embedding` had no backward, so the only visible effect was that
  `parameters()` returned a weight that did not require a gradient.
- `ferrum-distributed`'s tests `test_init_destroy` and `test_get_rank_world_size`
  shared the global process group across test threads and failed about 1 run
  in 30 (test-only).

### Breaking changes

- **Minimum Rust version is 1.83.** The new matmul kernel depends on `gemm`
  0.19, whose `pulp` dependency needs 1.83 (checked with the 1.81, 1.82 and
  1.83 toolchains). CI now builds and tests with 1.83.
- **`Embedding` with `padding_idx` returns the stored row**, as PyTorch does,
  instead of forcing zeros. The row is zero after `with_padding_idx` and gets no
  gradient, so it stays zero in training; only a weight loaded with a non-zero
  padding row gives different output.

### Changed behaviour

- **`silu` and `Embedding` train.** In 0.3.0 they returned an error on the tape
  when a gradient was needed; they now record a backward. Repeated indices
  accumulate their gradients and the `padding_idx` row gets none, as in PyTorch.
- **`matmul` accepts the shapes `torch.matmul` does**: stacks of matrices whose
  leading dimensions broadcast (`[b, m, k] @ [k, n]`, `[b, 1, m, k] @ [h, k, n]`)
  and 1-D operands (vector-matrix, matrix-vector, dot product), all with
  backward. 0.3.0 returned `NotImplemented` for anything but 2-D @ 2-D, 2-D @
  1-D and 1-D @ 2-D. Batch dimensions that do not broadcast are an error.
  Batched matmul on CUDA tensors returns `NotImplemented`; 2-D is unchanged.
- **`matmul` results can differ from 0.3.0 in the last bits.** The new kernel
  sums in a different order (blocked SIMD instead of a sequential loop).
- **`log_softmax` values change** where 0.3.0 underflowed (above) and by
  rounding elsewhere; the sum is accumulated in f64.
- `Embedding` rejects an out-of-range index, negative ones included, before
  doing any work (0.3.0 also errored, from inside the lookup loop).

### Added

- `RMSNorm`, `RotaryEmbedding`, `causal_mask`, `CausalSelfAttention` (rotary
  embeddings, no biases) and `SwiGLU` in `ferrum-nn`, built from differentiable
  ops. A 2-layer decoder built from them matches PyTorch in logits, loss, every
  parameter gradient and one AdamW step (`ferrum-examples/tests/tiny_transformer.rs`).
- `Linear::from_weights` builds a layer from existing tensors.
- `examples/matmul_bench.rs` and `matmul_bench.py`: the same CPU matmul
  benchmark for FERRUM and PyTorch.

### Performance

- CPU `matmul` uses the `gemm` crate (packed SIMD kernels, multithreaded on
  rayon's pool; `RAYON_NUM_THREADS` sets the thread count) and reads strided
  operands without copying them. On a 2-core i5-7360U, 1024×1024 went from
  0.3 GFLOP/s to 81 on 1 thread and 151 on 4 (medians); PyTorch 2.15 reaches
  103 and 176 there. From 256² up FERRUM is at 72–91% of PyTorch; the README
  has the full table. `ferrum_ops::matmul_tiled` / `matmul_parallel` are
  unchanged and still slow.

## 0.3.0 — 2026-12-04

This release makes FERRUM's results match PyTorch where it claims to, and makes
ops that cannot compute a gradient say so instead of dropping it. Several
values change; read **Breaking changes** and **Changed values** before upgrading.

### Breaking changes

- **`batch_norm` takes a `momentum` argument.** The new signature is
  `batch_norm(input, running_mean, running_var, weight, bias, training, momentum, eps)`.
  `momentum` sits between `training` and `eps`; both are `f64`, but the argument
  count changed, so 0.2.0 calls fail to compile rather than silently swapping
  values. Pass `0.1` for PyTorch's default.
  - In training mode `batch_norm` now normalizes each feature over the batch
    (biased variance) and updates `running_mean` / `running_var` in place
    (unbiased variance, as PyTorch stores). 0.2.0 used one mean and variance for
    the whole tensor and never updated running statistics, so eval mode used the
    initial values.
  - Input must be `[N, C]` with `N >= 2` in training; parameters must match `C`.
    Other shapes are an error. Eval mode requires both running statistics.
  - `BatchNorm1d` gains `from_params`, `running_mean` and `running_var`, and its
    `forward` delegates to `batch_norm`.
- **Ops without a backward now error when a gradient is needed** (see below).
  Code that called them on the tape with inputs that require gradients ran in
  0.2.0 and fails in 0.3.0.
- **In-place ops reject overlapping targets.** `add_inplace`, `sub_inplace` and
  `mul_scalar_inplace` return an error when `self` has a stride of 0 on a
  dimension longer than 1 (for example a tensor from `expand`). Call
  `contiguous()` first.

### Ops that now error in training

In 0.3.0 these ops return `NotImplemented` when autograd is recording **and** an
input requires a gradient. Outside the tape, or with inputs that do not require
gradients, they run as before. 0.2.0 had no such guard: these ops returned a
result with no gradient attached, so training through them silently left
earlier parameters unchanged, or computed a gradient of the wrong function.

- Layers: `Conv1d`, `Conv2d`, max / avg / adaptive-avg pooling, `Embedding`,
  `MultiHeadAttention` and positional encoding, `LSTMCell`, `GRUCell` and the
  sequence RNN / LSTM / GRU layers.
- Activations: `silu`, `LeakyReLU`, `ELU`.
- Losses: `nll_loss`.
- Tensor ops: `narrow`, `max_dim`, `min_dim`, `to_dtype`, `to_device` (between
  devices; same-device is a no-op), `mul_scalar_inplace`.
- Raw kernels: `matmul_tiled`, `matmul_parallel`, `matmul_blas` in `ferrum-ops`.
- Quantization and mixed precision: `QuantizedLinear`, `QuantizedConv2d`,
  `quantize_tensor`, `to_half`, `to_bfloat16`.

`LeakyReLU`, `ELU` and `nll_loss` were built from differentiable tensor ops in
0.2.0, so a gradient did flow through them, but 0.2.0 computed something
different from PyTorch (`nll_loss` was soft-target cross-entropy). 0.3.0
computes the PyTorch values but has no backward for them yet. For a trainable
classifier, use `log_softmax` with `cross_entropy_loss` and one-hot targets.

Not guarded, because they have a backward: `gelu`, `softmax`, `log_softmax`,
`Dropout`, `l1_loss` and `smooth_l1_loss` (see **Added**; their 0.2.0 versions
were tanh-approximate GELU, softmax over the whole tensor regardless of `dim`,
and L1 via `sqrt(x²)`), and `RNNCell`, which is built from differentiable ops.
`RNNCell`'s input gradient matches PyTorch; its weight gradients are not
checked against PyTorch.

### Changed values

- **GELU is exact.** `gelu` uses `0.5·x·(1 + erf(x/√2))`, PyTorch's default,
  computed as `0.5·x·erfc(−x/√2)` with `libm` (new dependency of `ferrum-nn`).
  0.2.0 used the tanh approximation; outputs differ by up to 4.7e-4 (largest
  near x = −2.7).
- **Adaptive average pooling matches PyTorch.** Each bin ends at
  `ceil((i+1)·in/out)`; 0.2.0 used `floor`, so the output was wrong whenever the
  input size is not a multiple of the output size. Sizes that divide evenly are
  unchanged.
- **Half and bfloat16 conversion rounds to nearest, ties to even.** `to_half`
  and `to_bfloat16` truncated the mantissa in 0.2.0, giving values up to one ulp
  below PyTorch's `.half()` / `.bfloat16()`. FP16 now also handles subnormals,
  underflow to zero and overflow to infinity. Results are bit-exact against
  PyTorch on the reference fixture.
- **`cross_entropy_loss` matches PyTorch's soft-target cross-entropy.** It sums
  over classes and averages over the batch. 0.2.0 averaged over every element
  (N·C), so its loss and gradient were C times too small. Loss values from
  `ferrum_nn::loss::cross_entropy_loss` grow by a factor of the class count (×10
  for 10 classes). With SGD, a learning rate tuned against 0.2.0 now takes steps
  C times larger; divide it by C to keep the old behaviour. Adam is unaffected
  by the constant factor. (The CIFAR-10 and MNIST examples define their own
  cross-entropy and are unchanged.)

### Changed

- `softmax` returns `InvalidAxis` for an out-of-range `dim`; it panicked.
- `loss::softmax` is now the same function as `activation::softmax`.
- RELEASE_NOTES, IMPLEMENTATION_STATUS, IMPLEMENTATION_ROADMAP, QUICKSTART,
  CONTRIBUTING and docs/API_REFERENCE no longer claim A100 results (smoke
  tests, benchmarks, CIFAR-10 GPU training, speed-up): nothing in the
  repository backs them. Old test counts are removed.

### Added

- **`Linear` accepts input with any number of leading dimensions**, for example
  `[batch, seq, in_features]`. It flattens the leading dims, multiplies, and
  restores them. 0.2.0 accepted 2-D input only, so `MultiHeadAttention` on
  `[batch, seq, embed]` failed inside `matmul`. 0-D input is an error.
- Autograd backward for `transpose`, `permute`, `reshape`, `unsqueeze`,
  `squeeze`, `expand` and `contiguous`. Views get their own gradient slot.
- `Storage::same_buffer` and `Storage::lock_write_read`.
- PyTorch reference tests (fixtures generated by the `gen_*_reference.py`
  scripts and committed) for autograd graphs, LayerNorm, BatchNorm, losses and
  ops, guarded layers, and dtype conversions; a gradient-guard test for every op
  listed above; and an XOR convergence test.
- CI (`.github/workflows/ci.yml`): locked build and test, XOR convergence,
  a CIFAR-10 subset smoke run, and a check that every PyTorch reference
  fixture regenerates within the tests' 1e-5 tolerance
  (`.github/scripts/check_fixtures.py`; not byte for byte, because PyTorch's
  CPU kernels can round the last printed digit differently on another machine).
- **Backward for `gelu`, `softmax`, `log_softmax`, dropout, `l1_loss` and
  `smooth_l1_loss`.** These no longer error on the tape. Forward values and
  input gradients match PyTorch float32 (`ferrum-nn/tests/backward_reference.rs`,
  fixture from `gen_backward_reference.py`), with the op's input as a leaf, an
  intermediate and reused.
  - `gelu` is the exact erf form; its gradient is `Φ(x) + x·φ(x)`.
  - `softmax` / `log_softmax` work along any `dim`. `log_softmax` is
    `log(softmax(x))`, so log-probabilities below about −103 become `-inf`.
  - Dropout's backward reuses the mask drawn in the forward pass.
  - The L1 losses pass gradients to both arguments; the subgradient at 0 is 0,
    as in PyTorch.
- `ferrum_nn::dropout_mask` and `ferrum_nn::dropout_with_mask(input, mask, p)`,
  for dropout with a caller-supplied mask. `Dropout::forward` uses them.
- A training test (`ferrum-examples/tests/gelu_dropout_train.rs`): a
  4 → 16 → 1 MLP with GELU and dropout must cut its loss by at least half.

### Fixed

- **Deadlock in `add_inplace` / `sub_inplace` when both tensors share storage**
  (for example `x.add_inplace(&x)`, or two overlapping views of one buffer).
  The source is copied first when it shares the target's buffer.
- **Deadlock when two threads run `a op= b` and `b op= a`.** The write and read
  locks are now taken in a fixed global order.
- **Deadlock when a thread reads one buffer twice** (`x.mul(&x)`,
  `x.matmul(&x)`) while another thread waits to write it. Storage read locks
  are now recursive.
- **In-place ops on views wrote the wrong elements.** `add_inplace`,
  `sub_inplace` and `mul_scalar_inplace` ignored the target's offset and strides,
  and the source's offset, on CPU: subtracting from `base.narrow(0, 2, 4)`
  changed `base[0..4]`. They now follow both tensors' layout.
- Autograd routed gradients to saved values instead of op inputs, so ops that
  save nothing (`sum`, `mean`, `exp`, `sigmoid`, `tanh`, `cat`, scalar ops…)
  never passed a gradient on. Backward also seeded whichever node `HashMap`
  order put last rather than the output's node.
- Views (`transpose`, `permute`, `reshape`) shared the base's gradient slot, so
  their gradients landed on the base untransposed.
- `layer_norm` normalized only the last dimension regardless of
  `normalized_shape`, and reduced broadcast-parameter gradients to the wrong
  shape for inputs with two or more leading dimensions.
- `QuantizedLinear::forward` multiplied by the untransposed weight and failed
  with a shape error on every call.
- The CIFAR-10 example exits with status 1 when training does not reduce the
  loss or test accuracy is below `CIFAR10_MIN_ACC`; it always exited 0 before.
- `Dropout` dropped every element whenever its clock-based seed was 0
  (xorshift stays at 0). The seed is now never 0, and a per-call counter keeps
  calls in the same nanosecond from drawing the same mask.

### Tests

Clean clone, `cargo test --workspace --locked --no-fail-fast`, Linux x86_64,
no GPU: **257 passed, 0 failed, 28 ignored, 19 GPU-skipped.** The ignored tests
are doc examples marked `ignore`. The GPU-skipped tests are `ferrum-cuda` unit
tests that return early without a CUDA device; libtest counts them as passed
(276 in its own total). The CIFAR-10 example (CPU, 5000 train / 1000 test
images, 3 epochs) trained from loss 1.92 to 1.38, test accuracy 39.5%.

### Known limits

See [Known Limitations](README.md#known-limitations) in the README. In short:
no CUDA code path has been run for this release; the raw `ferrum-cuda` matmul
is not gradient-guarded; `cargo build -p ferrum-core --no-default-features` does
not compile; and the configurations listed there are untested.

## 0.2.0

GPU op dispatch and the `ferrum-cuda` runtime-loaded CUDA layer. See
[RELEASE_NOTES.md](RELEASE_NOTES.md).
