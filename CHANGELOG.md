# Changelog

All notable changes to FERRUM. Versions follow [SemVer](https://semver.org/);
while the version is 0.x, a minor release may break the API.

## Unreleased

### Added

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

### Changed

- `gelu` computes `Φ(x)` with `libm::erfc` (new dependency of `ferrum-nn`)
  instead of a polynomial `erf` approximation with absolute error up to
  1.5e-7; `erfc` also keeps its precision for large negative inputs.
- `softmax` returns `InvalidAxis` for an out-of-range `dim`; it panicked.
- `loss::softmax` is now the same function as `activation::softmax`.
- RELEASE_NOTES, IMPLEMENTATION_STATUS, IMPLEMENTATION_ROADMAP, QUICKSTART,
  CONTRIBUTING and docs/API_REFERENCE no longer claim A100 results (smoke
  tests, benchmarks, CIFAR-10 GPU training, speed-up): nothing in the
  repository backs them. Old test counts are removed.
- CI regenerates all eight PyTorch reference fixtures, not two, and compares
  them within the tests' 1e-5 tolerance instead of byte for byte
  (`.github/scripts/check_fixtures.py`): PyTorch's CPU kernels can round the
  last printed digit differently on another machine.
- The L1, smooth-L1, softmax and log_softmax forward-only cases left
  `op_reference`; `backward_reference` checks them with their gradients.

### Fixed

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
  `MultiHeadAttention` and positional encoding, `RNNCell`, `LSTMCell`,
  `GRUCell` and the sequence RNN / LSTM / GRU layers, `Dropout` (training mode
  with `p > 0` only).
- Activations: `gelu`, `silu`, `LeakyReLU`, `ELU`, `softmax`, `log_softmax`.
- Losses: `l1_loss`, `smooth_l1_loss`, `nll_loss`.
- Tensor ops: `narrow`, `max_dim`, `min_dim`, `to_dtype`, `to_device` (between
  devices; same-device is a no-op), `mul_scalar_inplace`.
- Raw kernels: `matmul_tiled`, `matmul_parallel`, `matmul_blas` in `ferrum-ops`.
- Quantization and mixed precision: `QuantizedLinear`, `QuantizedConv2d`,
  `quantize_tensor`, `to_half`, `to_bfloat16`.

Several of these, notably `gelu`, `LeakyReLU`, `ELU`, `softmax` and the L1
losses, were built from differentiable tensor ops in 0.2.0, so a gradient did
flow through them. The 0.2.0 versions computed something different from
PyTorch (tanh-approximate GELU, softmax over the whole tensor regardless of
`dim`, `nll_loss` as soft-target cross-entropy, L1 via `sqrt(x²)`). 0.3.0
computes the PyTorch values but has no backward for them yet. For a trainable
classifier, build log-softmax from tensor ops as `examples/cifar10.rs` does,
and use `cross_entropy_loss`, `mse_loss` or `bce_loss`.

### Changed values

- **GELU is exact.** `gelu` uses `0.5·x·(1 + erf(x/√2))`, PyTorch's default.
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
  fixture regeneration diff, and a CIFAR-10 subset smoke run.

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

### Known limits

See [Known Limitations](README.md#known-limitations) in the README. In short:
no CUDA code path has been run for this release; the raw `ferrum-cuda` matmul
is not gradient-guarded; `cargo build -p ferrum-core --no-default-features` does
not compile; and the configurations listed there are untested.

## 0.2.0

GPU op dispatch and the `ferrum-cuda` runtime-loaded CUDA layer. See
[RELEASE_NOTES.md](RELEASE_NOTES.md).
