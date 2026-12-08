# GPU check on Colab

`colab_gpu_check.sh` tests one commit on one GPU and writes everything to
`gpu_check_<UTC date-time>.log`. Each check in the log is PASS, FAIL, SKIP,
NA (not applicable on this GPU) or OFF (turned off); a check that did not run
is never PASS. With no GPU the script stops with exit code 2.

What it runs, in order:

1. `nvidia-smi` and the git commit.
2. Rust 1.83+, installed if missing.
3. A release build with `ferrum-core`'s `cuda` feature.
4. The `gpu_smoke` example: all 355 checks must pass. It runs every check and
   lists each failure.
5. The `ferrum-cuda` unit tests with `FERRUM_REQUIRE_GPU=1`, so the 19 GPU
   tests fail instead of returning early.
6. `gpu_matmul_bench` (F32, TF32, FP16, and `Tensor::matmul` in full FP32 and
   with TF32 allowed, each checked against an f64 reference) against
   `gpu_matmul_bench.py` (PyTorch) on the same GPU.
7. 200 steps of `train_shakespeare` on the GPU, in FERRUM (`--device cuda`)
   and in its PyTorch twin (`train_shakespeare.py --device cuda`), from the
   same weights and batches. Each must bring the mean training loss of steps
   191–200 to `LM_MAX_LOSS` or below (set in the script, with the CPU value
   it was derived from). The log prints tokens/s for both and the per-step
   loss difference.
8. `gpu_profile --profile` at batch 16 and at batch 256: per training step, kernel launches,
   cuBLAS calls, `cuMemAlloc`/`cuMemFree` calls, copies and bytes each way,
   syncs, and the time spent in cuBLAS, NVRTC kernels, copies, alloc/free and
   host. Timing syncs the device around every call, so that step is slower
   than a normal one; its speed comes from the untimed steps. The same timed
   steps are attributed per op: the top 15 ops by launch count and by GPU
   time, launches by phase (forward, backward, optimizer) and layer type,
   and a `PROFILE_OPS` line. Each launch is also described (op, phase,
   layer, input shapes and strides, `contig`/`bcast`/`strided` flags, output
   shape, grid x block, bytes read plus written); the top 30 groups by GPU
   time are printed with calls, ms per call, achieved GB/s and percent of
   the peak DRAM bandwidth, `2 x memory clock x bus width / 8` from the
   device attributes, with the GPU name; a `PROFILE_LAUNCHES` line follows.
   The check fails if either grouping does not sum to the launch counter.
9. A batch sweep: FERRUM and PyTorch tokens/s at batch 16, 64 and 256
   (sequence 128), and a fit of step time = fixed + per-token cost for each.
10. A 3-epoch CIFAR-10 run on `cuda:0`, unless `FERRUM_SKIP_CIFAR=1`; then it
    is reported as turned off, not as failed or skipped.

The summary ends with the wall time of each step.

On a GPU below compute capability 8.0 (a T4 is 7.5), the three TF32 matmul
checks are NA, because the GPU has no TF32, and do not stop a pass: the
RESULT line reads `ALL APPLICABLE CHECKS PASSED (3 not applicable on this
GPU)`. A TF32 SKIP on a GPU of 8.0 or above is still a SKIP and the run is
NOT PASSED. Logs from before perf-b1, such as the a5d1eb0 T4 log, say
`NOT PASSED (0 failed, 3 skipped)` for the same run;
`bash tools/gpu_check/test_summary.sh LOG...` prints what a saved log gets
now, and with no arguments tests the summary against excerpts of the saved
T4, A100 and L4 logs in `tools/gpu_check/fixtures/`.

### Settings on each side

The log prints both near the top, as `PYTORCH_SETTINGS` and
`FERRUM_SETTINGS` lines, and each PyTorch training run prints its
`PYTORCH_SETTINGS` again.

| | FERRUM | PyTorch (`train_shakespeare.py`) |
|---|---|---|
| dtype | float32 throughout | float32 throughout, no autocast |
| matmul precision | full FP32 (`FERRUM_ALLOW_TF32` unset) | full FP32: `set_float32_matmul_precision("highest")`, `cuda.matmul.allow_tf32 = False` |
| TF32 | off | off (`cudnn.allow_tf32 = False` too; this model has no convolutions) |
| execution | eager: one kernel or cuBLAS call per op, no graph capture | eager mode; `torch.compile` is never called; no CUDA graphs |
| attention | separate matmul, mask, softmax and matmul ops | `F.scaled_dot_product_attention`, which picks its own kernel among the enabled backends |
| optimizer | `AdamW`, one update per parameter tensor | `torch.optim.AdamW` with PyTorch's default implementation (`foreach=None`, `fused=None`) |
| allocator | caching allocator on (`FERRUM_CUDA_CACHE` unset) | PyTorch's caching allocator |

`train_shakespeare.py` sets these itself (`apply_settings`) instead of relying
on PyTorch's defaults; for float32 matmuls the pinned values are PyTorch's
defaults. `gpu_matmul_bench.py` is separate: it turns TF32 on only for its
`tf32` rows and back off afterwards.

A log is a result for the GPU it names (the `nvidia-smi` line) and the commit
it names, nothing else. The README's GPU status lists the logs so far.

Without a GPU, `tools/cuda_stub/build.sh` builds stand-in CUDA libraries that
do no math. With them on `LD_LIBRARY_PATH`, `gpu_profile` gives the same call
counts per step (not timings) on any Linux machine.

## 1. Start a GPU session

1. Open <https://colab.research.google.com> and create a new notebook.
2. **Runtime → Change runtime type → Hardware accelerator: a GPU (T4 is the
   free one) → Save**, then **Connect**.
3. Check the GPU in a cell: `!nvidia-smi -L`.

## 2. Get the commit onto Colab

If the commit is pushed:

```
!git clone https://github.com/pratikacharya1234/FERRUM /content/FERRUM
!cd /content/FERRUM && git checkout <commit>
```

If it is only local, make a bundle on your machine:

```
git bundle create ferrum.bundle HEAD
```

Upload `ferrum.bundle` to `/content` (Files panel, left sidebar), then:

```
!git clone /content/ferrum.bundle /content/FERRUM
```

Do not edit files on Colab. The log records uncommitted changes, and a run
with uncommitted changes is not a result for that commit.

## 3. Run

```
!cd /content/FERRUM && bash colab_gpu_check.sh
```

The first run installs Rust, builds in release mode and downloads CIFAR-10
(about 170 MB), so it takes a while. The last block of output is the summary.

If CIFAR-10 is already on the machine (for example on a mounted Google Drive),
pass it to skip the download: the `cifar-10-batches-bin` directory, a
directory containing it, or `cifar-10-binary.tar.gz`:

```
!cd /content/FERRUM && bash colab_gpu_check.sh --cifar10 /content/drive/MyDrive/cifar-10-batches-bin
```

A path that does not hold the dataset fails the CIFAR-10 check; it does not
fall back to downloading. Tiny Shakespeare (1.1 MB) is downloaded the same
way, or given with `--shakespeare /path/to/input.txt`; its SHA-256 is checked.

## 4. Send back

Download the log file and send it unedited:

```
from google.colab import files
import glob
files.download(sorted(glob.glob('/content/FERRUM/gpu_check_*.log'))[-1])
```

Its SUMMARY section names the commit, the GPU, and the result of each check.
If the run stops early (session timeout, out of memory), send the partial log
and the last lines shown in the cell.
