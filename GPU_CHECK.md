# GPU check on Colab

`colab_gpu_check.sh` tests one commit on one GPU and writes everything to
`gpu_check_<UTC date-time>.log`. Each check in the log is PASS, FAIL or SKIP;
a check that did not run is never PASS. With no GPU the script stops with exit
code 2.

What it runs: `nvidia-smi` and the git commit; Rust 1.83+ (installed if
missing); a release build with `ferrum-core`'s `cuda` feature; the `gpu_smoke`
example (all 111 checks must pass; it runs every check and lists each
failure); the `ferrum-cuda` unit tests with `FERRUM_REQUIRE_GPU=1`, so the 19
GPU tests fail instead of returning early; `gpu_matmul_bench` (F32, TF32, FP16,
and `Tensor::matmul` in full FP32 and with TF32 allowed, each checked against
an f64 reference) against `gpu_matmul_bench.py` (PyTorch) on the same GPU; and
a 3-epoch CIFAR-10 run on `cuda:0`; and 200 steps of `train_shakespeare` on
the GPU, in FERRUM (`--device cuda`) and in its PyTorch twin
(`train_shakespeare.py --device cuda`) from the same weights and batches. Each
must bring the mean training loss of steps 191-200 to `LM_MAX_LOSS` or below
(set in the script, with the CPU value it was derived from); the log prints
tokens/s for both and the per-step loss difference. It runs with the
defaults: full-FP32 matmul (`FERRUM_ALLOW_TF32` unset).

A log is a result for the GPU it names (the `nvidia-smi` line) and the commit
it names, nothing else. The only GPU log so far is from a Tesla T4.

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
