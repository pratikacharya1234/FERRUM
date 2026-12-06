# GPU check on a Colab A100

`colab_gpu_check.sh` tests one commit on one GPU and writes everything to
`gpu_check_<UTC date-time>.log`. Each check in the log is PASS, FAIL or SKIP;
a check that did not run is never PASS. With no GPU the script stops with exit
code 2.

What it runs: `nvidia-smi` and the git commit; Rust 1.83+ (installed if
missing); a release build with `ferrum-core`'s `cuda` feature; the `gpu_smoke`
example (all 76 checks must pass; it runs every check and lists each
failure); the `ferrum-cuda` unit tests with `FERRUM_REQUIRE_GPU=1`, so the 19
GPU tests fail instead of returning early; `gpu_matmul_bench` (F32, TF32, FP16,
and `Tensor::matmul` in full FP32 and with TF32 allowed, each checked against
an f64 reference) against `gpu_matmul_bench.py` (PyTorch) on the same GPU; and
a 3-epoch CIFAR-10 run on `cuda:0`. It runs with the defaults: full-FP32
matmul (`FERRUM_ALLOW_TF32` unset).

## 1. Start an A100 session

1. Open <https://colab.research.google.com> and create a new notebook. A100s
   need Colab Pro, Pro+ or pay-as-you-go compute units.
2. **Runtime → Change runtime type → Hardware accelerator: A100 GPU → Save**,
   then **Connect**.
3. Check the GPU in a cell: `!nvidia-smi -L`. It should list an `NVIDIA A100`.
   Colab may give you another GPU when A100s are busy. The script still runs,
   but its log does not count as an A100 result.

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
fall back to downloading.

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
