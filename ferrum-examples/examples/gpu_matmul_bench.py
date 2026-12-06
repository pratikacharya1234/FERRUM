"""PyTorch GPU matmul throughput on the shapes of gpu_matmul_bench.rs, same timing rule.

    python ferrum-examples/examples/gpu_matmul_bench.py

Modes: f32 (TF32 off), tf32 (TF32 on, compute capability 8.0+), f16 (half
inputs and output, compute capability 7.0+). Prints one line per (mode, shape):

    BENCH impl=pytorch mode=<mode> shape=<m>x<k>x<n> gflops=<g> status=<ok|FAIL|unsupported>

Exit code: 0 when every line is ok or unsupported, 1 when any FAILs, 2 when
CUDA is not available to PyTorch.
"""
import sys
import time

import torch

SHAPES = [
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (128, 3072, 256),
]


def median_secs(f):
    f()
    torch.cuda.synchronize()
    times, start = [], time.perf_counter()
    while len(times) < 3 or time.perf_counter() - start < 0.5:
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    times.sort()
    return times[len(times) // 2]


def main():
    if not torch.cuda.is_available():
        print("FAILED: torch.cuda.is_available() is False", file=sys.stderr)
        return 2
    cc = torch.cuda.get_device_capability(0)
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"GPU: {torch.cuda.get_device_name(0)} (compute capability {cc[0]}.{cc[1]})")
    failed = 0
    for m, k, n in SHAPES:
        a32 = torch.rand(m, k, device="cuda") * 2 - 1
        b32 = torch.rand(k, n, device="cuda") * 2 - 1
        flops = 2.0 * m * n * k
        for mode in ["f32", "tf32", "f16"]:
            label = f"BENCH impl=pytorch mode={mode} shape={m}x{k}x{n}"
            need = {"tf32": 8, "f16": 7}.get(mode)
            if need is not None and cc[0] < need:
                print(f"{label} gflops=- status=unsupported (needs compute capability {need}.0+)")
                continue
            torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
            a, b = (a32.half(), b32.half()) if mode == "f16" else (a32, b32)
            try:
                with torch.no_grad():
                    secs = median_secs(lambda: a @ b)
                print(f"{label} gflops={flops / secs / 1e9:.1f} status=ok")
            except Exception as e:  # report and keep going
                failed += 1
                print(f"{label} gflops=- status=FAIL ({e})")
        del a32, b32
        torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
