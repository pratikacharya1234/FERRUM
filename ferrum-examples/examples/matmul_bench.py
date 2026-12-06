"""PyTorch CPU matmul throughput on the shapes of matmul_bench.rs, same timing rule.

    python ferrum-examples/examples/matmul_bench.py 4    # thread count
"""
import sys
import time

import torch

SHAPES = [
    (0, 64, 64, 64),
    (0, 256, 256, 256),
    (0, 512, 512, 512),
    (0, 1024, 1024, 1024),
    (0, 512, 256, 1024),
    (8, 128, 256, 256),
    (32, 128, 64, 128),
]


def median_gflops(flops, f):
    f()
    times, start = [], time.perf_counter()
    while len(times) < 3 or time.perf_counter() - start < 0.5:
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    times.sort()
    return flops / times[len(times) // 2] / 1e9


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else torch.get_num_threads())
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}")
    for batch, m, k, n in SHAPES:
        a = torch.randn(m, k) if batch == 0 else torch.randn(batch, m, k)
        b = torch.randn(batch, k, n) if (batch and (m, k, n) == (128, 64, 128)) else torch.randn(k, n)
        flops = 2.0 * max(batch, 1) * m * n * k
        label = "x".join(map(str, a.shape)) + " @ " + "x".join(map(str, b.shape))
        with torch.no_grad():
            print(f"{label:<26} {median_gflops(flops, lambda: a @ b):>8.2f}")
