"""PyTorch (CPU, float32) references for the conversion and quantize helpers in
ferrum-optim: to_half, to_bfloat16, quantize_tensor, dequantize_tensor.

Run from the repo root:
    /path/to/venv/bin/python ferrum-optim/tests/fixtures/gen_convert_reference.py 2>/dev/null > ferrum-optim/tests/fixtures/convert_reference.txt

Keys: x_<c> (inputs), y_<c> (expected). quantize uses scale 0.05, zero_point 10.
"""
import math
import torch

torch.set_default_dtype(torch.float32)
SCALE, ZP = 0.05, 10


def vals(n, seed):
    return [math.sin(seed * 0.37 + i * 0.91) * 3.7 for i in range(n)]


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def main():
    base = vals(16, 1)
    # Edge values: f16 max, an f16 subnormal, a tie-ish value, a tiny value, and exact zero.
    edges = [65504.0, 6.0e-6, 1.00048828125, 3.14159265, 1e-7, 0.0]
    x = torch.tensor(base + edges, dtype=torch.float32)
    emit("x_half", x)
    emit("y_half", x.half().float())
    emit("x_bf16", x)
    emit("y_bf16", x.bfloat16().float())

    q_in = torch.tensor(vals(16, 2), dtype=torch.float32)
    emit("x_quant", q_in)
    q = torch.clamp(torch.round(q_in / SCALE) + ZP, 0, 255)
    emit("y_quant", q)

    qi = torch.tensor([0, 1, 10, 100, 200, 255, 37, 9], dtype=torch.float32)
    emit("x_dequant", qi)
    emit("y_dequant", (qi - ZP) * SCALE)


if __name__ == "__main__":
    main()
