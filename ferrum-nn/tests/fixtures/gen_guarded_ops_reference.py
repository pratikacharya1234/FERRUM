"""PyTorch (CPU, float32) forward references for guarded ops (value only; the Rust
test checks that each of these errors when a gradient is needed).

Run from the repo root:
    /path/to/venv/bin/python ferrum-nn/tests/fixtures/gen_guarded_ops_reference.py 2>/dev/null > ferrum-nn/tests/fixtures/guarded_ops_reference.txt

Inputs and parameters are deterministic (sin of an index) and are written to the
fixture, so the Rust test needs no copied constants. Keys per case c:
  x_<c>          input (flattened)
  p<i>_<c>       i-th parameter, in the order the Rust test sets them
  y_<c>          expected output (flattened)
Index-valued outputs (max_dim indices) are written as numbers.
"""
import math
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)


def vals(n, seed):
    return [math.sin(seed * 0.37 + i * 0.91) * 1.3 for i in range(n)]


def t(v, shape):
    return torch.tensor(v, dtype=torch.float32).reshape(shape)


def emit(key, flat, fmt="{:.9g}"):
    print(key, " ".join(fmt.format(float(v)) for v in flat))


def case(name, x_vals, shape, params, y):
    emit(f"x_{name}", x_vals)
    for i, p in enumerate(params):
        emit(f"p{i}_{name}", p.reshape(-1))
    emit(f"y_{name}", y.reshape(-1).tolist() if torch.is_tensor(y) else y)


def main():
    # conv1d: x [2,2,5], w [3,2,3], b [3], padding 1
    x = t(vals(20, 1), [2, 2, 5])
    w = t(vals(18, 2), [3, 2, 3])
    b = t(vals(3, 3), [3])
    case("conv1d", x.reshape(-1).tolist(), [2, 2, 5], [w, b], F.conv1d(x, w, b, padding=1))

    # conv2d: x [1,2,4,4], w [2,2,3,3], b [2], padding 1
    x = t(vals(32, 4), [1, 2, 4, 4])
    w = t(vals(36, 5), [2, 2, 3, 3])
    b = t(vals(2, 6), [2])
    case("conv2d", x.reshape(-1).tolist(), [1, 2, 4, 4], [w, b], F.conv2d(x, w, b, padding=1))

    # max_pool2d kernel 3, stride 1 -> [1,2,2,2]
    x = t(vals(32, 7), [1, 2, 4, 4])
    case("maxpool", x.reshape(-1).tolist(), [1, 2, 4, 4], [], F.max_pool2d(x, 3, stride=1))

    # avg_pool2d kernel 2 -> [1,2,2,2]
    x = t(vals(32, 8), [1, 2, 4, 4])
    case("avgpool", x.reshape(-1).tolist(), [1, 2, 4, 4], [], F.avg_pool2d(x, 2))

    # adaptive_avg_pool2d to (2,3) from [1,2,5,4] (non-divisible bins)
    x = t(vals(40, 9), [1, 2, 5, 4])
    case("adaptive", x.reshape(-1).tolist(), [1, 2, 5, 4], [], F.adaptive_avg_pool2d(x, (2, 3)))

    # embedding: weight [5,3], indices [2,0,4,4] -> [4,3]
    w = t(vals(15, 10), [5, 3])
    idx = torch.tensor([2, 0, 4, 4])
    case("embedding", idx.double().tolist(), [4], [w], F.embedding(idx, w))

    # activations on [2,3]
    x = t(vals(6, 11), [2, 3])
    case("gelu", x.reshape(-1).tolist(), [2, 3], [], F.gelu(x))
    case("silu", x.reshape(-1).tolist(), [2, 3], [], F.silu(x))
    x = t(vals(6, 12), [2, 3])
    case("leaky", x.reshape(-1).tolist(), [2, 3], [], F.leaky_relu(x, 0.1))
    x = t(vals(6, 13), [2, 3])
    case("elu", x.reshape(-1).tolist(), [2, 3], [], F.elu(x, alpha=1.0))

    # tensor-level guarded ops
    x = t(vals(12, 14), [3, 4])
    case("narrow", x.reshape(-1).tolist(), [3, 4], [], x.narrow(1, 1, 2))
    x = t(vals(12, 15), [3, 4])
    vmax, imax = x.max(dim=1)
    case("maxdim_values", x.reshape(-1).tolist(), [3, 4], [], vmax)
    case("maxdim_indices", x.reshape(-1).tolist(), [3, 4], [], imax.float())
    x = t(vals(12, 15), [3, 4])
    vmin, imin = x.min(dim=0, keepdim=True)
    case("mindim_values", x.reshape(-1).tolist(), [3, 4], [], vmin)
    case("mindim_indices", x.reshape(-1).tolist(), [3, 4], [], imin.float())
    x = t(vals(6, 16), [2, 3])
    case("to_f64", x.reshape(-1).tolist(), [2, 3], [], x.double())
    x = t(vals(6, 17), [2, 3])
    case("mul_scalar_inplace", x.reshape(-1).tolist(), [2, 3], [], x * 2.5)

    # positional encoding: x [2,3,4] + sinusoidal table (d_model 4, max_len 5)
    x = t(vals(24, 21), [2, 3, 4])
    pe = torch.zeros(5, 4)
    pos = torch.arange(5, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, 4, 2, dtype=torch.float32) * (-math.log(10000.0) / 4))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    case("posenc", x.reshape(-1).tolist(), [2, 3, 4], [], x + pe[:3])

    # multi-head attention: embed 4, heads 2, seq 3, batch 1.
    # params: q(w,b), k(w,b), v(w,b), out(w,b); Linear weights are [in, out].
    x = t(vals(12, 18), [1, 3, 4])
    ps = [t(vals(16, 20 + i), [4, 4]) if i % 2 == 0 else t(vals(4, 20 + i), [4]) for i in range(8)]
    wq, bq, wk, bk, wv, bv, wo, bo = ps
    q = (x @ wq + bq).reshape(1, 3, 2, 2).transpose(1, 2)
    k = (x @ wk + bk).reshape(1, 3, 2, 2).transpose(1, 2)
    v = (x @ wv + bv).reshape(1, 3, 2, 2).transpose(1, 2)
    p = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(2), dim=-1)
    o = (p @ v).transpose(1, 2).reshape(1, 3, 4)
    y = o @ wo + bo
    case("attention", x.reshape(-1).tolist(), [1, 3, 4], ps, y)


if __name__ == "__main__":
    main()
