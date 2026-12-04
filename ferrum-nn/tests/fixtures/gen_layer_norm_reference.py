"""Generate PyTorch (CPU, float32) reference values for LayerNorm (per-row, last dims).

Run from the repo root:
    python ferrum-nn/tests/fixtures/gen_layer_norm_reference.py > ferrum-nn/tests/fixtures/layer_norm_reference.txt

Inputs are written into the fixture so the Rust test reads exactly the values used here.
Keys per case <c>: shape_x_<c>, x_<c>, w_<c>, b_<c>, c_<c> (loss weights),
then expected y_<c> (forward), dx_<c>, dw_<c>, db_<c> (gradients of the loss).
"""
import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
EPS = 1e-5


def vals(n, seed):
    # Deterministic, non-uniform, and printed with 4 decimals so both sides see the same numbers.
    return [round(math.sin(0.9 * i + seed) * 1.7 + 0.13 * ((i * 7) % 5) - 0.3, 4) for i in range(n)]


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def run_case(name, x_shape, w_shape, loss_fn, seed, pre=lambda x: x):
    n = math.prod(x_shape)
    m = math.prod(w_shape)
    x_vals = vals(n, seed)
    w_vals = vals(m, seed + 1.0)
    b_vals = vals(m, seed + 2.0)
    c_vals = vals(n, seed + 3.0)

    x = torch.tensor(x_vals).reshape(x_shape).requires_grad_(True)
    w = torch.tensor(w_vals).reshape(w_shape).requires_grad_(True)
    b = torch.tensor(b_vals).reshape(w_shape).requires_grad_(True)
    c = torch.tensor(c_vals).reshape(x_shape)

    loss = loss_fn(x, w, b, c, w_shape)
    loss.backward()

    # Re-run the plain forward to get y without intermediates from loss_fn.
    with torch.no_grad():
        y_plain = F.layer_norm(pre(torch.tensor(x_vals).reshape(x_shape)), w_shape,
                               torch.tensor(w_vals).reshape(w_shape),
                               torch.tensor(b_vals).reshape(w_shape), EPS)

    emit(f"shape_x_{name}", x_shape)
    emit(f"shape_w_{name}", w_shape)
    emit(f"x_{name}", x_vals)
    emit(f"w_{name}", w_vals)
    emit(f"b_{name}", b_vals)
    emit(f"c_{name}", c_vals)
    emit(f"loss_{name}", [loss.detach()])
    emit(f"y_{name}", y_plain.reshape(-1))
    emit(f"dx_{name}", x.grad.reshape(-1))
    emit(f"dw_{name}", w.grad.reshape(-1))
    emit(f"db_{name}", b.grad.reshape(-1))


def loss_plain(x, w, b, c, w_shape):
    return (F.layer_norm(x, w_shape, w, b, EPS) * c).sum()


def loss_intermediate(x, w, b, c, w_shape):
    h = x * 0.5 + 0.1  # intermediate input to LayerNorm
    return (F.layer_norm(h, w_shape, w, b, EPS) * c).sum()


def loss_reused(x, w, b, c, w_shape):
    y = F.layer_norm(x, w_shape, w, b, EPS)
    return (y * c).sum() + (y * y * 0.5).sum()  # y used twice


if __name__ == "__main__":
    run_case("ln2d", [3, 4], [4], loss_plain, 0.1)
    run_case("ln3d", [2, 3, 4], [4], loss_plain, 0.2)
    run_case("ln_intermediate", [3, 4], [4], loss_intermediate, 0.3,
             pre=lambda x: x * 0.5 + 0.1)
    run_case("ln_reused", [3, 4], [4], loss_reused, 0.4)
    run_case("ln_two_dims", [2, 3, 4], [3, 4], loss_plain, 0.5)
