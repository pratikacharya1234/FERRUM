"""PyTorch (CPU, float32) references for the backward of GELU (exact erf), softmax,
log_softmax, dropout (fixed mask) and the L1 losses.

Run from the repo root:
    python ferrum-nn/tests/fixtures/gen_backward_reference.py > ferrum-nn/tests/fixtures/backward_reference.txt

Each case uses the op's input as a leaf, as an intermediate (x * 0.5 + 0.1), or reused
(the leaf feeds the op and the rest of the loss, or both loss arguments). Each writes:
    shape_<c>  input shape
    in_<c>     the leaf input values
    out_<c>    the op's output values (forward check, element by element)
    loss_<c>   the scalar loss
    dx_<c>     gradient of the loss w.r.t. the leaf

Constants are mirrored in ferrum-nn/tests/backward_reference.rs. Keep the two in sync.
"""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)

X23 = [0.5, -1.2, 2.0, 1.5, 0.3, -0.7]
W23 = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5]
# L1 targets: element 0 gives a difference of exactly 0 (sign(0) = 0), element 3 a
# difference of exactly 1.0 (the smooth-L1 branch point), the rest mix both branches.
T23 = [0.5, 1.1, -0.5, 0.5, 0.4, -1.3]
# Dropout: fixed keep-mask and probability. PyTorch's dropout is x * mask / (1 - p).
M23 = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
P_DROP = 0.4


def t(v, shape=(2, 3)):
    return torch.tensor(v, dtype=torch.float32).reshape(shape)


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def dropout(x):
    return x * t(M23) / (1.0 - P_DROP)


def weighted(y):
    return (y * t(W23)).sum()


def mid(x):
    return x * 0.5 + 0.1


# Each case returns (op output, scalar loss).
def elementwise(op):
    return {
        "leaf": lambda x: (lambda y: (y, weighted(y)))(op(x)),
        "intermediate": lambda x: (lambda y: (y, weighted(y)))(op(mid(x))),
        "reused": lambda x: (lambda y: (y, weighted(y * x)))(op(x)),
    }


def loss_cases(fn):
    return {
        "leaf": lambda x: (lambda l: (l, l))(fn(x, t(T23))),
        "intermediate": lambda x: (lambda l: (l, l))(fn(x * 0.5, t(T23))),
        # Both arguments need a gradient: d/dx of fn(x, 0.5 x).
        "reused": lambda x: (lambda l: (l, l))(fn(x, x * 0.5)),
    }


OPS = {
    "gelu": elementwise(lambda x: F.gelu(x)),  # approximate="none": exact erf
    "softmax_last": elementwise(lambda x: torch.softmax(x, dim=-1)),
    "softmax_dim0": elementwise(lambda x: torch.softmax(x, dim=0)),
    "log_softmax": elementwise(lambda x: torch.log_softmax(x, dim=-1)),
    "dropout": elementwise(dropout),
    "l1": loss_cases(F.l1_loss),
    "smooth_l1": loss_cases(F.smooth_l1_loss),
}

if __name__ == "__main__":
    for op, variants in OPS.items():
        for variant, fn in variants.items():
            name = f"{op}_{variant}"
            x = t(X23).requires_grad_(True)
            out, loss = fn(x)
            loss.backward()
            emit(f"shape_{name}", [2, 3])
            emit(f"in_{name}", X23)
            emit(f"out_{name}", out.detach().reshape(-1))
            emit(f"loss_{name}", [loss.detach()])
            emit(f"dx_{name}", x.grad.reshape(-1))
