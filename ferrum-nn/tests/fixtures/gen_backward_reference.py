"""PyTorch (CPU, float32) references for the backward of GELU (exact erf), SiLU, softmax,
log_softmax, dropout (fixed mask) and the L1 losses.

Run from the repo root:
    python ferrum-nn/tests/fixtures/gen_backward_reference.py > ferrum-nn/tests/fixtures/backward_reference.txt

Every case starts from the leaf X23 (shape [2, 3]) and uses it as the op's input
directly ("leaf"), through x * 0.5 + 0.1 ("intermediate"), or twice ("reused": in
the op and again in the loss, or as both loss arguments). Each case writes:
    out_<c>   the op's output values (for losses, the loss itself)
    loss_<c>  the scalar loss
    dx_<c>    gradient of the loss w.r.t. the leaf

Constants are mirrored in ferrum-nn/tests/backward_reference.rs; a mismatch makes
that test fail.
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
VARIANTS = ["leaf", "intermediate", "reused"]


def t(v):
    return torch.tensor(v, dtype=torch.float32).reshape(2, 3)


ELEMENTWISE = {
    "gelu": F.gelu,  # approximate="none": exact erf
    "silu": F.silu,
    "softmax_last": lambda x: torch.softmax(x, dim=-1),
    "softmax_dim0": lambda x: torch.softmax(x, dim=0),
    "log_softmax": lambda x: torch.log_softmax(x, dim=-1),
    "dropout": lambda x: x * t(M23) / (1.0 - P_DROP),
}
LOSSES = {"l1": F.l1_loss, "smooth_l1": F.smooth_l1_loss}


def elementwise_case(op, variant, x):
    """Returns (op output, loss); the loss weights the output by W23."""
    y = op(x * 0.5 + 0.1 if variant == "intermediate" else x)
    weighted = y * x if variant == "reused" else y
    return y, (weighted * t(W23)).sum()


def loss_case(fn, variant, x):
    if variant == "leaf":
        loss = fn(x, t(T23))
    elif variant == "intermediate":
        loss = fn(x * 0.5, t(T23))
    else:  # both arguments need a gradient
        loss = fn(x, x * 0.5)
    return loss, loss


def emit(key, values):
    print(key, " ".join(f"{float(v):.9g}" for v in values))


def run(op_name, variant, x):
    if op_name in ELEMENTWISE:
        return elementwise_case(ELEMENTWISE[op_name], variant, x)
    return loss_case(LOSSES[op_name], variant, x)


if __name__ == "__main__":
    for op_name in [*ELEMENTWISE, *LOSSES]:
        for variant in VARIANTS:
            name = f"{op_name}_{variant}"
            x = t(X23).requires_grad_(True)
            out, loss = run(op_name, variant, x)
            loss.backward()
            emit(f"out_{name}", out.detach().reshape(-1))
            emit(f"loss_{name}", [loss.detach()])
            emit(f"dx_{name}", x.grad.reshape(-1))
