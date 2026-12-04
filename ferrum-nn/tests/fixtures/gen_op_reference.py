"""PyTorch (CPU, float32) reference values for ops that were not yet PyTorch-tested.

Run from the repo root:
    python ferrum-nn/tests/fixtures/gen_op_reference.py > ferrum-nn/tests/fixtures/op_reference.txt

Each case writes:
    mode_<c>   grad (gradient checked) or forward (value only, no tape)
    shape_<c>  input shape
    in_<c>     the leaf input values
    loss_<c>   the scalar loss
    dx_<c>     gradient of the loss w.r.t. the input (grad mode only)

Constants (weights, targets, matrices) are written as literals here and mirrored in
ferrum-nn/tests/op_reference.rs. Keep the two in sync; the Rust test fails if they drift.
"""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)

X23 = [0.5, -1.2, 2.0, 1.5, 0.3, -0.7]
P23 = [0.5, 1.2, 2.0, 1.5, 0.3, 0.7]  # strictly positive (log, sqrt, pow, div-denominator)
Q23 = [0.2, 0.7, 0.4, 0.9, 0.55, 0.1]  # probabilities (bce)
W23 = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5]
W22 = [1.0, -2.0, 0.5, 3.0]
B32 = [0.4, -1.1, 0.7, 0.2, -0.6, 1.3]
A23 = [0.4, -1.1, 0.7, 0.2, -0.6, 1.3]
N23 = [1.1, -0.4, 0.9, 2.2, -1.3, 0.6]
D23 = [0.9, 1.4, 0.6, 1.8, 1.1, 0.7]
T23 = [0.2, 1.1, -0.5, 0.9, 0.4, -1.3]
Y23 = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
TCE = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]


def t(v, shape):
    return torch.tensor(v, dtype=torch.float32).reshape(shape)


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def grad_case(name, x_vals, shape, fn):
    x = t(x_vals, shape).requires_grad_(True)
    loss = fn(x)
    loss.backward()
    print(f"mode_{name} grad")
    emit(f"shape_{name}", shape)
    emit(f"in_{name}", x_vals)
    emit(f"loss_{name}", [loss.detach()])
    emit(f"dx_{name}", x.grad.reshape(-1))


def forward_case(name, x_vals, shape, fn):
    with torch.no_grad():
        loss = fn(t(x_vals, shape))
    print(f"mode_{name} forward")
    emit(f"shape_{name}", shape)
    emit(f"in_{name}", x_vals)
    emit(f"loss_{name}", [loss])


def w(vals, shape):
    return t(vals, shape)


# Losses use mean reduction (PyTorch default). ferrum's cross_entropy_loss takes log-probs and
# soft targets: the PyTorch-equivalent is -(T * logp).sum over classes, mean over the batch.
def ce_ref(logp, target):
    return -(target * logp).sum(dim=1).mean()


GRAD_CASES = {
    "matmul_left": (X23, [2, 3], lambda x: (x.matmul(t(B32, [3, 2])) * w(W22, [2, 2])).sum()),
    "matmul_right": (X23, [3, 2], lambda x: (t(A23, [2, 3]).matmul(x) * w(W22, [2, 2])).sum()),
    "matmul_intermediate": (X23, [2, 3], lambda x: ((x * 0.5 + 0.1).matmul(t(B32, [3, 2])) * w(W22, [2, 2])).sum()),
    "matmul_reused": (X23, [2, 3], lambda x: (x.matmul(x.transpose(0, 1)) * w(W22, [2, 2])).sum()),
    "div_num": (X23, [2, 3], lambda x: ((x / t(D23, [2, 3])) * w(W23, [2, 3])).sum()),
    "div_den": (P23, [2, 3], lambda x: ((t(N23, [2, 3]) / x) * w(W23, [2, 3])).sum()),
    "div_intermediate": (P23, [2, 3], lambda x: ((t(N23, [2, 3]) / (x * 0.5 + 1.1)) * w(W23, [2, 3])).sum()),
    "div_reused": (P23, [2, 3], lambda x: ((x / (x + 1.0)) * w(W23, [2, 3])).sum()),
    "pow_leaf": (P23, [2, 3], lambda x: (x.pow(2.5) * w(W23, [2, 3])).sum()),
    "pow_intermediate": (P23, [2, 3], lambda x: (((x * 0.5 + 0.1)).pow(3.0) * w(W23, [2, 3])).sum()),
    "pow_reused": (P23, [2, 3], lambda x: ((x.pow(2.0) * x) * w(W23, [2, 3])).sum()),
    "sqrt_leaf": (P23, [2, 3], lambda x: (x.sqrt() * w(W23, [2, 3])).sum()),
    "sqrt_intermediate": (P23, [2, 3], lambda x: (((x * 2.0)).sqrt() * w(W23, [2, 3])).sum()),
    "sqrt_reused": (P23, [2, 3], lambda x: ((x.sqrt() * x) * w(W23, [2, 3])).sum()),
    "log_leaf": (P23, [2, 3], lambda x: (x.log() * w(W23, [2, 3])).sum()),
    "log_intermediate": (P23, [2, 3], lambda x: (((x * 0.5 + 0.1)).log() * w(W23, [2, 3])).sum()),
    "log_reused": (P23, [2, 3], lambda x: ((x.log() * x) * w(W23, [2, 3])).sum()),
    "relu_leaf": (X23, [2, 3], lambda x: (F.relu(x) * w(W23, [2, 3])).sum()),
    "relu_intermediate": (X23, [2, 3], lambda x: (F.relu(x * 0.5 - 0.2) * w(W23, [2, 3])).sum()),
    "relu_reused": (X23, [2, 3], lambda x: ((F.relu(x) * x) * w(W23, [2, 3])).sum()),
    "mse_leaf": (X23, [2, 3], lambda x: F.mse_loss(x, t(T23, [2, 3]))),
    "mse_intermediate": (X23, [2, 3], lambda x: F.mse_loss(x * 0.5, t(T23, [2, 3]))),
    "mse_reused": (X23, [2, 3], lambda x: F.mse_loss(x, x * 0.5)),
    "bce_leaf": (Q23, [2, 3], lambda x: F.binary_cross_entropy(x, t(Y23, [2, 3]))),
    "bce_intermediate": (Q23, [2, 3], lambda x: F.binary_cross_entropy(x * 0.5 + 0.2, t(Y23, [2, 3]))),
    "bce_reused": (Q23, [2, 3], lambda x: F.binary_cross_entropy(x, t(Y23, [2, 3])) + (x * x).mean() * 0.3),
    "cross_entropy_leaf": (X23, [2, 3], lambda x: ce_ref(x, t(TCE, [2, 3]))),
    "cross_entropy_intermediate": (X23, [2, 3], lambda x: ce_ref(x * 0.5, t(TCE, [2, 3]))),
    "cross_entropy_reused": (X23, [2, 3], lambda x: ce_ref(x, t(TCE, [2, 3])) + ce_ref(-x, t(TCE, [2, 3]))),
}

FORWARD_CASES = {
    # Value only. nll_loss still errors with a gradient needed (see no_silent_grad.rs); the
    # others have a backward, checked against PyTorch in backward_reference.rs.
    "l1_forward": (X23, [2, 3], lambda x: F.l1_loss(x, t(T23, [2, 3]))),
    "smooth_l1_forward": (X23, [2, 3], lambda x: F.smooth_l1_loss(x, t(T23, [2, 3]))),
    "nll_forward": (X23, [2, 3], lambda x: F.nll_loss(x, torch.tensor([0, 2]))),
    "softmax_forward": (X23, [2, 3], lambda x: (torch.softmax(x, dim=-1) * w(W23, [2, 3])).sum()),
    "log_softmax_forward": (X23, [2, 3], lambda x: (torch.log_softmax(x, dim=-1) * w(W23, [2, 3])).sum()),
}

if __name__ == "__main__":
    for name, (vals, shape, fn) in GRAD_CASES.items():
        grad_case(name, vals, shape, fn)
    for name, (vals, shape, fn) in FORWARD_CASES.items():
        forward_case(name, vals, shape, fn)
