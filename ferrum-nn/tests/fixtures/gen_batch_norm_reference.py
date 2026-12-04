"""PyTorch (CPU, float32) reference for BatchNorm over [N, C] inputs.

Run from the repo root:
    /path/to/venv/bin/python ferrum-nn/tests/fixtures/gen_batch_norm_reference.py > ferrum-nn/tests/fixtures/batch_norm_reference.txt

Cases (inputs are written into the fixture, so the Rust test needs no constants):
  bn_train     one training forward on X1 (leaf), loss = sum(y*C1); grads for x, weight, bias
  bn_stats     training forwards on X1 then X2 (no grad); running stats after both
  bn_eval      after bn_stats, eval forward on X3 (leaf); loss = sum(y*C3); grad for x
  bn_reused    training forward on X1 (leaf) with y used twice; grad for x

Keys: shape_<c>, x_<c>, ..., loss_<c>, y_<c>, dx_<c>, dw_<c>, db_<c>, rm_<c>, rv_<c>.
"""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)

EPS = 1e-5
MOMENTUM = 0.1
X1 = [0.5, -1.2, 2.0, 1.5, 0.3, -0.7, -0.4, 0.9, 1.1, 2.2, -1.6, 0.2]  # [4, 3]
X2 = [0.1, 0.8, -1.0, 1.3, -0.5, 0.4]  # [2, 3]
X3 = [0.7, -0.3, 1.9, -1.1, 0.6, 0.05]  # [2, 3]
W = [1.5, -0.5, 2.0]
B = [0.1, 0.2, -0.3]
C1 = [1.0, -2.0, 0.5, 0.3, 1.1, -0.7, 2.0, 0.4, 1.5, -1.0, 0.8, 0.2]
C3 = [0.5, 1.0, -1.0, 2.0, -0.5, 0.25]


def t(v, shape):
    return torch.tensor(v, dtype=torch.float32).reshape(shape)


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def bn(x, rm, rv, w, b, training):
    return F.batch_norm(x, rm, rv, w, b, training=training, momentum=MOMENTUM, eps=EPS)


def inputs(name, x_vals, shape, c_vals=None):
    emit(f"shape_{name}", shape)
    emit(f"x_{name}", x_vals)
    if c_vals is not None:
        emit(f"c_{name}", c_vals)


def case_train():
    inputs("bn_train", X1, [4, 3], C1)
    inputs("bn_stats2", X2, [2, 3])
    rm, rv = torch.zeros(3), torch.ones(3)
    w = t(W, [3]).requires_grad_(True)
    b = t(B, [3]).requires_grad_(True)
    x = t(X1, [4, 3]).requires_grad_(True)
    y = bn(x, rm, rv, w, b, True)
    loss = (y * t(C1, [4, 3])).sum()
    loss.backward()
    emit("loss_bn_train", [loss.detach()])
    emit("y_bn_train", y.detach().reshape(-1))
    emit("dx_bn_train", x.grad.reshape(-1))
    emit("dw_bn_train", w.grad)
    emit("db_bn_train", b.grad)
    emit("rm_bn_train", rm)
    emit("rv_bn_train", rv)


def case_stats():
    inputs("bn_stats", X2, [2, 3])
    rm, rv = torch.zeros(3), torch.ones(3)
    w, b = t(W, [3]), t(B, [3])
    with torch.no_grad():
        bn(t(X1, [4, 3]), rm, rv, w, b, True)
        bn(t(X2, [2, 3]), rm, rv, w, b, True)
    emit("rm_bn_stats", rm)
    emit("rv_bn_stats", rv)


def case_eval():
    inputs("bn_eval", X3, [2, 3], C3)
    rm, rv = torch.zeros(3), torch.ones(3)
    w, b = t(W, [3]), t(B, [3])
    with torch.no_grad():
        bn(t(X1, [4, 3]), rm, rv, w, b, True)
        bn(t(X2, [2, 3]), rm, rv, w, b, True)
    x = t(X3, [2, 3]).requires_grad_(True)
    y = bn(x, rm, rv, w, b, False)
    loss = (y * t(C3, [2, 3])).sum()
    loss.backward()
    emit("loss_bn_eval", [loss.detach()])
    emit("y_bn_eval", y.detach().reshape(-1))
    emit("dx_bn_eval", x.grad.reshape(-1))


def case_reused():
    inputs("bn_reused", X1, [4, 3], C1)
    rm, rv = torch.zeros(3), torch.ones(3)
    w, b = t(W, [3]), t(B, [3])
    x = t(X1, [4, 3]).requires_grad_(True)
    y = bn(x, rm, rv, w, b, True)
    loss = (y * t(C1, [4, 3])).sum() + 0.5 * (y * y).sum()
    loss.backward()
    emit("loss_bn_reused", [loss.detach()])
    emit("dx_bn_reused", x.grad.reshape(-1))


if __name__ == "__main__":
    case_train()
    case_stats()
    case_eval()
    case_reused()
