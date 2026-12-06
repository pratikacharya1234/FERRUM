"""PyTorch (CPU, float32) references for softmax, log_softmax and the
cross-entropy losses on logits with large gaps, where log(softmax(x)) would
underflow to -inf.

Run from the repo root:
    python ferrum-nn/tests/fixtures/gen_stability_reference.py > ferrum-nn/tests/fixtures/stability_reference.txt

Input XL has shape [2, 4]: the first row spans +-100, the second +-1000.
Each case writes:
    out_<c>   the op's output values (for losses, the loss itself)
    dx_<c>    gradient of the loss w.r.t. the leaf XL
Elementwise ops are reduced to a scalar loss as sum(y * W24).

Constants are mirrored in ferrum-nn/tests/stability_reference.rs.
"""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)

XL = [0.0, 100.0, -100.0, 50.0, 1000.0, -1000.0, 0.0, 999.5]
W24 = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5, 2.0, -0.75]
# Class labels picked so each row's target has a log-probability far below 0
# (-200 and -2000): the case that underflows in log(softmax(x)).
LABELS = [2, 1]


def leaf():
    return torch.tensor(XL).reshape(2, 4).requires_grad_(True)


def weighted(y):
    return (y * torch.tensor(W24).reshape(2, 4)).sum()


def onehot():
    return F.one_hot(torch.tensor(LABELS), 4).to(torch.float32)


CASES = {
    "log_softmax_last": lambda x: (lambda y: (y, weighted(y)))(torch.log_softmax(x, dim=-1)),
    "log_softmax_dim0": lambda x: (lambda y: (y, weighted(y)))(torch.log_softmax(x, dim=0)),
    "softmax_last": lambda x: (lambda y: (y, weighted(y)))(torch.softmax(x, dim=-1)),
    # FERRUM's cross_entropy_loss(log_softmax(x), onehot): soft-target CE, mean over the batch.
    "cross_entropy": lambda x: (lambda l: (l, l))(F.cross_entropy(x, onehot())),
}


def emit(key, values):
    print(key, " ".join(f"{float(v):.9g}" for v in values))


if __name__ == "__main__":
    for name, fn in CASES.items():
        x = leaf()
        out, loss = fn(x)
        loss.backward()
        emit(f"out_{name}", out.detach().reshape(-1))
        emit(f"dx_{name}", x.grad.reshape(-1))
    # nll_loss has no backward in FERRUM yet; forward only.
    x = torch.tensor(XL).reshape(2, 4)
    emit("out_nll", [F.nll_loss(torch.log_softmax(x, dim=-1), torch.tensor(LABELS))])
