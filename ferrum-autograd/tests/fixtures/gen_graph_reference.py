"""Generate PyTorch (CPU, float32) reference values for ferrum-autograd graph tests.

Run from the repo root with a venv that has torch installed:
    python ferrum-autograd/tests/fixtures/gen_graph_reference.py > ferrum-autograd/tests/fixtures/graph_reference.txt

Every case must match the matching arm in ferrum-autograd/tests/graph_reference.rs.
Each output line: <case> <loss> <grad_0> <grad_1> ...   (gradient of loss w.r.t. the leaf input)
"""
import torch

torch.set_default_dtype(torch.float32)

X23 = [0.5, -1.2, 2.0, 1.5, 0.3, -0.7]
W23 = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5]
W26 = [0.5, -1.0, 2.0, -0.25, 1.5, 0.75, -2.5, 1.0, 0.1, 3.0, -0.6, 0.9]


def case(name, x_vals, shape, fn):
    x = torch.tensor(x_vals, dtype=torch.float32).reshape(shape).requires_grad_(True)
    loss = fn(x)
    loss.backward()
    vals = [float(loss.detach())] + [float(v) for v in x.grad.reshape(-1)]
    print(name, " ".join(f"{v:.9g}" for v in vals))


def w(vals, shape):
    return torch.tensor(vals, dtype=torch.float32).reshape(shape)


CASES = {
    "sum": (X23, [2, 3], lambda x: x.sum() * 1.7),
    "mean": (X23, [2, 3], lambda x: x.mean() * -2.3),
    "sum_dim": (X23, [2, 3], lambda x: (x.sum(1) * torch.tensor([1.0, -3.0])).sum()),
    "neg": (X23, [2, 3], lambda x: ((-x) * w(W23, [2, 3])).sum()),
    "exp": (X23, [2, 3], lambda x: (torch.exp(x) * w(W23, [2, 3])).sum()),
    "sigmoid": (X23, [2, 3], lambda x: (torch.sigmoid(x) * w(W23, [2, 3])).sum()),
    "tanh": (X23, [2, 3], lambda x: (torch.tanh(x) * w(W23, [2, 3])).sum()),
    "add_scalar": (X23, [2, 3], lambda x: ((x + 0.75) * w(W23, [2, 3])).sum()),
    "mul_scalar": (X23, [2, 3], lambda x: ((x * 0.5) * w(W23, [2, 3])).sum()),
    # Report example: loss = sum(x*x) + sum(x) at x=[1,2] -> grad [3,5].
    "square_plus_sum": ([1.0, 2.0], [2], lambda x: (x * x).sum() + x.sum()),
    # cat of x with x*x along dim 1, weighted.
    "cat": (X23, [2, 3], lambda x: (torch.cat([x, x * x], dim=1) * w(W26, [2, 6])).sum()),
    # Input used twice through two different ops.
    "reused_input": (X23, [2, 3], lambda x: (torch.sigmoid(x) * w(W23, [2, 3])).sum()
                     + (torch.tanh(x) * w(W23, [2, 3])).sum()),
    # Intermediate result (x*0.5+0.1 feeds tanh) with chained ops.
    "intermediate_chain": (X23, [2, 3], lambda x: (torch.tanh(x * 0.5 + 0.1) * w(W23, [2, 3])).sum()),
    # Views: each view must route its gradient back through the view.
    "transpose_leaf": (X23, [2, 3], lambda x: (x.transpose(0, 1) * w(W26[:6], [3, 2])).sum()),
    "transpose_intermediate": (X23, [2, 3], lambda x: (x.mul(0.5).transpose(0, 1) * w(W26[:6], [3, 2])).sum()),
    "transpose_reused": (X23, [2, 3], lambda x: (x.transpose(0, 1) * w(W26[:6], [3, 2])).sum()
                         + (torch.tanh(x.transpose(0, 1)) * w(W26[:6], [3, 2])).sum()),
    "view_and_base": (X23, [2, 3], lambda x: (x * w(W23, [2, 3])).sum()
                      + (x.transpose(0, 1) * w(W26[:6], [3, 2])).sum()),
    "reshape_leaf": (X23, [2, 3], lambda x: (x.reshape(3, 2) * w(W26[:6], [3, 2])).sum()),
    "reshape_transpose": (X23, [2, 3], lambda x: (x.reshape(3, 2).transpose(0, 1) * w(W23, [2, 3])).sum()),
    "permute_3d": (W26, [2, 3, 2], lambda x: (x.permute(2, 0, 1) * w(W26, [2, 2, 3])).sum()),
    # Shape-only views: gradients must come back in the input shape.
    "unsqueeze": (X23, [2, 3], lambda x: (x.unsqueeze(1) * w(W23, [2, 1, 3])).sum()),
    "squeeze": (X23, [2, 1, 3], lambda x: (x.squeeze(1) * w(W23, [2, 3])).sum()),
    # Broadcast expand: gradient must be summed over broadcast dims.
    "expand_col": ([0.5, -1.2], [2, 1], lambda x: (x.expand(2, 3) * w(W23, [2, 3])).sum()),
    "expand_leading": ([0.5, -1.2, 2.0], [3], lambda x: (x.expand(2, 3) * w(W23, [2, 3])).sum()),
    # contiguous of a non-contiguous view, and of an already-contiguous tensor.
    "contiguous_transpose": (X23, [2, 3], lambda x: (x.transpose(0, 1).contiguous() * w(W26[:6], [3, 2])).sum()),
    "contiguous_leaf": (X23, [2, 3], lambda x: (x.contiguous() * w(W23, [2, 3])).sum()),
    "mean_dim": (X23, [2, 3], lambda x: (x.mean(1) * torch.tensor([1.0, -3.0])).sum()),
}

if __name__ == "__main__":
    for name, (vals, shape, fn) in CASES.items():
        case(name, vals, shape, fn)
