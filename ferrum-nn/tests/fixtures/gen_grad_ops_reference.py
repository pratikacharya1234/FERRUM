"""PyTorch (CPU, float32) references for the backward of batched / broadcast
matmul and of embedding lookups.

Run from the repo root:
    python ferrum-nn/tests/fixtures/gen_grad_ops_reference.py > ferrum-nn/tests/fixtures/grad_ops_reference.txt

Every case reduces its output y to a scalar loss sum(y * w), with w a fixed
tensor of y's shape. Each case writes:
    shape_<c>_<i>  shape of input i (and of the output, as shape_<c>_out)
    in_<c>_<i>     values of input i (embedding indices as floats)
    w_<c>          the loss weights
    out_<c>        the output values
    d_<c>_<i>      gradient of the loss w.r.t. input i (float inputs only)
"""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
gen = torch.Generator().manual_seed(4)


def rand(*shape):
    return torch.randn(shape, generator=gen)


def emit(key, values):
    print(key, " ".join(f"{float(v):.9g}" for v in values))


def case(name, inputs, fn, grads):
    """inputs: list of tensors; grads: which inputs are differentiable leaves."""
    leaves = [x.clone().requires_grad_(g) for x, g in zip(inputs, grads)]
    y = fn(*leaves)
    w = rand(*y.shape)
    (y * w).sum().backward()
    for i, x in enumerate(inputs):
        emit(f"shape_{name}_{i}", x.shape)
        emit(f"in_{name}_{i}", x.reshape(-1))
    emit(f"shape_{name}_out", y.shape)
    emit(f"w_{name}", w.reshape(-1))
    emit(f"out_{name}", y.detach().reshape(-1))
    for i, (leaf, g) in enumerate(zip(leaves, grads)):
        if g:
            emit(f"d_{name}_{i}", leaf.grad.reshape(-1))


MATMUL = {
    "mm_3d_2d": ((2, 3, 4), (4, 5)),
    "mm_bcast": ((2, 1, 3, 4), (3, 4, 2)),
    "mm_batched": ((3, 2, 4), (3, 4, 2)),
    "mm_vec_batched": ((4,), (2, 4, 3)),
    "mm_batched_vec": ((2, 3, 4), (4,)),
    "mm_vec_vec": ((4,), (4,)),
}

if __name__ == "__main__":
    for name, (sa, sb) in MATMUL.items():
        case(name, [rand(*sa), rand(*sb)], torch.matmul, [True, True])

    weight = rand(6, 3)
    idx = torch.tensor([[1, 4, 1], [0, 5, 1]])
    case("embedding", [weight, idx.float()], lambda w, i: F.embedding(i.long(), w), [True, False])
    case(
        "embedding_pad",
        [weight, idx.float()],
        lambda w, i: F.embedding(i.long(), w, padding_idx=1),
        [True, False],
    )
