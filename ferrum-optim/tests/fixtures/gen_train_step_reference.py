"""PyTorch (CPU, float32) references for AdamW, clip_grad_norm_ and a
warmup-then-cosine learning-rate schedule, over several steps.

Run from the repo root:
    /path/to/venv/bin/python ferrum-optim/tests/fixtures/gen_train_step_reference.py 2>/dev/null > ferrum-optim/tests/fixtures/train_step_reference.txt

Model: loss = mean((X @ W + b - Y)^2), X [6, 5], W [5, 3], b [3], Y [6, 3],
all from fixed sin/cos formulas (the Rust test builds the same values).

Cases (keys):
  adamw_*     8 steps of AdamW, constant lr 0.05, betas (0.9, 0.95), eps 1e-8,
              weight_decay 0.1: loss before each step, W and b after each step.
  clip_*      one backward, then clip_grad_norm_ with max_norm 0.5 (clips) and
              100 (does not): returned norm and the gradients after clipping.
  sched_lr    lr for steps 0..11 of SequentialLR(LinearLR(1/4, 1.0, 3),
              CosineAnnealingLR(8, 1e-3)), milestones [4], base lr 0.05.
  all_*       12 steps of AdamW + clip_grad_norm_(0.5) + that schedule: loss,
              norm before clipping, lr, and W and b after each step.
"""
import math
import torch

torch.set_default_dtype(torch.float32)

LR, BETAS, EPS, WD = 0.05, (0.9, 0.95), 1e-8, 0.1
WARMUP, TOTAL, MIN_LR = 4, 12, 1e-3


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def data():
    x = torch.tensor([[math.sin(0.37 * i + 0.91 * j) * 2.0 for j in range(5)] for i in range(6)])
    y = torch.tensor([[math.cos(0.53 * i - 0.29 * j) for j in range(3)] for i in range(6)])
    w = torch.tensor([[math.sin(1.3 * i + 0.7 * j + 0.2) * 0.5 for j in range(3)] for i in range(5)])
    b = torch.tensor([0.1, -0.2, 0.05])
    return x, y, w.requires_grad_(True), b.requires_grad_(True)


def loss_fn(x, y, w, b):
    return ((x @ w + b - y) ** 2).mean()


def schedule(opt):
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0 / WARMUP, end_factor=1.0, total_iters=WARMUP - 1)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL - WARMUP, eta_min=MIN_LR)
    return torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], milestones=[WARMUP])


def main():
    # AdamW, constant lr.
    x, y, w, b = data()
    opt = torch.optim.AdamW([w, b], lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    losses, ws, bs = [], [], []
    for _ in range(8):
        opt.zero_grad()
        l = loss_fn(x, y, w, b)
        l.backward()
        opt.step()
        losses.append(l.item())
        ws += w.detach().flatten().tolist()
        bs += b.detach().flatten().tolist()
    emit("adamw_loss", losses)
    emit("adamw_w", ws)
    emit("adamw_b", bs)

    # Clipping alone.
    for name, max_norm in [("clip_small", 0.5), ("clip_large", 100.0)]:
        x, y, w, b = data()
        loss_fn(x, y, w, b).backward()
        norm = torch.nn.utils.clip_grad_norm_([w, b], max_norm)
        emit(f"{name}_norm", [norm.item()])
        emit(f"{name}_gw", w.grad.flatten())
        emit(f"{name}_gb", b.grad.flatten())

    # Schedule alone.
    x, y, w, b = data()
    opt = torch.optim.SGD([w, b], lr=LR)
    sched = schedule(opt)
    lrs = []
    for _ in range(TOTAL):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    emit("sched_lr", lrs)

    # All together.
    x, y, w, b = data()
    opt = torch.optim.AdamW([w, b], lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    sched = schedule(opt)
    losses, norms, lrs, ws, bs = [], [], [], [], []
    for _ in range(TOTAL):
        opt.zero_grad()
        l = loss_fn(x, y, w, b)
        l.backward()
        norms.append(torch.nn.utils.clip_grad_norm_([w, b], 0.5).item())
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
        losses.append(l.item())
        ws += w.detach().flatten().tolist()
        bs += b.detach().flatten().tolist()
    emit("all_loss", losses)
    emit("all_norm", norms)
    emit("all_lr", lrs)
    emit("all_w", ws)
    emit("all_b", bs)


if __name__ == "__main__":
    main()
