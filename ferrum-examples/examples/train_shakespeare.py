"""PyTorch twin of examples/train_shakespeare.rs: the same model, the same
initial weights, the same training windows in the same order, the same AdamW,
clipping and learning-rate schedule, the same validation windows, and the same
metrics.jsonl format, so the two loss curves can be compared step by step.

    python ferrum-examples/examples/train_shakespeare.py --data input.txt --out run-torch --threads 4

Defaults match the Rust example. `--device cuda` trains on the GPU (the weights
are still drawn on the host, so they equal the Rust run's), and the last line
printed is the same `RESULT ...` summary as the Rust example's.

Numerics are pinned, not left to PyTorch's defaults (`apply_settings`):
float32 throughout, matmuls in full FP32 (`set_float32_matmul_precision
("highest")`, `allow_tf32 = False`; TF32 off, like FERRUM's default, unless
`--allow-tf32`, the counterpart of FERRUM_ALLOW_TF32=1), no
autocast, eager mode (no `torch.compile`). Attention is
`F.scaled_dot_product_attention`, which picks its own kernel among the
enabled backends; AdamW uses PyTorch's default implementation
(`foreach=None`, `fused=None`). Every run prints a `PYTORCH_SETTINGS` line;
`--print-settings` prints it and exits. Data: Tiny Shakespeare,
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
(SHA-256 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed; a
different file only prints a warning).

Shared with the Rust side:
- character vocabulary = sorted distinct characters; first 90% train;
- SplitMix64 for the init (Box-Muller, cosine branch), the window offsets
  (multiply-shift), the evaluation windows and sampling;
- init: norms 1, weights N(0, 0.02), wo and w_down scaled by 1/sqrt(2 layers),
  drawn in parameter order, row-major, rounded to float32;
- lr at step s: (s+1)/warmup * lr during warmup, then cosine to lr/10.
"""
import argparse
import hashlib
import json
import math
import os
import time

import torch
import torch.nn.functional as F

SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
VAL_SEED, TRAIN_EVAL_SEED, SAMPLE_SEED = 1234, 4321, 2024
EPS, ROPE_BASE, INIT_STD = 1e-5, 10000.0, 0.02
M64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & M64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & M64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def below(self, n):
        return (self.next_u64() * n) >> 64

    def next_f64(self):
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


def normal(rng):
    u1, u2 = rng.next_f64(), rng.next_f64()
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


class Windows:
    def __init__(self, tokens, batch, seq, seed, device="cpu"):
        self.tokens, self.batch, self.seq, self.rng = tokens, batch, seq, SplitMix64(seed)
        self.device = device

    def next_batch(self):
        n = len(self.tokens) - self.seq
        offs = [self.rng.below(n) for _ in range(self.batch)]
        x = torch.stack([self.tokens[s : s + self.seq] for s in offs])
        y = torch.stack([self.tokens[s + 1 : s + self.seq + 1] for s in offs])
        return x.to(self.device), y.to(self.device)


def param_names(layers):
    names = ["emb"]
    for l in range(layers):
        names += [f"l{l}_norm1", f"l{l}_wq", f"l{l}_wk", f"l{l}_wv", f"l{l}_wo", f"l{l}_norm2"]
        names += [f"l{l}_w_gate", f"l{l}_w_up", f"l{l}_w_down"]
    return names + ["norm_f", "head"]


def param_shape(a, vocab, name):
    d, h = a.d_model, a.hidden
    if name == "emb":
        return (vocab, d)
    if name == "head":
        return (d, vocab)
    if "norm" in name:
        return (d,)
    if name.endswith("w_gate") or name.endswith("w_up"):
        return (d, h)
    if name.endswith("w_down"):
        return (h, d)
    return (d, d)


def init_params(a, vocab):
    rng = SplitMix64(a.seed)
    params = {}
    for name in param_names(a.layers):
        shape = param_shape(a, vocab, name)
        n = math.prod(shape)
        if "norm" in name:
            values = [1.0] * n
        else:
            std = INIT_STD / math.sqrt(2 * a.layers) if name.endswith("wo") or name.endswith("w_down") else INIT_STD
            values = [normal(rng) * std for _ in range(n)]
        params[name] = torch.tensor(values, dtype=torch.float32).reshape(shape).requires_grad_(True)
    return params


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope(x):
    hd = x.shape[-1]
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, hd, 2, dtype=torch.int64, device=x.device).float() / hd))
    freqs = torch.outer(torch.arange(x.shape[-2], device=x.device).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return x * emb.cos() + rotate_half(x) * emb.sin()


def forward(p, a, tokens):
    x = F.embedding(tokens, p["emb"])
    b, t, d = x.shape
    hd = d // a.heads
    heads = lambda y: y.view(b, t, a.heads, hd).transpose(1, 2)
    for l in range(a.layers):
        h = F.rms_norm(x, (d,), p[f"l{l}_norm1"], EPS)
        q, k, v = (heads(h @ p[f"l{l}_{w}"]) for w in ("wq", "wk", "wv"))
        att = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + att.transpose(1, 2).reshape(b, t, d) @ p[f"l{l}_wo"]
        h = F.rms_norm(x, (d,), p[f"l{l}_norm2"], EPS)
        x = x + (F.silu(h @ p[f"l{l}_w_gate"]) * (h @ p[f"l{l}_w_up"])) @ p[f"l{l}_w_down"]
    return F.rms_norm(x, (d,), p["norm_f"], EPS) @ p["head"]


def lr_at(a, s):
    min_lr = a.lr / 10.0
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    if s < a.steps:
        prog = (s - a.warmup) / (a.steps - a.warmup)
        return min_lr + (a.lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr


def lm_loss(p, a, x, y):
    logits = forward(p, a, x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


@torch.no_grad()
def evaluate(p, a, tokens, seed):
    w = Windows(tokens, a.batch, a.seq, seed, a.device)
    return sum(lm_loss(p, a, *w.next_batch()).item() for _ in range(a.eval_batches)) / a.eval_batches


@torch.no_grad()
def sample(p, a, chars, prompt_ids, n, temperature, seed):
    rng = SplitMix64(seed)
    ids = list(prompt_ids)
    for _ in range(n):
        ctx = torch.tensor([ids[-a.seq :]], device=a.device)
        last = forward(p, a, ctx)[0, -1].double()
        w = torch.exp((last - last.max()) / temperature).tolist()
        r = rng.next_f64() * sum(w)
        pick = len(w) - 1
        for i, wi in enumerate(w):
            if r < wi:
                pick = i
                break
            r -= wi
        ids.append(pick)
    return "".join(chars[i] for i in ids[len(prompt_ids) :])


def apply_settings(allow_tf32=False):
    """Pin the numerics the comparison with FERRUM depends on, instead of
    relying on PyTorch's defaults: float32 matmuls in full FP32 (no TF32,
    like FERRUM's default), no TF32 in cuDNN, eager mode (torch.compile is
    never called), and AdamW with PyTorch's default implementation.
    `allow_tf32` (--allow-tf32, to match FERRUM_ALLOW_TF32=1) lets the CUDA
    matmuls use TF32 instead: precision "high" and cuda.matmul.allow_tf32;
    cuDNN stays off (the model runs no convolutions)."""
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = False


def settings_line():
    def flag(name):
        f = getattr(torch.backends.cuda, name, None)
        return "n/a" if f is None else str(f())
    return (
        f"PYTORCH_SETTINGS torch={torch.__version__} cuda={torch.version.cuda} "
        f"float32_matmul_precision={torch.get_float32_matmul_precision()} "
        f"cuda.matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} mode=eager torch.compile=off "
        f"dtype=float32 autocast=off sdpa_flash={flag('flash_sdp_enabled')} "
        f"sdpa_mem_efficient={flag('mem_efficient_sdp_enabled')} sdpa_math={flag('math_sdp_enabled')} "
        f"sdpa_cudnn={flag('cudnn_sdp_enabled')}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--print-settings", action="store_true",
                    help="print the PyTorch settings this script runs with, then exit")
    ap.add_argument("--out", default="run-torch")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=344)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--stop-at", type=int, default=None)
    ap.add_argument("--sample-len", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    ap.add_argument("--allow-tf32", action="store_true",
                    help="TF32 CUDA matmuls (FERRUM_ALLOW_TF32=1's counterpart); default full FP32")
    a = ap.parse_args()
    apply_settings(a.allow_tf32)
    if a.print_settings:
        print(settings_line())
        return
    if not a.data:
        ap.error("--data is required")
    cuda = a.device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise SystemExit(f"--device {a.device}: torch.cuda.is_available() is False")

    torch.set_num_threads(a.threads)
    raw = open(a.data, "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        print(f"warning: {a.data} has SHA-256 {digest}, expected {SHA256}")
    text = raw.decode("utf-8")
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([index[c] for c in text], dtype=torch.int64)
    cut = int(len(ids) * 0.9)
    train, val = ids[:cut], ids[cut:]

    # Drawn on the host (same weights as the Rust run), then moved as leaves.
    p = {n: t.detach().to(a.device).requires_grad_(True) for n, t in init_params(a, len(chars)).items()}
    names = param_names(a.layers)
    opt = torch.optim.AdamW([p[n] for n in names], lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    windows = Windows(train, a.batch, a.seq, a.seed + 1, a.device)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "metrics.jsonl"), "w")
    print(f"{len(text)} chars, vocab {len(chars)}, {sum(t.numel() for t in p.values())} parameters, "
          f"torch {torch.__version__}, threads {torch.get_num_threads()}, device {a.device}")
    d = opt.defaults
    print(settings_line() + f" adamw_foreach={d.get('foreach')} adamw_fused={d.get('fused')}")

    def log_eval(step):
        v, tr = evaluate(p, a, val, VAL_SEED), evaluate(p, a, train, TRAIN_EVAL_SEED)
        log.write(json.dumps({"step": step, "val_loss": round(v, 6), "train_eval_loss": round(tr, 6)}) + "\n")
        log.flush()
        print(f"step {step:5}  val {v:.4f}  train(eval) {tr:.4f}")

    log_eval(0)
    start = time.perf_counter()
    end = min(a.stop_at or a.steps, a.steps)
    losses, timed_steps, timed_secs = [], 0, 0.0
    for step in range(end):
        t0 = time.perf_counter()
        lr = lr_at(a, step)
        x, y = windows.next_batch()
        opt.zero_grad(set_to_none=True)
        loss = lm_loss(p, a, x, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p[n] for n in names], 1.0).item()
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        if cuda:
            torch.cuda.synchronize()  # count the queued kernels in this step's time
        secs = time.perf_counter() - t0
        s = step + 1
        losses.append(loss.item())
        if s > 10:  # same window as the Rust RESULT line: after the first 10 steps
            timed_steps += 1
            timed_secs += secs
        log.write(json.dumps({"step": s, "loss": round(loss.item(), 6), "lr": lr, "grad_norm": round(norm, 4),
                              "tokens_per_sec": round(a.batch * a.seq / secs, 1),
                              "elapsed_s": round(time.perf_counter() - start, 2)}) + "\n")
        if s % 10 == 0:
            print(f"step {s:5}  loss {loss.item():.4f}  lr {lr:.2e}  {a.batch * a.seq / secs:.0f} tok/s")
        if s % a.eval_every == 0 or s == end:
            log_eval(s)
    log.close()
    if end == a.steps:
        txt = sample(p, a, chars, [index["\n"]], a.sample_len, 0.8, SAMPLE_SEED)
        open(os.path.join(a.out, "sample.txt"), "w").write(txt)
        print("--- sample ---\n" + txt)
    last = losses[-10:]
    tps = timed_steps * a.batch * a.seq / timed_secs if timed_steps else float("nan")
    print(f"RESULT device={a.device} steps={end} final_loss={losses[-1]:.4f} "
          f"mean_loss_last10={sum(last) / len(last):.4f} tokens_per_sec={tps:.0f}")


if __name__ == "__main__":
    main()
