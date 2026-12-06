"""PyTorch (CPU, float32) reference for a tiny decoder-only transformer: logits,
loss, the gradient of every parameter, and every parameter after one AdamW step.

Run from the repo root:
    python ferrum-examples/tests/fixtures/gen_tiny_transformer_reference.py > ferrum-examples/tests/fixtures/tiny_transformer_reference.txt

Model (LLaMA-style, no biases): token embedding, N_LAYERS pre-norm blocks of
    x = x + attn(rms_norm(x));  x = x + swiglu(rms_norm(x))
with causal multi-head attention and rotary embeddings ("rotate half" layout),
then a final RMSNorm and an untied LM head. Linear weights are stored
[in, out] (FERRUM's layout): y = x @ W.

PyTorch's own kernels serve as the reference wherever one exists:
F.rms_norm, F.scaled_dot_product_attention(is_causal=True), F.silu,
F.cross_entropy and torch.optim.AdamW. RoPE has no built-in and is written as
in Hugging Face's LLaMA.

Keys: shape_<p>, init_<p>, grad_<p>, after_<p> per parameter <p> (in
PARAM_ORDER), plus tokens, targets, shape_logits, logits, loss.
"""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
gen = torch.Generator().manual_seed(7)

VOCAB, D, HEADS, HIDDEN, N_LAYERS = 11, 8, 2, 12, 2
BATCH, SEQ = 3, 5
HEAD_DIM = D // HEADS
EPS = 1e-5
ROPE_BASE = 10000.0
LR, BETAS, ADAM_EPS, WEIGHT_DECAY = 1e-2, (0.9, 0.999), 1e-8, 0.1


def param_shapes():
    shapes = {"emb": (VOCAB, D)}
    for l in range(N_LAYERS):
        shapes[f"l{l}_norm1"] = (D,)
        for w in ("wq", "wk", "wv", "wo"):
            shapes[f"l{l}_{w}"] = (D, D)
        shapes[f"l{l}_norm2"] = (D,)
        shapes[f"l{l}_w_gate"] = (D, HIDDEN)
        shapes[f"l{l}_w_up"] = (D, HIDDEN)
        shapes[f"l{l}_w_down"] = (HIDDEN, D)
    shapes["norm_f"] = (D,)
    shapes["head"] = (D, VOCAB)
    return shapes


PARAM_ORDER = list(param_shapes())


def init_params():
    params = {}
    for name, shape in param_shapes().items():
        if "norm" in name:
            p = 1.0 + 0.1 * torch.randn(shape, generator=gen)  # not all ones, so its gradient matters
        elif name == "emb":
            p = torch.randn(shape, generator=gen)
        else:
            p = torch.randn(shape, generator=gen) / shape[0] ** 0.5
        params[name] = p.requires_grad_(True)
    return params


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope(x):
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.int64).float() / HEAD_DIM))
    freqs = torch.outer(torch.arange(x.shape[-2]).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return x * emb.cos() + rotate_half(x) * emb.sin()


def forward(p, tokens):
    x = F.embedding(tokens, p["emb"])
    b, t, _ = x.shape
    heads = lambda y: y.view(b, t, HEADS, HEAD_DIM).transpose(1, 2)
    for l in range(N_LAYERS):
        h = F.rms_norm(x, (D,), p[f"l{l}_norm1"], EPS)
        q, k, v = (heads(h @ p[f"l{l}_{w}"]) for w in ("wq", "wk", "wv"))
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + a.transpose(1, 2).reshape(b, t, D) @ p[f"l{l}_wo"]
        h = F.rms_norm(x, (D,), p[f"l{l}_norm2"], EPS)
        x = x + (F.silu(h @ p[f"l{l}_w_gate"]) * (h @ p[f"l{l}_w_up"])) @ p[f"l{l}_w_down"]
    x = F.rms_norm(x, (D,), p["norm_f"], EPS)
    return x @ p["head"]


def emit(key, values):
    print(key, " ".join(f"{float(v):.9g}" for v in values))


if __name__ == "__main__":
    params = init_params()
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ), generator=gen)
    targets = torch.randint(0, VOCAB, (BATCH, SEQ), generator=gen)
    for name in PARAM_ORDER:
        emit(f"shape_{name}", params[name].shape)
        emit(f"init_{name}", params[name].detach().reshape(-1))
    emit("tokens", tokens.reshape(-1))
    emit("targets", targets.reshape(-1))

    logits = forward(params, tokens)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1))
    loss.backward()
    emit("shape_logits", logits.shape)
    emit("logits", logits.detach().reshape(-1))
    emit("loss", [loss.detach()])
    for name in PARAM_ORDER:
        emit(f"grad_{name}", params[name].grad.reshape(-1))

    opt = torch.optim.AdamW(
        [params[n] for n in PARAM_ORDER], lr=LR, betas=BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY
    )
    opt.step()
    for name in PARAM_ORDER:
        emit(f"after_{name}", params[name].detach().reshape(-1))
