# perf-m1: memory lifetimes

Config: d_model 768, 12 layers, 12 heads, hidden 2560, seq 256 (99,209,472
parameters), batch 32. MiB as nvidia-smi reports them. Per layer, D = 24 MiB
(`[32,256,768]`), A = 96 MiB (`[32,12,256,256]`), H = 80 MiB (`[8192,2560]`).

## Expected peaks (written before the changes)

Fixed part, unchanged by perf-m1: about 3,310 MiB = weights, gradients, two
moments and the two moment buffers `AdamW::step` writes next (6 x 432 MiB), plus
about 715 MiB of CUDA context and libraries.

| | kept per layer | expected peak, batch 32 |
|---|---|---|
| before (gate1, measured on an A100) | 13 D + 2 A + 5 H forward, 18 D + 2 A + 4 H gradients | 25,612 |
| stage 1: gradients and nodes freed as backward consumes them | 13 D + 2 A + 5 H | 14,760 |
| stage 2: nodes keep only what their backward reads | 8 D + 1 A + 4 H | 11,260 |

The stage rows add the few tensors live at once in the last layer's backward.
