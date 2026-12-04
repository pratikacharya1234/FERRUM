"""PyTorch (CPU, float32) references for RNNCell (tanh), LSTMCell and GRUCell.

Run from the repo root:
    /path/to/venv/bin/python ferrum-nn/tests/fixtures/gen_rnn_cells_reference.py 2>/dev/null > ferrum-nn/tests/fixtures/rnn_cells_reference.txt

Keys (per cell c in rnn, lstm, gru):
  x_<c> h_<c> [c0_lstm]     inputs ([2,3] input, [2,4] state)
  wih_<c> whh_<c> bih_<c> bhh_<c>   parameters, PyTorch layout ([gates*H, in])
  y_<c>                     output h' (flattened); for lstm also yc_lstm
  c_rnn dx_rnn              loss weights C and gradient of sum(h' * C) with respect to x (rnn only)
"""
import math
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)
IN, H, B = 3, 4, 2


def vals(n, seed):
    return [math.sin(seed * 0.37 + i * 0.91) * 1.1 for i in range(n)]


def emit(key, flat):
    print(key, " ".join(f"{float(v):.9g}" for v in flat))


def load(cell, names, seed0):
    with torch.no_grad():
        for i, name in enumerate(names):
            p = getattr(cell, name)
            p.copy_(torch.tensor(vals(p.numel(), seed0 + i), dtype=torch.float32).reshape(p.shape))


def params_out(c, cell, names):
    for key, name in zip(["wih", "whh", "bih", "bhh"], names):
        emit(f"{key}_{c}", getattr(cell, name).detach().reshape(-1))


def main():
    x = torch.tensor(vals(B * IN, 1), dtype=torch.float32).reshape(B, IN)
    h0 = torch.tensor(vals(B * H, 2), dtype=torch.float32).reshape(B, H)
    c0 = torch.tensor(vals(B * H, 3), dtype=torch.float32).reshape(B, H)
    names = ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]

    # RNNCell (tanh)
    cell = nn.RNNCell(IN, H, nonlinearity="tanh")
    load(cell, names, 10)
    emit("x_rnn", x.reshape(-1))
    emit("h_rnn", h0.reshape(-1))
    params_out("rnn", cell, names)
    xg = x.clone().requires_grad_(True)
    c_w = torch.tensor(vals(B * H, 4), dtype=torch.float32).reshape(B, H)
    emit("c_rnn", c_w.reshape(-1))
    y = cell(xg, h0)
    loss = (y * c_w).sum()
    loss.backward()
    emit("y_rnn", y.detach().reshape(-1))
    emit("dx_rnn", xg.grad.reshape(-1))

    # LSTMCell
    cell = nn.LSTMCell(IN, H)
    load(cell, names, 20)
    emit("x_lstm", x.reshape(-1))
    emit("h_lstm", h0.reshape(-1))
    emit("c0_lstm", c0.reshape(-1))
    params_out("lstm", cell, names)
    with torch.no_grad():
        yh, yc = cell(x, (h0, c0))
    emit("y_lstm", yh.reshape(-1))
    emit("yc_lstm", yc.reshape(-1))

    # GRUCell
    cell = nn.GRUCell(IN, H)
    load(cell, names, 30)
    emit("x_gru", x.reshape(-1))
    emit("h_gru", h0.reshape(-1))
    params_out("gru", cell, names)
    with torch.no_grad():
        yg = cell(x, h0)
    emit("y_gru", yg.reshape(-1))


if __name__ == "__main__":
    main()
