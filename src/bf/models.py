"""Sequence models over [context tokens | K MASK tokens]; each predicts the tokens at the MASK positions.

All three share the same input embedding (token + slot-of-day + weekday) and output head, so they differ
only in the sequence mixer. Dropout is placed so that MC Dropout (dropout left on at test time) samples
from the whole network.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .tokenize import N_TOKENS, VOCAB_IN


class Embed(nn.Module):
    def __init__(self, d: int, length: int, dropout: float, positional: bool):
        super().__init__()
        self.tok = nn.Embedding(VOCAB_IN, d)
        self.sod = nn.Embedding(C.SLOTS_PER_DAY, d)
        self.wd = nn.Embedding(7, d)
        self.wkend = nn.Embedding(2, d)
        self.pos = nn.Parameter(torch.zeros(1, length, d)) if positional else None
        self.drop = nn.Dropout(dropout)

    def forward(self, x, sod, wd):
        h = self.tok(x) + self.sod(sod) + self.wd(wd) + self.wkend((wd >= 5).long())
        if self.pos is not None:
            h = h + self.pos
        return self.drop(h)


class Transformer(nn.Module):
    """Bidirectional encoder. MASK positions attend to the whole context (and to each other)."""

    def __init__(self, d=64, layers=2, heads=4, ff=128, dropout=0.3, context=C.CONTEXT, horizon=C.HORIZON):
        super().__init__()
        self.horizon = horizon
        self.embed = Embed(d, context + horizon, dropout, positional=True)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_TOKENS)

    def forward(self, x, sod, wd):
        h = self.enc(self.embed(x, sod, wd))
        return self.head(self.norm(h[:, -self.horizon:]))


class LSTM(nn.Module):
    """Unidirectional LSTM over context then MASK positions (each future step sees context + earlier steps)."""

    def __init__(self, d=64, hidden=128, layers=2, dropout=0.3, context=C.CONTEXT, horizon=C.HORIZON):
        super().__init__()
        self.horizon = horizon
        self.embed = Embed(d, context + horizon, dropout, positional=False)
        # inter-layer dropout only exists with 2+ layers (PyTorch warns otherwise)
        self.rnn = nn.LSTM(d, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, N_TOKENS)

    def forward(self, x, sod, wd):
        h, _ = self.rnn(self.embed(x, sod, wd))
        return self.head(self.drop(h[:, -self.horizon:]))


class CausalBlock(nn.Module):
    def __init__(self, ch, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):                     # [B, C, L]
        z = self.drop(F.gelu(self.c1(F.pad(h, (self.pad, 0)))))
        z = self.drop(F.gelu(self.c2(F.pad(z, (self.pad, 0)))))
        return h + z


class TCN(nn.Module):
    """Causal dilated 1D CNN (temporal convolutional network); receptive field 253 slots > 54 input positions."""

    def __init__(self, d=64, kernel=3, dilations=(1, 2, 4, 8, 16, 32), dropout=0.3, context=C.CONTEXT, horizon=C.HORIZON):
        super().__init__()
        self.horizon = horizon
        self.embed = Embed(d, context + horizon, dropout, positional=False)
        self.blocks = nn.Sequential(*[CausalBlock(d, kernel, dl, dropout) for dl in dilations])
        self.head = nn.Linear(d, N_TOKENS)

    def forward(self, x, sod, wd):
        h = self.embed(x, sod, wd).transpose(1, 2)
        h = self.blocks(h).transpose(1, 2)
        return self.head(h[:, -self.horizon:])


MODELS = {"transformer": Transformer, "tcn": TCN, "lstm": LSTM}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def enable_mc_dropout(m: nn.Module) -> None:
    """Eval mode everywhere except dropout layers (no batch norm in these models, so this is exact)."""
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
    # nn.TransformerEncoderLayer uses a fused fast path in eval mode that skips dropout; training flag
    # on the layers themselves keeps dropout active.
    for mod in m.modules():
        if isinstance(mod, (nn.TransformerEncoderLayer, nn.LSTM)):
            mod.train()
