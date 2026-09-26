"""Forecast windows: N=CONTEXT slots of history, K=HORIZON future slots to predict.

An anchor t is the index of the first future slot. Inputs are the tokens at t-CONTEXT .. t-1 (MISSING
before the start of the timeline) followed by K MASK tokens, plus slot-of-day and weekday for every
position. Targets are the observed tokens at t .. t+K-1; unobserved targets get -100 and are ignored.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .tokenize import MASK, MISSING, N_TOKENS

IGNORE = -100


@dataclass
class Timeline:
    user: str
    tok: np.ndarray        # [T] token id or MISSING
    sod: np.ndarray        # [T] slot of day
    wd: np.ndarray         # [T] weekday (0 = Monday)
    day: np.ndarray        # [T] day index since the user's first day

    @property
    def observed(self) -> np.ndarray:
        return self.tok < N_TOKENS


def load_timelines(tokens: pd.DataFrame) -> dict[str, Timeline]:
    out = {}
    for uid, g in tokens.groupby("user", sort=True):
        g = g.sort_values("t")
        out[uid] = Timeline(uid, g.token.to_numpy(np.int64), g.slot_of_day.to_numpy(np.int64),
                            g.weekday.to_numpy(np.int64), g.day.to_numpy(np.int64))
    return out


def temporal_cut(tl: Timeline, frac: float = C.TEMPORAL_TEST_FRAC) -> int:
    """Index such that the last `frac` of the user's observed slots are at or after it."""
    obs_idx = np.flatnonzero(tl.observed)
    return int(obs_idx[int(np.floor(len(obs_idx) * (1 - frac)))])


@dataclass
class Windows:
    x: np.ndarray          # [n, L] input ids
    sod: np.ndarray        # [n, L]
    wd: np.ndarray         # [n, L]
    y: np.ndarray          # [n, K] targets or IGNORE
    user: np.ndarray       # [n] user index into `users`
    anchor: np.ndarray     # [n] anchor slot index within the user's timeline
    users: list[str]

    def __len__(self) -> int:
        return len(self.y)


def make_windows(tls: dict[str, Timeline], users: list[str], target_range=None,
                 context: int = C.CONTEXT, horizon: int = C.HORIZON) -> Windows:
    """Build windows for `users`. target_range(uid) -> (lo, hi) keeps only targets with lo <= index < hi."""
    L = context + horizon
    xs, sods, wds, ys, us, anchors = [], [], [], [], [], []
    for ui, uid in enumerate(users):
        tl = tls[uid]
        T = len(tl.tok)
        lo, hi = target_range(uid) if target_range else (0, T)
        pad = context
        tok = np.concatenate([np.full(pad, MISSING), tl.tok, np.full(horizon, MISSING)])
        # Time features extend naturally backwards/forwards from the grid.
        idx = np.arange(-pad, T + horizon)
        sod = (tl.sod[0] + idx) % C.SLOTS_PER_DAY
        wd = (tl.wd[0] + (tl.sod[0] + idx) // C.SLOTS_PER_DAY) % 7
        obs = tok < N_TOKENS
        cum_obs = np.concatenate([[0], np.cumsum(obs)])
        for t in range(max(lo, 0), min(hi, T)):
            s = t + pad                      # position of anchor in padded arrays
            y = tok[s:s + horizon].copy()
            tgt_idx = np.arange(t, t + horizon)
            keep = (y < N_TOKENS) & (tgt_idx >= lo) & (tgt_idx < hi)
            if not keep.any():
                continue
            if cum_obs[s] - cum_obs[s - context] < C.MIN_CONTEXT_OBSERVED:
                continue
            y[~keep] = IGNORE
            x = np.concatenate([tok[s - context:s], np.full(horizon, MASK)])
            xs.append(x)
            sods.append(sod[s - context:s + horizon])
            wds.append(wd[s - context:s + horizon])
            ys.append(y)
            us.append(ui)
            anchors.append(t)
    if not xs:
        z = np.zeros((0, L), np.int64)
        return Windows(z, z, z, np.zeros((0, horizon), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), users)
    return Windows(np.array(xs), np.array(sods), np.array(wds), np.array(ys), np.array(us), np.array(anchors), users)
