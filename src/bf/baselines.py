"""Routine baselines. Each returns a probability distribution over the 24 tokens for every target.

All baselines only use the user's own slots before the anchor (the forecast origin), so they are
valid online forecasters for both unseen users and the per-user temporal split.

* yesterday      - token in the same slot 24 h earlier
* last_week      - token in the same slot 7 days earlier (falls back to yesterday, then profile)
* persistence    - last observed token before the anchor
* user_majority  - the user's most frequent token so far
* user_profile   - the user's most frequent token at this time of day (+-1 slot) on previous days

Point forecasts are turned into distributions as (1 - eps) * one_hot + eps * smoothed profile, with eps
fitted on training data. That keeps NLL finite and comparable with the neural models.
"""
import numpy as np

from . import config as C
from .tokenize import N_TOKENS
from .windows import IGNORE, Timeline, Windows

NAMES = ("yesterday", "last_week", "persistence", "user_majority", "user_profile")
ALPHA_USER = 5.0      # prior strength (in slots) of the population distribution for a user's histogram
BETA_PROFILE = 2.0    # prior strength of the user's histogram for a time-of-day profile


class History:
    """Cumulative token counts for one user, so 'everything before t' lookups are O(1)."""

    def __init__(self, tl: Timeline, prior: np.ndarray):
        T = len(tl.tok)
        onehot = np.zeros((T, N_TOKENS))
        obs = tl.observed
        onehot[np.flatnonzero(obs), tl.tok[obs]] = 1
        self.cum = np.vstack([np.zeros(N_TOKENS), np.cumsum(onehot, 0)])      # counts in [0, t)
        # Profile: counts per slot-of-day, cumulative over time.
        self.sod = tl.sod
        self.onehot = onehot
        self.tok = tl.tok
        self.obs = obs
        self.prior = prior
        last = np.full(T + 1, -1)
        cur = -1
        for t in range(T):
            last[t] = cur
            if obs[t]:
                cur = tl.tok[t]
        last[T] = cur
        self.last_obs_before = last
        # cum_sod[t, s, v]: count of v at slot-of-day s among slots < t. T*48*24 floats is small here.
        cs = np.zeros((T + 1, C.SLOTS_PER_DAY, N_TOKENS))
        for t in range(T):
            cs[t + 1] = cs[t]
            if obs[t]:
                cs[t + 1, tl.sod[t], tl.tok[t]] += 1
        self.cum_sod = cs

    def user_dist(self, t: int) -> np.ndarray:
        c = self.cum[t]
        return (c + ALPHA_USER * self.prior) / (c.sum() + ALPHA_USER)

    def profile_dist(self, t: int, sod: int) -> np.ndarray:
        ss = [(sod - 1) % C.SLOTS_PER_DAY, sod, (sod + 1) % C.SLOTS_PER_DAY]
        c = self.cum_sod[t, ss].sum(0)
        return (c + BETA_PROFILE * self.user_dist(t)) / (c.sum() + BETA_PROFILE)

    def token_at(self, i: int) -> int:
        if 0 <= i < len(self.tok) and self.obs[i]:
            return int(self.tok[i])
        return -1


def point_forecasts(h: History, t: int, target: int, sod: int) -> dict[str, int]:
    """Top-1 token of each baseline for one target index (anchor t), -1 if undefined."""
    prof = h.profile_dist(t, sod)
    y1 = h.token_at(target - C.SLOTS_PER_DAY)
    w1 = h.token_at(target - 7 * C.SLOTS_PER_DAY)
    return {
        "yesterday": y1,
        "last_week": w1 if w1 >= 0 else y1,
        "last_week_defined": int(w1 >= 0),
        "persistence": int(h.last_obs_before[t]),
        "user_majority": int(h.cum[t].argmax()) if h.cum[t].sum() > 0 else -1,
        "user_profile": int(prof.argmax()) if h.cum_sod[t].sum() > 0 else -1,
        "_profile": prof,
    }


def raw_forecasts(tls: dict[str, Timeline], w: Windows, prior: np.ndarray) -> dict:
    """Per-target (flattened over K) point forecasts plus the smoothed profile used for smoothing."""
    hist = {uid: History(tls[uid], prior) for uid in w.users}
    K = w.y.shape[1]
    n = len(w) * K
    out = {k: np.full(n, -1, np.int64) for k in (*NAMES, "last_week_defined")}
    prof = np.zeros((n, N_TOKENS))
    udist = np.zeros((n, N_TOKENS))
    for i in range(len(w)):
        uid = w.users[w.user[i]]
        h = hist[uid]
        t = int(w.anchor[i])
        for k in range(K):
            j = i * K + k
            if w.y[i, k] == IGNORE:
                continue
            f = point_forecasts(h, t, t + k, int(w.sod[i, -K + k]))
            for name in (*NAMES, "last_week_defined"):
                out[name][j] = f[name]
            prof[j] = f["_profile"]
            udist[j] = h.user_dist(t)
    unused = prof.sum(1) == 0          # ignored targets: fill with uniform so arrays stay well defined
    prof[unused] = 1.0 / N_TOKENS
    udist[unused] = 1.0 / N_TOKENS
    out["_profile"] = prof
    out["_user"] = udist
    return out


def to_probs(raw: dict, name: str, eps: float) -> np.ndarray:
    """(1 - eps) * one_hot(point forecast) + eps * smoothed distribution.

    The smoothing distribution is the user's histogram for user_majority and the time-of-day profile for
    every other baseline. For user_profile the point forecast is the profile's own argmax, so eps = 1 is the
    raw profile. Undefined point forecasts fall back to the smoothing distribution.
    """
    base = raw["_user"] if name == "user_majority" else raw["_profile"]
    pred = raw[name]
    ok = pred >= 0
    p = eps * base
    p[np.flatnonzero(ok), pred[ok]] += 1 - eps
    p[~ok] = base[~ok]
    return p / p.sum(1, keepdims=True)


# eps <= 0.5 keeps the point forecast as the top-1 token, so top-1 accuracy and macro-F1 measure the
# baseline itself; the smoothing distribution only orders the remaining tokens (top-3) and sets the NLL.
EPS_GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
EPS_GRID_DIST = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def fit_eps(raw: dict, y: np.ndarray, name: str) -> float:
    keep = y != IGNORE
    best, best_nll = None, np.inf
    grid = EPS_GRID_DIST if name in ("user_majority", "user_profile") else EPS_GRID
    for eps in grid:
        p = to_probs(raw, name, eps)[keep]
        nll = -np.log(np.clip(p[np.arange(len(p)), y[keep]], 1e-12, None)).mean()
        if nll < best_nll:
            best, best_nll = eps, nll
    return best
