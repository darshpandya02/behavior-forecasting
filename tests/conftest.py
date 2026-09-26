import numpy as np
import pandas as pd
import pytest

from bf import config as C
from bf.windows import Timeline


def synthetic_timeline(uid="u1", days=8, seed=0, p_missing=0.2) -> Timeline:
    """A routine: token 0 at night, 13 in the morning, 7 in the afternoon, with noise and missing slots."""
    rng = np.random.default_rng(seed)
    T = days * C.SLOTS_PER_DAY
    sod = np.arange(T) % C.SLOTS_PER_DAY
    day = np.arange(T) // C.SLOTS_PER_DAY
    wd = (day + 0) % 7
    tok = np.where(sod < 16, 0, np.where(sod < 32, 13, 7))
    noise = rng.random(T) < 0.1
    tok[noise] = rng.integers(0, 24, noise.sum())
    tok[rng.random(T) < p_missing] = 24
    return Timeline(uid, tok.astype(np.int64), sod.astype(np.int64), wd.astype(np.int64), day.astype(np.int64))


@pytest.fixture
def tls():
    return {f"u{i}": synthetic_timeline(f"u{i}", seed=i) for i in range(4)}


def synthetic_minutes(hours=6, start=1444079161, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = hours * 60
    ts = start + 60 * np.arange(n)
    # first half at a "home" location and still, second half elsewhere and active
    half = n // 2
    lat = np.r_[32.88 + rng.normal(0, 1e-5, half), 32.70 + rng.normal(0, 1e-5, n - half)]
    lon = np.r_[-117.23 + rng.normal(0, 1e-5, half), -117.10 + rng.normal(0, 1e-5, n - half)]
    acc = np.r_[np.full(half, 0.001), np.full(n - half, 0.2)]
    charging = np.r_[np.ones(half), np.zeros(n - half)]
    return pd.DataFrame({"timestamp": ts, "acc_std": acc, "charging": charging, "lat": lat, "lon": lon})
