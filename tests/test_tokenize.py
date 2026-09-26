import numpy as np

from bf import config as C
from bf.tokenize import MISSING, N_TOKENS, token_id, token_name, token_parts, tokenize_minutes, vocabulary
from conftest import synthetic_minutes


def test_token_roundtrip():
    seen = set()
    for p in range(4):
        for m in range(3):
            for c in range(2):
                t = token_id(p, m, c)
                assert token_parts(t) == (p, m, c)
                seen.add(t)
    assert seen == set(range(N_TOKENS))
    assert len(vocabulary()) == 24
    assert token_name(MISSING) == "MISSING"


def test_tokenize_minutes_places_motion_charge():
    df = synthetic_minutes(hours=6)
    tl = tokenize_minutes(df)
    assert len(tl) % C.SLOTS_PER_DAY == 0                      # full days
    obs = tl[tl.token < N_TOKENS]
    assert 10 <= len(obs) <= 13                                # 6 hours of 30-minute slots (partial edge slots allowed)
    first, last = obs.iloc[1], obs.iloc[-2]
    assert token_name(first.token) == "A|still|plugged"
    assert token_name(last.token) == "B|active|unplugged"      # the second place is the next biggest cluster


def test_missing_gps_is_unknown_place():
    df = synthetic_minutes(hours=2)
    df["lat"] = np.nan
    df["lon"] = np.nan
    tl = tokenize_minutes(df)
    obs = tl[tl.token < N_TOKENS]
    assert (obs.place == 3).all()


def test_slots_with_too_few_minutes_are_missing():
    df = synthetic_minutes(hours=2)
    # keep the first hour, then only 2 minutes of the next slot
    first_slot = (df.timestamp.iloc[0] // 1800) * 1800
    keep = (df.timestamp < first_slot + 3 * 1800) | (df.timestamp >= first_slot + 4 * 1800 + 1680)
    tl = tokenize_minutes(df[keep].reset_index(drop=True))
    n_by_token = tl.groupby(tl.token < N_TOKENS).n_minutes.min()
    assert (tl.loc[tl.token == MISSING, "n_minutes"] < C.MIN_MINUTES_PER_SLOT).all()
    assert (tl.loc[tl.token < N_TOKENS, "n_minutes"] >= C.MIN_MINUTES_PER_SLOT).all()
    assert (tl.token == MISSING).sum() > 0 and n_by_token.size == 2
