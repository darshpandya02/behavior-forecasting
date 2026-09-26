"""Turn each user's minute-level sensor stream into a timeline of discrete behavior tokens.

A token describes one 30-minute slot as (place, motion, phone charging):

* place   - A / B: the user's two most-visited significant places (DBSCAN on GPS fixes, ranked by minutes
            spent), other: any other fix (another place or in transit), unknown: no GPS fix in the slot.
* motion  - per-minute std of accelerometer magnitude, binned into still / handled / active and
            aggregated over the slot (see config.ACC_* and *_FRAC).
* charge  - plugged (majority of minutes charging or full) or unplugged.

That gives 4 x 3 x 2 = 24 behavior tokens. Slots with fewer than MIN_MINUTES_PER_SLOT recorded minutes
are MISSING (the app was not recording); they are inputs to the models but never targets.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from . import config as C
from .data import load_user, user_ids

PLACES = ("A", "B", "other", "unknown")
MOTIONS = ("still", "handled", "active")
CHARGES = ("unplugged", "plugged")
N_TOKENS = len(PLACES) * len(MOTIONS) * len(CHARGES)   # 24
MISSING = N_TOKENS                                     # input-only ids
MASK = N_TOKENS + 1
VOCAB_IN = N_TOKENS + 2

EARTH_M = 6_371_000.0


def token_id(place: int, motion: int, charge: int) -> int:
    return (place * len(MOTIONS) + motion) * len(CHARGES) + charge


def token_parts(tok: int) -> tuple[int, int, int]:
    place, rest = divmod(int(tok), len(MOTIONS) * len(CHARGES))
    motion, charge = divmod(rest, len(CHARGES))
    return place, motion, charge


def token_name(tok: int) -> str:
    if tok == MISSING:
        return "MISSING"
    p, m, c = token_parts(tok)
    return f"{PLACES[p]}|{MOTIONS[m]}|{CHARGES[c]}"


def vocabulary() -> list[dict]:
    return [{"id": t, "name": token_name(t), "place": PLACES[token_parts(t)[0]],
             "motion": MOTIONS[token_parts(t)[1]], "charge": CHARGES[token_parts(t)[2]]} for t in range(N_TOKENS)]


def minute_places(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Per-minute place code (0=A, 1=B, 2=other, 3=unknown) from DBSCAN significant places."""
    out = np.full(len(lat), 3, dtype=np.int64)
    ok = np.isfinite(lat) & np.isfinite(lon)
    if ok.sum() < C.PLACE_MIN_MINUTES:
        out[ok] = 2
        return out
    X = np.radians(np.c_[lat[ok], lon[ok]])
    lab = DBSCAN(eps=C.PLACE_EPS_M / EARTH_M, min_samples=C.PLACE_MIN_MINUTES,
                 metric="haversine", algorithm="ball_tree").fit_predict(X)
    codes = np.full(len(lab), 2, dtype=np.int64)
    ids, counts = np.unique(lab[lab >= 0], return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    for rank, cid in enumerate(order[:2]):
        codes[lab == cid] = rank
    out[ok] = codes
    return out


def minute_motion(acc_std: np.ndarray) -> np.ndarray:
    m = np.full(len(acc_std), 1, dtype=np.int64)
    m[acc_std < C.ACC_STILL] = 0
    m[acc_std >= C.ACC_ACTIVE] = 2
    m[~np.isfinite(acc_std)] = -1
    return m


def tokenize_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Minute rows (timestamp, acc_std, charging, lat, lon) -> one row per 30-minute local-time slot."""
    local = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(C.TZ).dt.tz_localize(None)
    d = pd.DataFrame({
        "slot_start": local.dt.floor(f"{C.SLOT_MINUTES}min"),
        "place": minute_places(df["lat"].to_numpy(), df["lon"].to_numpy()),
        "motion": minute_motion(df["acc_std"].to_numpy()),
        "charging": df["charging"].to_numpy(),
    })
    for c in ("LOC_home", "SLEEPING"):
        if c in df:
            d[c] = df[c].to_numpy()

    rows = []
    for start, g in d.groupby("slot_start", sort=True):
        n = len(g)
        mot = g["motion"].to_numpy()
        valid = mot >= 0
        if n < C.MIN_MINUTES_PER_SLOT or valid.sum() == 0:
            continue
        mv = mot[valid]
        if (mv == 2).mean() >= C.ACTIVE_FRAC:
            motion = 2
        elif (mv == 0).mean() >= C.STILL_FRAC:
            motion = 0
        else:
            motion = 1
        pl = g["place"].to_numpy()
        fixed = pl[pl < 3]
        place = int(np.bincount(fixed, minlength=3).argmax()) if len(fixed) else 3
        charge = int(g["charging"].mean() >= 0.5)
        row = {"slot_start": start, "n_minutes": n, "place": place, "motion": motion, "charge": charge,
               "token": token_id(place, motion, charge)}
        for c in ("LOC_home", "SLEEPING"):
            if c in g:
                v = g[c].to_numpy()
                row[c] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        rows.append(row)
    obs = pd.DataFrame(rows)

    # Full grid from midnight of the first day to the last slot of the last day.
    first = obs["slot_start"].min().normalize()
    last = obs["slot_start"].max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(minutes=C.SLOT_MINUTES)
    grid = pd.DataFrame({"slot_start": pd.date_range(first, last, freq=f"{C.SLOT_MINUTES}min")})
    out = grid.merge(obs, on="slot_start", how="left")
    out["token"] = out["token"].fillna(MISSING).astype(np.int64)
    out["n_minutes"] = out["n_minutes"].fillna(0).astype(np.int64)
    for c in ("place", "motion", "charge"):
        out[c] = out[c].fillna(-1).astype(np.int64)
    out["day"] = ((out["slot_start"] - first) // pd.Timedelta(days=1)).astype(np.int64)
    out["slot_of_day"] = (out["slot_start"].dt.hour * 60 + out["slot_start"].dt.minute) // C.SLOT_MINUTES
    out["weekday"] = out["slot_start"].dt.weekday
    out["t"] = np.arange(len(out))
    return out


def build_all() -> pd.DataFrame:
    parts = []
    for uid in user_ids():
        tl = tokenize_minutes(load_user(uid))
        tl.insert(0, "user", uid)
        parts.append(tl)
        print(f"{uid[:8]}: {len(tl)} slots, {(tl.token < N_TOKENS).sum()} observed", file=sys.stderr)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tl = build_all()
    tl.to_csv(C.ARTIFACTS / "tokens.csv.gz", index=False)

    obs = tl[tl.token < N_TOKENS]
    counts = obs.token.value_counts().reindex(range(N_TOKENS), fill_value=0)
    home_rate = {}
    for p in range(4):
        v = obs.loc[obs.place == p, "LOC_home"].dropna()
        home_rate[PLACES[p]] = {"slots_with_label": int(len(v)), "mean_LOC_home": round(float(v.mean()), 3) if len(v) else None}
    summary = {
        "users": int(tl.user.nunique()),
        "slots_total": int(len(tl)),
        "slots_observed": int(len(obs)),
        "observed_share": round(len(obs) / len(tl), 3),
        "days_per_user_median": float(tl.groupby("user").day.max().add(1).median()),
        "token_counts": {token_name(t): int(counts[t]) for t in range(N_TOKENS)},
        "place_share": {PLACES[p]: round(float((obs.place == p).mean()), 3) for p in range(4)},
        "motion_share": {MOTIONS[m]: round(float((obs.motion == m).mean()), 3) for m in range(3)},
        "charge_share": {CHARGES[c]: round(float((obs.charge == c).mean()), 3) for c in range(2)},
        "place_vs_self_reported_home": home_rate,
    }
    import json
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "tokenization.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
