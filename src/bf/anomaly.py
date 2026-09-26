"""Deviation-from-personal-baseline scoring, evaluated with injected synthetic routine changes.

There is no ground truth for real anomalies in ExtraSensory, so we plant them. For every unseen user
(cross-user fold model, the user was never trained on) and every eligible weekday, one copy of the
timeline is altered on that day only:

  weekend_swap  - the day's tokens are replaced by the same slots of one of the user's weekend days
  time_shift    - the day's routine is delayed by 3 hours (tokens taken from 6 slots earlier)
  other_user    - the day's tokens are replaced by another (random) user's day at the same slots

The missingness pattern of the altered day is kept, so a detector cannot use "how many slots were
recorded". Negatives are all of the users' real, unaltered eligible days.

A day's raw score is its mean 1-step-ahead surprisal, -log p(token_t | 24 h of history before t), over the
day's observed slots. The personal-baseline score is a z-score of that against the same user's other
real days (leave-one-out). Scorers:

  transformer        deterministic transformer surprisal
  transformer_mc     MC Dropout mean-probability surprisal
  transformer_mc_excess  surprisal minus the predictive entropy (surprise beyond the model's own uncertainty)
  profile            surprisal under the user's time-of-day profile, built from their other real days of
                     the same type (weekday or weekend; all other days if there is no other day of that type)
  hamming            share of the day's slots whose token differs from that profile's argmax
  combined           z(transformer_mc) + z(profile)

The profile is day-type aware on purpose. An earlier version built it from all other days, which
includes the very weekend day that a weekend_swap copies from; the swapped day then looked more
typical than real days (AUROC 0.21), a leak in the evaluation rather than a property of the detector.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from .experiment import folds
from .metrics import auroc_ci
from .models import MODELS
from .tokenize import N_TOKENS
from .train import predict
from .windows import IGNORE, Timeline, load_timelines, make_windows

MIN_OBS_DAY = 12
SHIFT = 6
INJECTIONS = ("weekend_swap", "time_shift", "other_user")
SCORERS = ("transformer", "transformer_mc", "transformer_mc_excess", "profile", "hamming")
ALL_SCORERS = (*SCORERS, "combined")


def day_slots(tl: Timeline, day: int) -> np.ndarray:
    return np.flatnonzero(tl.day == day)


def eligible_days(tl: Timeline) -> list[int]:
    out = []
    for d in np.unique(tl.day):
        if d == 0:
            continue                              # needs a day of history
        s = day_slots(tl, d)
        if tl.observed[s].sum() >= MIN_OBS_DAY:
            out.append(int(d))
    return out


def _fill_from(src_tok: np.ndarray, sod_src: np.ndarray, want_sod: int) -> int:
    """Source token at a slot of day, or the nearest observed one within +-2 slots, else -1."""
    for off in (0, -1, 1, -2, 2):
        idx = np.flatnonzero(sod_src == (want_sod + off) % C.SLOTS_PER_DAY)
        if len(idx) and src_tok[idx[0]] < N_TOKENS:
            return int(src_tok[idx[0]])
    return -1


def inject(tl: Timeline, day: int, kind: str, rng, tls: dict, uid: str) -> tuple[Timeline, float] | None:
    """Copy of tl with `day` altered. Returns (timeline, share of observed slots whose token changed)."""
    tok = tl.tok.copy()
    s = day_slots(tl, day)
    obs = s[tl.observed[s]]
    if kind == "weekend_swap":
        if tl.wd[s[0]] >= 5:
            return None
        wk = [d for d in np.unique(tl.day) if tl.wd[day_slots(tl, d)[0]] >= 5 and tl.observed[day_slots(tl, d)].sum() >= MIN_OBS_DAY]
        if not wk:
            return None
        src = day_slots(tl, int(rng.choice(wk)))
        src_tok, src_sod = tl.tok[src], tl.sod[src]
    elif kind == "time_shift":
        src = s - SHIFT
        src = src[src >= 0]
        src_tok, src_sod = tl.tok[src], (tl.sod[src] + SHIFT) % C.SLOTS_PER_DAY
    elif kind == "other_user":
        other = tls[str(rng.choice([u for u in tls if u != uid]))]
        days = eligible_days(other)
        if not days:
            return None
        src = day_slots(other, int(rng.choice(days)))
        src_tok, src_sod = other.tok[src], other.sod[src]
    else:
        raise ValueError(kind)
    for t in obs:
        v = _fill_from(src_tok, src_sod, int(tl.sod[t]))
        if v >= 0:
            tok[t] = v
    changed = float((tok[obs] != tl.tok[obs]).mean())
    return Timeline(tl.user, tok, tl.sod, tl.wd, tl.day), changed


def profile_counts(tl: Timeline, exclude_day: int) -> np.ndarray:
    """Time-of-day token distribution from the user's other real days of the same type (weekday/weekend)."""
    c = np.zeros((C.SLOTS_PER_DAY, N_TOKENS))
    weekend = tl.wd >= 5
    target_weekend = bool(weekend[tl.day == exclude_day][0])
    m = tl.observed & (tl.day != exclude_day) & (weekend == target_weekend)
    if m.sum() < MIN_OBS_DAY:
        m = tl.observed & (tl.day != exclude_day)
    np.add.at(c, (tl.sod[m], tl.tok[m]), 1)
    user = c.sum(0) + 1.0
    user /= user.sum()
    c3 = c + np.roll(c, 1, 0) + np.roll(c, -1, 0)
    return (c3 + 2.0 * user) / (c3.sum(1, keepdims=True) + 2.0)


def score_day(tl: Timeline, day: int, model, real_tl: Timeline, mc: int) -> dict:
    s = day_slots(tl, day)
    lo, hi = int(s[0]), int(s[-1]) + 1
    w = make_windows({tl.user: tl}, [tl.user], target_range=lambda _: (lo, hi))
    k0 = w.y[:, 0] != IGNORE
    y = w.y[k0, 0]
    out = {}
    p = predict(model, w)[k0, 0]
    out["transformer"] = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())
    if mc:
        pm, _ = predict(model, w, mc=mc)
        pm = pm[k0, 0]
        sur = -np.log(np.clip(pm[np.arange(len(y)), y], 1e-12, None))
        ent = -(pm * np.log(np.clip(pm, 1e-12, None))).sum(1)
        out["transformer_mc"] = float(sur.mean())
        out["transformer_mc_excess"] = float((sur - ent).mean())
        out["_slot_surprisal"] = sur.tolist()
        out["_slot_entropy"] = ent.tolist()
        out["_slot_t"] = w.anchor[k0].tolist()
    prof = profile_counts(real_tl, day)
    obs = s[tl.observed[s]]
    pp = prof[tl.sod[obs], tl.tok[obs]]
    out["profile"] = float(-np.log(pp).mean())
    out["hamming"] = float((prof[tl.sod[obs]].argmax(1) != tl.tok[obs]).mean())
    out["n_obs"] = int(len(obs))
    return out


def main():
    torch.set_num_threads(C.TORCH_THREADS)
    tls = load_timelines(pd.read_csv(C.ARTIFACTS / "tokens.csv.gz"))
    users = sorted(tls)
    rng = np.random.default_rng(C.SEED)
    rows = []
    for fi, test_users in enumerate(folds(users)):
        model = MODELS["transformer"]()
        model.load_state_dict(torch.load(C.ARTIFACTS / "checkpoints" / f"cross_user_fold{fi}_transformer.pt"))
        model.eval()
        for u in test_users:
            tl = tls[u]
            days = eligible_days(tl)
            for d in days:
                r = score_day(tl, d, model, tl, C.MC_SAMPLES)
                rows.append({"user": u, "fold": fi, "day": d, "weekday": int(tl.wd[day_slots(tl, d)[0]]),
                             "kind": "real", "label": 0, "changed": 0.0, **r})
                for kind in INJECTIONS:
                    inj = inject(tl, d, kind, rng, tls, u)
                    if inj is None or inj[1] == 0:
                        continue
                    r = score_day(inj[0], d, model, tl, C.MC_SAMPLES)
                    rows.append({"user": u, "fold": fi, "day": d, "weekday": int(tl.wd[day_slots(tl, d)[0]]),
                                 "kind": kind, "label": 1, "changed": inj[1], **r})
            print(f"fold {fi} {u[:8]}: {len(days)} days", file=sys.stderr, flush=True)
    df = pd.DataFrame(rows)

    # Personal-baseline z-scores: each day against the same user's other real days.
    for sc in SCORERS:
        z = np.full(len(df), np.nan)
        for u, g in df.groupby("user"):
            real = g[g.kind == "real"]
            for i, r in g.iterrows():
                ref = real.loc[real.day != r.day, sc]
                if len(ref) >= 2:
                    z[df.index.get_loc(i)] = (r[sc] - ref.mean()) / (ref.std(ddof=1) + 1e-6)
        df[f"z_{sc}"] = z
    df["combined"] = df["z_transformer_mc"] + df["z_profile"]
    df["z_combined"] = df["combined"]

    res = {"n_real_days": int((df.kind == "real").sum()), "n_users": int(df.user.nunique()),
           "injections": {}, "real_day_flags": {}}
    for kind in INJECTIONS:
        sub = df[df.kind.isin(["real", kind])].dropna(subset=[f"z_{s}" for s in SCORERS])
        entry = {"n_injected": int((sub.kind == kind).sum()),
                 "mean_share_of_slots_changed": float(df.loc[df.kind == kind, "changed"].mean())}
        groups = sub.user.to_numpy()
        for sc in ALL_SCORERS:
            entry[f"raw_{sc}"] = auroc_ci(sub[sc].to_numpy(), sub.label.to_numpy(), groups, 500)
            entry[f"z_{sc}"] = auroc_ci(sub[f"z_{sc}"].to_numpy(), sub.label.to_numpy(), groups, 500)
        res["injections"][kind] = entry
        print(kind, {k: round(v["auroc"], 3) for k, v in entry.items() if isinstance(v, dict)}, file=sys.stderr)
    # All injection types pooled
    sub = df.dropna(subset=[f"z_{s}" for s in SCORERS])
    res["injections"]["pooled"] = {f"z_{sc}": auroc_ci(sub[f"z_{sc}"].to_numpy(), sub.label.to_numpy(), sub.user.to_numpy(), 500)
                                   for sc in ALL_SCORERS}
    real = df[df.kind == "real"]
    for thr in (2.0, 3.0):
        flagged = real[f"z_transformer_mc"] > thr
        # detection rate of injected days at the same threshold
        det = {k: float((df.loc[df.kind == k, "z_transformer_mc"] > thr).mean()) for k in INJECTIONS}
        res["real_day_flags"][f"z>{thr:g}"] = {"real_days_flagged": int(flagged.sum()), "share": float(flagged.mean()),
                                               "injected_detected": det}
    df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(C.ARTIFACTS / "anomaly_days.csv", index=False)
    df[df.kind == "real"][["user", "day", "_slot_t", "_slot_surprisal", "_slot_entropy"]].to_json(
        C.ARTIFACTS / "anomaly_real_slots.json", orient="records")
    (C.RESULTS / "anomaly_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["injections"]["pooled"], indent=1))


if __name__ == "__main__":
    main()
