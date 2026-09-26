"""Write the JSON the static dashboard reads (web/data). Only derived tokens and model outputs are
exported, keyed by the dataset's own anonymous UUID prefix; no raw sensor values or GPS coordinates."""
import json

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import LABELS
from .tokenize import CHARGES, MISSING, MOTIONS, N_TOKENS, PLACES, token_parts, vocabulary
from .windows import IGNORE, load_timelines

SHOW_METHODS = ("persistence", "user_profile", "yesterday", "last_week", "user_majority", "transformer", "tcn", "lstm")


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def main():
    tokens = pd.read_csv(C.ARTIFACTS / "tokens.csv.gz")
    tls = load_timelines(tokens)
    zf = np.load(C.ARTIFACTS / "preds_cross_user.npz")
    z = {k: zf[k] for k in ("users", "user", "anchor", "y", "fold", "p_transformer_mc", "p_transformer_mc_std", "p_persistence")}
    users = [str(u) for u in z["users"]]
    res = json.loads((C.RESULTS / "forecast_results.json").read_text())
    anom = json.loads((C.RESULTS / "anomaly_results.json").read_text())
    days_df = pd.read_csv(C.ARTIFACTS / "anomaly_days.csv")
    meta_tp = json.loads((C.ARTIFACTS / "meta_temporal.json").read_text())

    out_dir = C.WEB_DATA / "users"
    out_dir.mkdir(parents=True, exist_ok=True)
    K = z["y"].shape[1]
    index_users = []
    for ui, u in enumerate(users):
        tl = tls[u]
        sid = u[:8]
        T = len(tl.tok)
        sel = np.flatnonzero(z["user"] == ui)
        fold = int(z["fold"][sel[0]]) if len(sel) else None
        fc = {}
        for k, label in ((0, "30min"), (K - 1, "3h")):
            pred = np.full(T, -1)
            p_act = np.full(T, np.nan)
            p_std = np.full(T, np.nan)
            ent = np.full(T, np.nan)
            pers = np.full(T, -1)
            for i in sel:
                t = int(z["anchor"][i]) + k
                if t >= T or z["y"][i, k] == IGNORE:
                    continue
                pm = z["p_transformer_mc"][i, k]
                ps = z["p_transformer_mc_std"][i, k].astype(np.float32)
                y = int(z["y"][i, k])
                pred[t] = int(pm.argmax())
                p_act[t] = pm[y]
                p_std[t] = ps[y]
                ent[t] = -(pm * np.log(np.clip(pm, 1e-12, None))).sum()
                pers[t] = int(z["p_persistence"][i, k].argmax())
            fc[label] = {"pred": pred.tolist(), "p_actual": [r3(v) for v in p_act],
                         "p_actual_std": [r3(v) for v in p_std], "entropy": [r3(v) for v in ent],
                         "persistence": pers.tolist()}
        dd = days_df[days_df.user == u]
        real = dd[dd.kind == "real"]
        days = []
        for d in range(int(tl.day.max()) + 1):
            s = np.flatnonzero(tl.day == d)
            r = real[real.day == d]
            inj = dd[(dd.day == d) & (dd.kind != "real")]
            days.append({
                "day": d, "weekday": int(tl.wd[s[0]]), "observed": int(tl.observed[s].sum()),
                "z": r3(r.z_transformer_mc.iloc[0]) if len(r) else None,
                "z_profile": r3(r.z_profile.iloc[0]) if len(r) else None,
                "surprisal": r3(r.transformer_mc.iloc[0]) if len(r) else None,
                "injected": {k: r3(v) for k, v in zip(inj.kind, inj.z_transformer_mc)},
            })
        obs_days = [d["day"] for d in days if d["observed"] > 0]
        keep_days = list(range(min(obs_days), max(obs_days) + 1))
        if len(keep_days) > 14:          # one participant spans 122 days; show only days with data
            keep_days = obs_days
        per_user = res["cross_user"]["per_user_top1"].get(u, {})
        cut = meta_tp["cut"][u]
        doc = {
            "id": sid, "fold": fold, "slots_per_day": C.SLOTS_PER_DAY, "days": [days[d] for d in keep_days],
            "tokens": {str(d): tl.tok[tl.day == d].tolist() for d in keep_days},
            "forecast": {h: {key: {str(d): np.array(v)[tl.day == d].tolist() for d in keep_days} for key, v in f.items()}
                         for h, f in fc.items()},
            "temporal_test_start": {"day": int(tl.day[cut]), "slot": int(tl.sod[cut])},
            "top1": {m: r3(per_user.get(m)) for m in SHOW_METHODS if m in per_user},
            "n_targets": per_user.get("n", 0),
        }
        (out_dir / f"{sid}.json").write_text(json.dumps(doc, separators=(",", ":")))
        index_users.append({"id": sid, "fold": fold, "days": len(keep_days),
                            "observed_slots": int(tl.observed.sum()),
                            "top1_transformer": r3(per_user.get("transformer")),
                            "top1_persistence": r3(per_user.get("persistence")),
                            "top1_profile": r3(per_user.get("user_profile")),
                            "real_days_flagged": int((real.z_transformer_mc > 2).sum())})

    def slim(tab):
        return {m: {k: {kk: r3(vv) for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in row.items()}
                for m, row in tab.items()}

    index = {
        "users": index_users,
        "vocab": vocabulary(), "places": PLACES, "motions": MOTIONS, "charges": CHARGES, "missing": MISSING,
        "labels": LABELS,
        "results": {t: {"table": slim(res[t]["table"]), "n_targets": res[t]["n_targets"], "n_users": res[t]["n_users"],
                        "per_horizon_top1": {m: [r3(x) for x in v] for m, v in res[t]["per_horizon_top1"].items()}}
                    for t in ("cross_user", "temporal")},
        "calibration": {v: {"ece": r3(res["cross_user"]["uncertainty"][v]["ece"]),
                            "reliability": [{k: (r3(x) if isinstance(x, float) else x) for k, x in b.items()}
                                            for b in res["cross_user"]["uncertainty"][v]["reliability"]]}
                        for v in ("deterministic", "mc_dropout", "persistence", "user_profile")},
        "anomaly": {k: {s: r3(v[s]["auroc"]) for s in v if isinstance(v[s], dict) and "auroc" in v[s]}
                    for k, v in anom["injections"].items()},
        "anomaly_flags": anom["real_day_flags"],
    }
    (C.WEB_DATA / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    print(f"wrote {len(index_users)} user files and index.json to {C.WEB_DATA}")


if __name__ == "__main__":
    main()
