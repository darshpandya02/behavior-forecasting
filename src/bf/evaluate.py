"""Tables, per-horizon and per-user results, calibration and MC Dropout uncertainty from stored predictions."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from .baselines import NAMES as BASELINES
from .experiment import MODEL_NAMES
from .metrics import KEYS, bootstrap, ece, paired_diff, point_metrics, summarize
from .tokenize import N_TOKENS
from .windows import IGNORE, load_timelines

LABELS = {
    "yesterday": "Same slot yesterday", "last_week": "Same slot last week (fallback: yesterday)",
    "persistence": "Persistence (last observed token)", "user_majority": "Per-user majority",
    "user_profile": "Per-user time-of-day profile", "transformer": "Transformer encoder",
    "tcn": "TCN (causal dilated CNN)", "lstm": "LSTM", "transformer_ft": "Transformer, fine-tuned per user",
    "transformer_mc": "Transformer + MC Dropout (30 samples)",
}


def load(tag):
    z = np.load(C.ARTIFACTS / f"preds_{tag}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def method_probs(d, name) -> list[np.ndarray]:
    if f"p_{name}" in d:
        return [d[f"p_{name}"]]
    return [d[k] for k in sorted(d) if k.startswith(f"p_{name}_s")]


def flat(d, sel_k=None):
    y = d["y"]
    K = y.shape[1]
    ks = np.tile(np.arange(K), len(y))
    users = np.repeat(d["user"], K)
    yf = y.reshape(-1)
    keep = yf != IGNORE
    if sel_k is not None:
        keep &= ks == sel_k
    return keep, yf, users, ks


def table(d, methods, n_boot=C.BOOTSTRAP, extra_mask=None):
    keep, yf, users, _ = flat(d)
    if extra_mask is not None:
        keep &= extra_mask
    rows = {}
    for m in methods:
        ps = method_probs(d, m)
        if not ps:
            continue
        rows[m] = summarize([p.reshape(-1, N_TOKENS)[keep] for p in ps], yf[keep], users[keep], n_boot)
        rows[m]["n_seeds"] = len(ps)
    return rows, int(keep.sum()), int(len(np.unique(users[keep])))


def per_horizon(d, methods):
    keep, yf, users, ks = flat(d)
    out = {}
    for m in methods:
        ps = method_probs(d, m)
        if not ps:
            continue
        out[m] = []
        for k in range(d["y"].shape[1]):
            sel = keep & (ks == k)
            out[m].append(float(np.mean([point_metrics(p.reshape(-1, N_TOKENS)[sel], yf[sel])["top1"] for p in ps])))
    return out


def per_user(d, methods):
    keep, yf, users, _ = flat(d)
    out = {}
    for ui, u in enumerate(d["users"]):
        sel = keep & (users == ui)
        if sel.sum() == 0:
            continue
        out[str(u)] = {"n": int(sel.sum())}
        for m in methods:
            ps = method_probs(d, m)
            if ps:
                out[str(u)][m] = float(np.mean([point_metrics(p.reshape(-1, N_TOKENS)[sel], yf[sel])["top1"] for p in ps]))
    return out


def last_week_mask(d, tls):
    """True where the slot exactly 7 days before the target was observed (last_week is its own forecast)."""
    K = d["y"].shape[1]
    out = np.zeros(d["y"].size, bool)
    for i, (ui, a) in enumerate(zip(d["user"], d["anchor"])):
        tl = tls[str(d["users"][ui])]
        for k in range(K):
            j = a + k - 7 * C.SLOTS_PER_DAY
            out[i * K + k] = j >= 0 and tl.observed[j]
    return out


def uncertainty(d, name="transformer"):
    """Calibration of deterministic vs MC Dropout predictions, entropy as an error detector, and the
    epistemic part of the uncertainty (mutual information = total entropy - expected entropy)."""
    keep, yf, users, _ = flat(d)
    y = yf[keep]
    out = {}
    variants = {"deterministic": d[f"p_{name}_s0"], "mc_dropout": d[f"p_{name}_mc"]}
    for b in ("persistence", "user_profile"):
        variants[b] = d[f"p_{b}"]
    for v, p in variants.items():
        p = p.reshape(-1, N_TOKENS)[keep]
        conf = p.max(1)
        correct = (p.argmax(1) == y).astype(float)
        e, tab = ece(conf, correct)
        ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(1)
        lo, hi = bootstrap(lambda idx: np.array([ece(conf[idx], correct[idx])[0]]), users[keep], 300)
        out[v] = {"ece": e, "ece_lo": float(lo[0]), "ece_hi": float(hi[0]), "reliability": tab,
                  "mean_conf": float(conf.mean()), "accuracy": float(correct.mean()),
                  "mean_entropy": float(ent.mean()),
                  "error_auroc_entropy": float(roc_auc_score(1 - correct, ent)),
                  "nll": point_metrics(p, y)["nll"]}
    pm = d[f"p_{name}_mc"].reshape(-1, N_TOKENS)[keep]
    total = -(pm * np.log(np.clip(pm, 1e-12, None))).sum(1)
    expected = d[f"p_{name}_mc_exp_entropy"].reshape(-1)[keep]
    mi = np.clip(total - expected, 0, None)
    correct = (pm.argmax(1) == y)
    out["mc_decomposition"] = {
        "total_entropy": float(total.mean()), "expected_entropy_aleatoric": float(expected.mean()),
        "mutual_information_epistemic": float(mi.mean()),
        "error_auroc_mutual_information": float(roc_auc_score(~correct, mi)),
    }
    # accuracy when keeping only the most confident x% of forecasts (selective prediction)
    order = np.argsort(total)
    out["selective_accuracy"] = {f"{int(q * 100)}%": float(correct[order[:max(1, int(len(order) * q))]].mean())
                                 for q in (0.25, 0.5, 0.75, 1.0)}
    return out


def reliability_figure(unc_cu, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect calibration")
    for v, col in (("deterministic", "#3b6fb6"), ("mc_dropout", "#d9822b"), ("persistence", "#6a9f58")):
        tab = [r for r in unc_cu[v]["reliability"] if r["n"] >= 20]
        ax.plot([r["conf"] for r in tab], [r["acc"] for r in tab], marker="o", ms=3, color=col,
                label=f"{v.replace('_', ' ')} (ECE {unc_cu[v]['ece']:.3f})")
    ax.set_xlabel("top-1 confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title("Reliability, unseen users (cross-user CV)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt_table(rows, n, nu, title) -> str:
    lines = [f"**{title}** ({n:,} target slots, {nu} users; mean over seeds, 95% user-bootstrap CI)", "",
             "| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |", "|---|---|---|---|---|"]
    for m, r in rows.items():
        cells = []
        for k in KEYS:
            v = r[k]
            cells.append(f"{v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    tls = load_timelines(pd.read_csv(C.ARTIFACTS / "tokens.csv.gz"))
    res, md = {}, []
    methods_cu = [*BASELINES, *MODEL_NAMES, "transformer_mc"]
    methods_tp = [*BASELINES, *MODEL_NAMES, "transformer_ft", "transformer_mc"]
    for tag, methods, title in (("cross_user", methods_cu, "Unseen users (5-fold cross-user CV)"),
                                ("temporal", methods_tp, "Per-user temporal holdout (last 30% of each user)")):
        d = load(tag)
        rows, n, nu = table(d, methods)
        print(f"{tag}: table done", file=sys.stderr)
        best_base = max(BASELINES, key=lambda b: rows[b]["top1"]["mean"])
        best_base_nll = min(BASELINES, key=lambda b: rows[b]["nll"]["mean"])
        keep, yf, users, _ = flat(d)
        diffs = {}
        for m in [x for x in methods if x not in BASELINES]:
            pm = [p.reshape(-1, N_TOKENS)[keep] for p in method_probs(d, m)]
            pb = [d[f"p_{best_base}"].reshape(-1, N_TOKENS)[keep]]
            pb_nll = [d[f"p_{best_base_nll}"].reshape(-1, N_TOKENS)[keep]]
            diffs[m] = {
                f"top1_vs_{best_base}": paired_diff(pm, pb, yf[keep], users[keep], "top1"),
                f"macro_f1_vs_{best_base}": paired_diff(pm, pb, yf[keep], users[keep], "macro_f1"),
                f"nll_vs_{best_base_nll}": paired_diff(pm, pb_nll, yf[keep], users[keep], "nll"),
            }
        print(f"{tag}: diffs done", file=sys.stderr)
        lw = last_week_mask(d, tls)
        lw_rows, lw_n, lw_nu = table(d, ["last_week", "yesterday", "persistence", "user_profile", "transformer"], 300, lw)
        res[tag] = {"table": rows, "n_targets": n, "n_users": nu, "best_baseline_top1": best_base,
                    "best_baseline_nll": best_base_nll, "diffs": diffs,
                    "per_horizon_top1": per_horizon(d, methods),
                    "per_user_top1": per_user(d, [*BASELINES, *MODEL_NAMES, "transformer_ft"]),
                    "last_week_subset": {"table": lw_rows, "n_targets": lw_n, "n_users": lw_nu,
                                         "share_of_targets": float(lw.reshape(-1)[flat(d)[0]].mean())},
                    "uncertainty": uncertainty(d)}
        md.append(fmt_table(rows, n, nu, title))
        md.append(fmt_table(lw_rows, lw_n, lw_nu, f"{title}, only targets whose slot one week earlier was observed"))
        print(f"{tag}: done", file=sys.stderr)
    ctx = C.ARTIFACTS / "context_ablation.json"
    if ctx.exists():
        res["context_ablation"] = json.loads(ctx.read_text())
    res["train_info"] = {t: json.loads((C.ARTIFACTS / f"meta_{t}.json").read_text())["train_info"] for t in ("cross_user", "temporal")}
    (C.RESULTS / "forecast_results.json").write_text(json.dumps(res, indent=1))
    (C.RESULTS / "forecast_tables.md").write_text("\n\n".join(md) + "\n")
    C.RESULTS.joinpath("figures").mkdir(exist_ok=True)
    reliability_figure(res["cross_user"]["uncertainty"], C.RESULTS / "figures" / "reliability_cross_user.png")
    print("\n\n".join(md))


if __name__ == "__main__":
    main()
