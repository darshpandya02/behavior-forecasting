"""Forecast metrics with user-level (cluster) bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from . import config as C


def point_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    top = np.argsort(-p, axis=1)
    labels = np.unique(y)
    return {
        "top1": float((top[:, 0] == y).mean()),
        "top3": float((top[:, :3] == y[:, None]).any(1).mean()),
        "macro_f1": float(f1_score(y, top[:, 0], labels=labels, average="macro", zero_division=0)),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
    }


def bootstrap(fn, groups: np.ndarray, n: int = C.BOOTSTRAP, seed: int = C.SEED) -> tuple[np.ndarray, np.ndarray]:
    """Resample whole users with replacement. fn(idx) -> vector of statistics. Returns (lo, hi) at 95%."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    by = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[g] for g in pick])
        stats.append(fn(idx))
    stats = np.array(stats)
    return np.percentile(stats, 2.5, axis=0), np.percentile(stats, 97.5, axis=0)


KEYS = ("top1", "top3", "macro_f1", "nll")


def _user_stats(p: np.ndarray, y: np.ndarray, groups: np.ndarray, uniq: np.ndarray, V: int) -> np.ndarray:
    """Per-user sufficient statistics [n_users, 3 + 3V]: n, top1 hits, top3 hits, sum NLL is in col 3,
    then per-class true positives, false positives and false negatives (for macro-F1)."""
    top = np.argsort(-p, axis=1)[:, :3]
    pred = top[:, 0]
    hit1 = pred == y
    hit3 = (top == y[:, None]).any(1)
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))
    gi = np.searchsorted(uniq, groups)
    U = len(uniq)
    out = np.zeros((U, 4 + 3 * V))
    np.add.at(out[:, 0], gi, 1)
    np.add.at(out[:, 1], gi, hit1)
    np.add.at(out[:, 2], gi, hit3)
    np.add.at(out[:, 3], gi, nll)
    tp = np.zeros((U, V)); fp = np.zeros((U, V)); fn = np.zeros((U, V))
    np.add.at(tp, (gi[hit1], y[hit1]), 1)
    np.add.at(fp, (gi[~hit1], pred[~hit1]), 1)
    np.add.at(fn, (gi[~hit1], y[~hit1]), 1)
    out[:, 4:4 + V], out[:, 4 + V:4 + 2 * V], out[:, 4 + 2 * V:] = tp, fp, fn
    return out


def _from_stats(st: np.ndarray, V: int) -> np.ndarray:
    """st: [..., 4 + 3V] summed statistics -> [..., 4] (top1, top3, macro_f1, nll).

    Macro-F1 averages over classes present in the targets (tp + fn > 0), matching point_metrics."""
    n = st[..., 0]
    tp, fp, fn = st[..., 4:4 + V], st[..., 4 + V:4 + 2 * V], st[..., 4 + 2 * V:]
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    present = (tp + fn) > 0
    mf1 = (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)
    return np.stack([st[..., 1] / n, st[..., 2] / n, mf1, st[..., 3] / n], -1)


def _boot_weights(U: int, n: int, seed: int) -> np.ndarray:
    """[n, U] counts: how often each user is drawn in each bootstrap resample."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, U, size=(n, U))
    w = np.zeros((n, U))
    np.add.at(w, (np.repeat(np.arange(n), U), idx.reshape(-1)), 1)
    return w


def summarize(probs_by_seed: list[np.ndarray], y: np.ndarray, groups: np.ndarray, n_boot: int = C.BOOTSTRAP) -> dict:
    """Metrics averaged over seeds, with a 95% user-bootstrap CI of that seed average (users resampled
    with replacement; the same resamples are used for every method, so CIs are comparable)."""
    V = probs_by_seed[0].shape[1]
    uniq = np.unique(groups)
    w = _boot_weights(len(uniq), n_boot, C.SEED)
    full, boots = [], []
    for p in probs_by_seed:
        st = _user_stats(p, y, groups, uniq, V)
        full.append(_from_stats(st.sum(0), V))
        boots.append(_from_stats(w @ st, V))
    full, boots = np.array(full), np.mean(boots, 0)
    out = {}
    for i, k in enumerate(KEYS):
        out[k] = {"mean": float(full[:, i].mean()), "seed_std": float(full[:, i].std()),
                  "lo": float(np.percentile(boots[:, i], 2.5)), "hi": float(np.percentile(boots[:, i], 97.5))}
    return out


def paired_diff(pa: list[np.ndarray], pb: list[np.ndarray], y, groups, key="top1", n_boot: int = C.BOOTSTRAP) -> dict:
    """a - b for one metric (each averaged over its seeds), with a paired user-bootstrap 95% CI."""
    V = pa[0].shape[1]
    uniq = np.unique(groups)
    w = _boot_weights(len(uniq), n_boot, C.SEED)
    i = KEYS.index(key)

    def agg(ps):
        sts = [_user_stats(p, y, groups, uniq, V) for p in ps]
        return (np.mean([_from_stats(s.sum(0), V)[i] for s in sts]),
                np.mean([_from_stats(w @ s, V)[:, i] for s in sts], 0))
    fa, ba = agg(pa)
    fb, bb = agg(pb)
    d = ba - bb
    return {"diff": float(fa - fb), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = C.ECE_BINS) -> tuple[float, list[dict]]:
    """Expected calibration error of top-1 confidence, with equal-width bins, plus the reliability table."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    table, e = [], 0.0
    for b in range(bins):
        m = which == b
        if not m.any():
            table.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": 0, "conf": None, "acc": None})
            continue
        c, a = float(conf[m].mean()), float(correct[m].mean())
        e += m.mean() * abs(c - a)
        table.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()), "conf": c, "acc": a})
    return float(e), table


def auroc_ci(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_boot: int = C.BOOTSTRAP) -> dict:
    def stat(idx):
        l = labels[idx]
        if l.min() == l.max():
            return np.array([np.nan])
        return np.array([roc_auc_score(l, scores[idx])])
    full = roc_auc_score(labels, scores)
    rng = np.random.default_rng(C.SEED)
    uniq = np.unique(groups)
    by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by[g] for g in rng.choice(uniq, len(uniq))])
        vals.append(stat(idx)[0])
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return {"auroc": float(full), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)),
            "n_pos": int(labels.sum()), "n_neg": int((1 - labels).sum())}
