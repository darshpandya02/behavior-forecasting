"""Run both evaluation protocols and store every method's predicted distributions.

cross_user  5-fold split by user (12 unseen users per fold). Models train on 42 users, early-stop on 6
            more, and are tested on the 12 unseen users' whole timelines.
temporal    Per-user temporal holdout: the last 30% of each user's observed slots are the test period.
            One pooled model trains on everyone's earlier slots (the final 15% of that period is used for
            early stopping), then a copy is fine-tuned on each user's own early slots.

Baselines are computed on exactly the same targets. Outputs go to artifacts/preds_<protocol>.npz.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .baselines import NAMES as BASELINES, fit_eps, raw_forecasts, to_probs
from .models import MODELS, n_params
from .tokenize import N_TOKENS
from .train import fit, predict
from .windows import IGNORE, load_timelines, make_windows, temporal_cut

MODEL_NAMES = tuple(MODELS)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def population_prior(tls, users, target_range=None) -> np.ndarray:
    c = np.ones(N_TOKENS)
    for u in users:
        tl = tls[u]
        lo, hi = target_range(u) if target_range else (0, len(tl.tok))
        t = tl.tok[lo:hi]
        c += np.bincount(t[t < N_TOKENS], minlength=N_TOKENS)
    return c / c.sum()


def baseline_probs(tls, w_fit, w_eval, prior):
    """eps fitted on w_fit (training data), applied to w_eval. Returns {name: probs [n, K, V]}, eps, raw."""
    raw_fit = raw_forecasts(tls, w_fit, prior)
    raw_eval = raw_forecasts(tls, w_eval, prior)
    yf = w_fit.y.reshape(-1)
    out, eps = {}, {}
    for name in BASELINES:
        eps[name] = fit_eps(raw_fit, yf, name)
        out[name] = to_probs(raw_eval, name, eps[name]).reshape(len(w_eval), -1, N_TOKENS).astype(np.float32)
    return out, eps, raw_eval


def folds(users: list[str], k: int = C.N_FOLDS, seed: int = C.SEED) -> list[list[str]]:
    perm = list(np.random.default_rng(seed).permutation(users))
    return [sorted(perm[i::k]) for i in range(k)]


def fold_split(users: list[str], fi: int, fs=None) -> tuple[list[str], list[str], list[str]]:
    """(train, val, test) participants for outer fold fi: 12 test users, 6 early-stopping users drawn from
    the remaining 48, and the other 42 for training. Hyperparameter tuning only ever sees train + val."""
    fs = fs or folds(users)
    test_users = fs[fi]
    rest = [u for u in users if u not in test_users]
    rng = np.random.default_rng(100 + fi)
    val_users = sorted(rng.choice(rest, size=6, replace=False).tolist())
    train_users = [u for u in rest if u not in val_users]
    return train_users, val_users, test_users


def run_cross_user(tls, seeds=C.SEEDS, models=MODEL_NAMES, mc=C.MC_SAMPLES, context=C.CONTEXT, save=True, tag="cross_user"):
    users = sorted(tls)
    fs = folds(users)
    parts = {"x": [], "y": [], "user": [], "anchor": [], "fold": []}
    probs = {}
    meta = {"folds": fs, "eps": [], "train_info": []}
    ckpt_dir = C.ARTIFACTS / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fi in range(len(fs)):
        train_users, val_users, test_users = fold_split(users, fi, fs)
        w_tr = make_windows(tls, train_users, context=context)
        w_va = make_windows(tls, val_users, context=context)
        w_te = make_windows(tls, users, context=context)
        # keep only the fold's test users, but index users globally so folds can be concatenated
        sel = np.isin(np.array(users)[w_te.user], test_users)
        for key, arr in (("x", w_te.x), ("y", w_te.y), ("user", w_te.user), ("anchor", w_te.anchor)):
            parts[key].append(arr[sel])
        parts["fold"].append(np.full(sel.sum(), fi))
        w_te_sel = _subset(w_te, sel)
        log(f"[{tag}] fold {fi}: train {len(w_tr)} val {len(w_va)} test {len(w_te_sel)} windows")

        prior = population_prior(tls, train_users)
        bp, eps, _ = baseline_probs(tls, w_tr, w_te_sel, prior)
        meta["eps"].append(eps)
        for name, p in bp.items():
            probs.setdefault(name, []).append(p)

        for name in models:
            for seed in seeds:
                t0 = time.time()
                model, info = fit(name, w_tr, w_va, seed, model=MODELS[name](context=context))
                p = predict(model, w_te_sel)
                probs.setdefault(f"{name}_s{seed}", []).append(p.astype(np.float32))
                info.update(fold=fi, model=name, seed=seed, seconds=round(time.time() - t0, 1), params=n_params(model))
                meta["train_info"].append({k: v for k, v in info.items() if k != "val_history"})
                log(f"[{tag}] fold {fi} {name} s{seed}: {info['epochs_run']} epochs, val nll {info['best_val_nll']:.4f}, {info['seconds']}s")
                if seed == seeds[0] and mc:
                    mean, samples = predict(model, w_te_sel, mc=mc)
                    probs.setdefault(f"{name}_mc", []).append(mean.astype(np.float32))
                    probs.setdefault(f"{name}_mc_std", []).append(samples.std(0).astype(np.float16))
                    probs.setdefault(f"{name}_mc_exp_entropy", []).append(
                        (-(samples * np.log(np.clip(samples, 1e-12, None))).sum(-1)).mean(0).astype(np.float32))
                if save and seed == seeds[0]:
                    torch.save(model.state_dict(), ckpt_dir / f"{tag}_fold{fi}_{name}.pt")
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out.update({f"p_{k}": np.concatenate(v) for k, v in probs.items()})
    if save:
        np.savez_compressed(C.ARTIFACTS / f"preds_{tag}.npz", users=np.array(users), **out)
        (C.ARTIFACTS / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
    return out, meta


def _subset(w, sel):
    from .windows import Windows
    return Windows(w.x[sel], w.sod[sel], w.wd[sel], w.y[sel], w.user[sel], w.anchor[sel], w.users)


FT_LR = 3e-4
FT_MAX_EPOCHS = 10


def run_temporal(tls, seeds=C.SEEDS, models=MODEL_NAMES, mc=C.MC_SAMPLES, finetune=("transformer",)):
    users = sorted(tls)
    cut = {u: temporal_cut(tls[u]) for u in users}
    # early-stopping boundary: the last 15% (of observed slots) of each user's training period
    vcut = {}
    for u in users:
        obs = np.flatnonzero(tls[u].observed)
        obs_tr = obs[obs < cut[u]]
        vcut[u] = int(obs_tr[int(len(obs_tr) * 0.85)])
    w_tr = make_windows(tls, users, target_range=lambda u: (0, vcut[u]))
    w_va = make_windows(tls, users, target_range=lambda u: (vcut[u], cut[u]))
    w_fit = make_windows(tls, users, target_range=lambda u: (0, cut[u]))
    w_te = make_windows(tls, users, target_range=lambda u: (cut[u], len(tls[u].tok)))
    log(f"[temporal] train {len(w_tr)} val {len(w_va)} test {len(w_te)} windows")
    prior = population_prior(tls, users, lambda u: (0, cut[u]))
    bp, eps, _ = baseline_probs(tls, w_fit, w_te, prior)
    probs = dict(bp)
    meta = {"cut": cut, "val_cut": vcut, "eps": eps, "train_info": [], "finetune": []}
    for name in models:
        for seed in seeds:
            t0 = time.time()
            model, info = fit(name, w_tr, w_va, seed)
            probs[f"{name}_s{seed}"] = predict(model, w_te).astype(np.float32)
            info.update(model=name, seed=seed, seconds=round(time.time() - t0, 1))
            meta["train_info"].append({k: v for k, v in info.items() if k != "val_history"})
            log(f"[temporal] {name} s{seed}: {info['epochs_run']} epochs, val nll {info['best_val_nll']:.4f}")
            if seed == seeds[0] and mc:
                mean, samples = predict(model, w_te, mc=mc)
                probs[f"{name}_mc"] = mean.astype(np.float32)
                probs[f"{name}_mc_std"] = samples.std(0).astype(np.float16)
                probs[f"{name}_mc_exp_entropy"] = (-(samples * np.log(np.clip(samples, 1e-12, None))).sum(-1)).mean(0).astype(np.float32)
            if name in finetune:
                probs[f"{name}_ft_s{seed}"] = finetune_per_user(tls, model, name, users, vcut, cut, w_te, seed, meta)
    np.savez_compressed(C.ARTIFACTS / "preds_temporal.npz", users=np.array(users), x=w_te.x, y=w_te.y,
                        user=w_te.user, anchor=w_te.anchor, **{f"p_{k}": v for k, v in probs.items()})
    (C.ARTIFACTS / "meta_temporal.json").write_text(json.dumps(meta, indent=1))


def finetune_per_user(tls, base_model, name, users, vcut, cut, w_te, seed, meta):
    """Copy the pooled model and fine-tune it on one user's own training slots (early stop on their val slots)."""
    import copy
    out = np.zeros((len(w_te), w_te.y.shape[1], N_TOKENS), np.float32)
    state = copy.deepcopy(base_model.state_dict())
    for ui, u in enumerate(users):
        sel = w_te.user == ui
        if not sel.any():
            continue
        wu_tr = make_windows(tls, [u], target_range=lambda _: (0, vcut[u]))
        wu_va = make_windows(tls, [u], target_range=lambda _: (vcut[u], cut[u]))
        m = MODELS[name]()
        m.load_state_dict(state)
        if len(wu_tr) >= 8 and len(wu_va) >= 1:
            m, info = fit(name, wu_tr, wu_va, seed, epochs=FT_MAX_EPOCHS, lr=FT_LR, bs=32, patience=2, model=m)
            meta["finetune"].append({"user": u[:8], "seed": seed, "epochs": info["epochs_run"], "val_nll": info["best_val_nll"]})
        wu_te = _subset(w_te, sel)
        wu_te.user = np.zeros(sel.sum(), np.int64)
        wu_te.users = [u]
        out[sel] = predict(m, wu_te)
    log(f"[temporal] fine-tuned {name} s{seed} per user")
    return out


def main():
    torch.set_num_threads(C.TORCH_THREADS)
    tls = load_timelines(pd.read_csv(C.ARTIFACTS / "tokens.csv.gz"))
    which = sys.argv[1:] or ["cross_user", "temporal", "context"]
    if "cross_user" in which:
        run_cross_user(tls)
    if "temporal" in which:
        run_temporal(tls)
    if "context" in which:
        # Ablation: history length N = 1, 2, 3 days, transformer only, one seed.
        res = {}
        for days in (1, 2, 3):
            out, _ = run_cross_user(tls, seeds=(0,), models=("transformer",), mc=0, context=days * C.SLOTS_PER_DAY,
                                    save=False, tag=f"context{days}d")
            y = out["y"].reshape(-1)
            keep = y != IGNORE
            from .metrics import point_metrics
            res[f"{days}d"] = {m: point_metrics(out[f"p_{m}"].reshape(-1, N_TOKENS)[keep], y[keep])
                               for m in ("transformer_s0", "persistence", "user_profile")}
            res[f"{days}d"]["n_targets"] = int(keep.sum())
            log(f"context {days}d: {res[f'{days}d']['transformer_s0']}")
        (C.ARTIFACTS / "context_ablation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
