"""Ray Tune hyperparameter sweeps for the transformer, TCN and LSTM, nested inside the cross-user CV.

For every outer fold the sweep only sees that fold's 48 non-test participants: models train on the fold's
42 training participants and the objective is NLL on its 6 early-stopping participants (the same split
`experiment.run_cross_user` uses). The fold's 12 test participants are never loaded into a sweep, so the
tuned configs are evaluated on people that neither training nor tuning saw.

    python -m bf.tune sweep        # 5 folds x 3 models x 40 trials, ASHA early stopping
    python -m bf.tune evaluate     # retrain each fold's best config (3 seeds), score its test users

Trials run concurrently as separate Ray workers. Each asks for CPUS_PER_TRIAL cores and, on a machine
with CUDA, GPU_PER_TRIAL of a GPU (several of these small models fit on one card). Ray does not schedule
Apple GPUs, so on a Mac each trial picks MPS itself and the CPU request alone limits concurrency.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .models import MODELS, n_params
from .windows import Windows, load_timelines, make_windows

N_TRIALS = 40           # per model per outer fold
MAX_EPOCHS = 24         # per trial; ASHA stops most trials far earlier
GRACE_EPOCHS = 3        # ASHA: every trial gets at least this many epochs
REDUCTION = 3           # ASHA: keep the best third at each rung (epochs 3, 9)
TRIAL_PATIENCE = 4      # a trial also stops when its validation NLL stalls this many epochs
CPUS_PER_TRIAL = 2
GPU_PER_TRIAL = 0.25    # only requested when CUDA is available
TUNING = C.RESULTS / "tuning"
MODEL_ORDER = ("transformer", "tcn", "lstm")


def search_space(name: str) -> dict:
    from ray import tune
    common = {
        "lr": tune.loguniform(2e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-4, 1e-1),
        "dropout": tune.uniform(0.05, 0.5),
        "batch_size": tune.choice([64, 128, 256]),
    }
    if name == "transformer":
        arch = {"d": tune.choice([32, 64, 128]), "layers": tune.choice([1, 2, 3, 4]),
                "heads": tune.choice([2, 4, 8]), "ff_mult": tune.choice([2, 4])}
    elif name == "tcn":
        # blocks b -> dilations 1, 2, ..., 2^(b-1)
        arch = {"d": tune.choice([32, 64, 96, 128]), "kernel": tune.choice([2, 3, 5]),
                "blocks": tune.choice([4, 5, 6, 7])}
    elif name == "lstm":
        arch = {"d": tune.choice([32, 64, 128]), "hidden": tune.choice([64, 128, 192, 256]),
                "layers": tune.choice([1, 2, 3])}
    else:
        raise KeyError(name)
    return {**arch, **common}


def build_model(name: str, cfg: dict, context: int = C.CONTEXT):
    if name == "transformer":
        return MODELS[name](d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], ff=cfg["d"] * cfg["ff_mult"],
                            dropout=cfg["dropout"], context=context)
    if name == "tcn":
        return MODELS[name](d=cfg["d"], kernel=cfg["kernel"], dilations=tuple(2 ** i for i in range(cfg["blocks"])),
                            dropout=cfg["dropout"], context=context)
    if name == "lstm":
        return MODELS[name](d=cfg["d"], hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"],
                            context=context)
    raise KeyError(name)


# Settings of the hand-picked models in models.py, written in the sweep's terms (for the tables).
ORIGINAL = {
    "transformer": {"d": 64, "layers": 2, "heads": 4, "ff_mult": 2, "dropout": 0.3},
    "tcn": {"d": 64, "kernel": 3, "blocks": 6, "dropout": 0.3},
    "lstm": {"d": 64, "hidden": 128, "layers": 2, "dropout": 0.3},
}
for _c in ORIGINAL.values():
    _c.update(lr=1e-3, weight_decay=1e-2, batch_size=128)


def check_no_leak(tune_users, test_users) -> None:
    leaked = sorted(set(tune_users) & set(test_users))
    if leaked:
        raise ValueError(f"{len(leaked)} test participant(s) would be used for tuning: {leaked[:3]}")


def sweep_data(tls, fi: int) -> tuple[Windows, Windows, list[str]]:
    """Training and validation windows for fold fi's sweep, built only from its non-test participants."""
    from .experiment import fold_split
    train_users, val_users, test_users = fold_split(sorted(tls), fi)
    check_no_leak(train_users + val_users, test_users)
    w_tr = make_windows(tls, train_users)
    w_va = make_windows(tls, val_users)
    check_no_leak(w_tr.users + w_va.users, test_users)
    return w_tr, w_va, test_users


def trial_resources(cuda: bool | None = None) -> dict:
    cuda = torch.cuda.is_available() if cuda is None else cuda
    return {"cpu": CPUS_PER_TRIAL, "gpu": GPU_PER_TRIAL if cuda else 0}


def _trainable(config, name, train, val, max_epochs, patience, threads):
    from ray import tune
    from .train import fit, pick_device
    torch.set_num_threads(threads)
    model = build_model(name, config)

    def report(epoch, v, best):
        tune.report({"val_nll": v, "best_val_nll": best, "epoch": epoch})
    fit(name, train, val, seed=C.SEED, epochs=max_epochs, lr=config["lr"], bs=config["batch_size"],
        weight_decay=config["weight_decay"], patience=patience, model=model, on_epoch=report, device=pick_device())


def run_sweep(name: str, w_tr: Windows, w_va: Windows, n_trials: int = N_TRIALS, max_epochs: int = MAX_EPOCHS,
              grace: int = GRACE_EPOCHS, patience: int = TRIAL_PATIENCE, tag: str = "", seed: int = C.SEED,
              storage=None) -> dict:
    """One sweep of `n_trials` random configs for one model. Returns the best config and the trial table."""
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    from ray.tune.search.basic_variant import BasicVariantGenerator

    trainable = tune.with_resources(
        tune.with_parameters(_trainable, name=name, train=w_tr, val=w_va, max_epochs=max_epochs,
                             patience=patience, threads=CPUS_PER_TRIAL),
        trial_resources())
    sched = ASHAScheduler(time_attr="training_iteration", max_t=max_epochs, grace_period=min(grace, max_epochs),
                          reduction_factor=REDUCTION)
    storage = storage or (C.ARTIFACTS / "ray_results")
    t0 = time.time()
    tuner = tune.Tuner(
        trainable, param_space=search_space(name),
        tune_config=tune.TuneConfig(metric="best_val_nll", mode="min", num_samples=n_trials, scheduler=sched,
                                    search_alg=BasicVariantGenerator(random_state=seed)),
        run_config=tune.RunConfig(name=f"{name}{tag}", storage_path=str(storage.resolve()), verbose=0))
    grid = tuner.fit()
    return summarize_grid(grid, name, max_epochs, patience, wall=time.time() - t0)


def summarize_grid(grid, name: str, max_epochs: int, patience: int, wall: float | None = None) -> dict:
    """Trial table + best config from a Ray Tune ResultGrid (a fresh sweep or one restored from disk)."""
    rows, first, last = [], [], []
    for r in grid:
        if r.error or r.metrics is None or "best_val_nll" not in r.metrics:
            rows.append({"trial": r.path.rsplit("/", 1)[-1], **r.config, "best_val_nll": None, "epochs": 0,
                         "stopped_by": "error"})
            continue
        df = r.metrics_dataframe
        hist = df["val_nll"].to_numpy()
        first.append(df["timestamp"].iloc[0] - df["time_this_iter_s"].iloc[0])
        last.append(df["timestamp"].iloc[-1])
        epochs = int(r.metrics["training_iteration"])
        if epochs >= max_epochs:
            why = "max_epochs"
        elif len(hist) > patience and hist[-patience:].min() >= hist[:-patience].min() - 1e-4:
            why = "patience"
        else:
            why = "asha"
        rows.append({"trial": r.metrics.get("trial_id", ""), **r.config, "best_val_nll": float(r.metrics["best_val_nll"]),
                     "epochs": epochs, "stopped_by": why})
    if wall is None and first:        # restored sweep: first trial start to last trial report
        wall = max(last) - min(first)
    ok = [r for r in rows if r["best_val_nll"] is not None]
    best = min(ok, key=lambda r: r["best_val_nll"])
    cfg = {k: best[k] for k in search_space(name)}
    cfg = {k: (v.item() if hasattr(v, "item") else v) for k, v in cfg.items()}
    return {"model": name, "best_config": cfg, "best_val_nll": best["best_val_nll"], "n_trials": len(rows),
            "n_errors": len(rows) - len(ok), "wall_seconds": round(float(wall or 0), 1),
            "total_epochs": int(sum(r["epochs"] for r in rows)),
            "stopped_by": {k: sum(r["stopped_by"] == k for r in rows) for k in ("asha", "patience", "max_epochs", "error")},
            "trials": rows}


def _ray_init(num_cpus=None):
    # Ray would otherwise start every worker through `uv run` again; the project venv is already active.
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    import ray
    if not ray.is_initialized():
        ray.init(num_cpus=num_cpus, include_dashboard=False, log_to_driver=False, configure_logging=False)


def sweep_all(tls, folds_=range(C.N_FOLDS), models=MODEL_ORDER, n_trials=N_TRIALS) -> dict:
    from .experiment import log
    _ray_init()
    import ray
    res = ray.cluster_resources()
    hw = {"device_in_trials": "cuda" if torch.cuda.is_available() else
          ("mps" if torch.backends.mps.is_available() else "cpu"),
          "cuda_available": torch.cuda.is_available(), "ray_cpus": int(res.get("CPU", 0)),
          "ray_gpus": float(res.get("GPU", 0)), "resources_per_trial": trial_resources(),
          "max_concurrent_trials": int(res.get("CPU", 0)) // CPUS_PER_TRIAL,
          "torch": torch.__version__, "ray": ray.__version__}
    out = {"settings": {"n_trials": n_trials, "max_epochs": MAX_EPOCHS, "grace_epochs": GRACE_EPOCHS,
                        "reduction_factor": REDUCTION, "trial_patience": TRIAL_PATIENCE, "seed": C.SEED,
                        "objective": "min validation NLL (nats) on the fold's 6 early-stopping participants"},
           "hardware": hw, "sweeps": []}
    TUNING.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for fi in folds_:
        w_tr, w_va, test_users = sweep_data(tls, fi)
        log(f"[tune] fold {fi}: train {len(w_tr)} val {len(w_va)} windows; {len(test_users)} test users held out")
        for name in models:
            s = run_sweep(name, w_tr, w_va, n_trials=n_trials, tag=f"_fold{fi}", max_epochs=MAX_EPOCHS,
                          seed=C.SEED + 100 * fi + MODEL_ORDER.index(name))
            s.update(fold=fi, test_users=[u[:8] for u in test_users])
            out["sweeps"].append(s)
            write_sweeps(out)          # after every sweep, so an interrupted run keeps what finished
            log(f"[tune] fold {fi} {name}: best val nll {s['best_val_nll']:.4f} in {s['wall_seconds']}s, "
                f"{s['total_epochs']} epochs over {s['n_trials']} trials, stopped {s['stopped_by']}, {s['best_config']}")
    out["wall_seconds_total"] = round(time.time() - t_all, 1)
    write_sweeps(out)
    return out


def collect_finished(storage=None, n_trials=N_TRIALS) -> dict:
    """Export sweeps that ran to completion in an interrupted `sweep` run (artifacts/ray_results/<model>_fold<k>)
    to results/tuning/partial/. A sweep counts only if all n_trials trials terminated. These are not used by
    `evaluate`, which needs a finished sweep for every fold."""
    from ray import tune
    storage = storage or (C.ARTIFACTS / "ray_results")
    sweeps, skipped = [], []
    for fi in range(C.N_FOLDS):
        for name in MODEL_ORDER:
            path = storage / f"{name}_fold{fi}"
            if not path.exists():
                continue
            grid = tune.Tuner.restore(str(path.resolve()), trainable=_trainable).get_results()
            done = [r for r in grid if r.metrics and "best_val_nll" in r.metrics]
            if len(grid) < n_trials or len(done) < n_trials or any(r.error for r in grid):
                skipped.append({"model": name, "fold": fi, "trials_finished": len(done)})
                continue
            s = summarize_grid(grid, name, MAX_EPOCHS, TRIAL_PATIENCE)
            s["fold"] = fi
            sweeps.append(s)
    out = {"partial": True,
           "note": "Interrupted run: only the sweeps listed here finished. Not a complete nested sweep and not "
                   "used for any reported metric. wall_seconds is first trial start to last trial report.",
           "settings": {"n_trials": n_trials, "max_epochs": MAX_EPOCHS, "grace_epochs": GRACE_EPOCHS,
                        "reduction_factor": REDUCTION, "trial_patience": TRIAL_PATIENCE},
           "unfinished_sweeps": skipped, "sweeps": sweeps}
    write_sweeps(out, TUNING / "partial")
    return out


def write_sweeps(out: dict, where=None) -> None:
    """One file per sweep in <where>/sweeps/, then the combined tables over every sweep file present, so
    folds or models swept in separate runs (`--folds 0`, then `--folds 1` ...) add up instead of overwriting."""
    where = where or TUNING
    (where / "sweeps").mkdir(parents=True, exist_ok=True)
    for sw in out["sweeps"]:
        (where / "sweeps" / f"{sw['model']}_fold{sw['fold']}.json").write_text(json.dumps(sw, indent=1))
    out = dict(out, sweeps=sorted((json.loads(f.read_text()) for f in (where / "sweeps").glob("*_fold*.json")),
                                  key=lambda x: (x["fold"], MODEL_ORDER.index(x["model"]))))
    for name in MODEL_ORDER:
        sw = [s for s in out["sweeps"] if s["model"] == name]
        if not sw:
            continue
        pd.DataFrame([{"fold": s["fold"], **t} for s in sw for t in s["trials"]]).to_csv(where / f"trials_{name}.csv", index=False)
        (where / f"trials_{name}.json").write_text(json.dumps([{"fold": s["fold"], "trials": s["trials"]} for s in sw], indent=1))
    best = {name: {str(s["fold"]): {"config": s["best_config"], "val_nll": s["best_val_nll"]}
                   for s in out["sweeps"] if s["model"] == name} for name in MODEL_ORDER}
    (where / "best_configs.json").write_text(json.dumps(best, indent=1))
    summary = {k: v for k, v in out.items() if k != "sweeps"}
    summary["sweeps"] = [{k: v for k, v in s.items() if k != "trials"} for s in out["sweeps"]]
    (where / "sweeps.json").write_text(json.dumps(summary, indent=1))


def evaluate_tuned(tls, seeds=C.SEEDS) -> dict:
    """Retrain each fold's best config with the repo's training recipe (60 epochs max, patience 6, 3 seeds)
    on the fold's 42 training participants, early-stop on its 6 validation participants, predict its 12
    test participants, and score everything against the stored original predictions on the same targets."""
    from .baselines import NAMES as BASELINES
    from .evaluate import LABELS, flat, load, method_probs, table
    from .experiment import _subset, fold_split, folds, log
    from .metrics import paired_diff
    from .tokenize import N_TOKENS
    from .train import DEVICE, fit, predict

    best_path = TUNING / "best_configs.json"
    if not best_path.exists():
        raise SystemExit(f"{best_path} not found: run `python -m bf.tune sweep` (all folds) first")
    best = json.loads(best_path.read_text())
    missing = [f"{m} fold {fi}" for m in MODEL_ORDER for fi in range(C.N_FOLDS) if str(fi) not in best.get(m, {})]
    if missing:
        raise SystemExit(f"no tuned config for {', '.join(missing)}: finish the sweep for every fold first")
    orig = load("cross_user")
    users = sorted(tls)
    fs = folds(users)
    probs, info = {}, []
    ys = []
    t_all = time.time()
    for fi in range(len(fs)):
        train_users, val_users, test_users = fold_split(users, fi, fs)
        w_tr, w_va = make_windows(tls, train_users), make_windows(tls, val_users)
        w_all = make_windows(tls, users)
        w_te = _subset(w_all, np.isin(np.array(users)[w_all.user], test_users))
        ys.append(w_te.y)
        for name in MODEL_ORDER:
            cfg = best[name][str(fi)]["config"]
            for seed in seeds:
                t0 = time.time()
                model, inf = fit(name, w_tr, w_va, seed, lr=cfg["lr"], bs=cfg["batch_size"],
                                 weight_decay=cfg["weight_decay"], model=build_model(name, cfg))
                probs.setdefault(f"{name}_tuned_s{seed}", []).append(predict(model, w_te).astype(np.float32))
                info.append({"fold": fi, "model": name, "seed": seed, "epochs_run": inf["epochs_run"],
                             "best_val_nll": inf["best_val_nll"], "params": n_params(model),
                             "seconds": round(time.time() - t0, 1)})
                log(f"[tune-eval] fold {fi} {name} s{seed}: {inf['epochs_run']} epochs, val nll {inf['best_val_nll']:.4f}")
    y = np.concatenate(ys)
    if not np.array_equal(y, orig["y"]):
        raise RuntimeError("retrained test targets do not line up with artifacts/preds_cross_user.npz")
    d = dict(orig)
    d.update({f"p_{k}": np.concatenate(v) for k, v in probs.items()})
    methods = [*BASELINES, *MODEL_ORDER, *(f"{m}_tuned" for m in MODEL_ORDER)]
    rows, n, nu = table(d, methods)
    keep, yf, grp, _ = flat(d)
    P = lambda m: [p.reshape(-1, N_TOKENS)[keep] for p in method_probs(d, m)]
    best_nll_base = min(BASELINES, key=lambda b: rows[b]["nll"]["mean"])
    diffs = {}
    for m in MODEL_ORDER:
        t = f"{m}_tuned"
        diffs[t] = {f"{k}_vs_original": paired_diff(P(t), P(m), yf[keep], grp[keep], k) for k in ("top1", "top3", "nll")}
        diffs[t]["top3_vs_persistence"] = paired_diff(P(t), P("persistence"), yf[keep], grp[keep], "top3")
        diffs[t][f"nll_vs_{best_nll_base}"] = paired_diff(P(t), P(best_nll_base), yf[keep], grp[keep], "nll")
    res = {"n_targets": n, "n_users": nu, "best_baseline_nll": best_nll_base, "table": rows, "diffs": diffs,
           "train_info": info, "wall_seconds": round(time.time() - t_all, 1),
           "device": str(DEVICE)}
    TUNING.mkdir(parents=True, exist_ok=True)
    (TUNING / "cross_user_tuned.json").write_text(json.dumps(res, indent=1))
    lines = [f"**Unseen users (5-fold cross-user CV), original vs after Ray Tune** ({n:,} target slots, {nu} users; "
             "mean over 3 seeds, 95% user-bootstrap CI)", "",
             "| Method | Top-1 acc | Top-3 acc | Macro-F1 | NLL (nats) |", "|---|---|---|---|---|"]
    for m in methods:
        label = LABELS.get(m) or f"{LABELS[m.removesuffix('_tuned')]}, after Ray Tune"
        lines.append(f"| {label} | " + " | ".join(
            f"{rows[m][k]['mean']:.3f} [{rows[m][k]['lo']:.3f}, {rows[m][k]['hi']:.3f}]"
            for k in ("top1", "top3", "macro_f1", "nll")) + " |")
    lines += ["", "| Tuned minus original | Top-1 | Top-3 | NLL |", "|---|---|---|---|"]
    for m in MODEL_ORDER:
        dd = diffs[f"{m}_tuned"]
        lines.append(f"| {LABELS[m]} | " + " | ".join(
            f"{dd[f'{k}_vs_original']['diff']:+.3f} [{dd[f'{k}_vs_original']['lo']:+.3f}, {dd[f'{k}_vs_original']['hi']:+.3f}]"
            for k in ("top1", "top3", "nll")) + " |")
    (TUNING / "cross_user_tuned.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def main(argv=None):
    global CPUS_PER_TRIAL, GPU_PER_TRIAL, MAX_EPOCHS
    ap = argparse.ArgumentParser(prog="python -m bf.tune")
    ap.add_argument("steps", nargs="*", default=["sweep", "evaluate"], choices=["sweep", "evaluate", "collect"],
                    help="sweep: Ray Tune sweeps; evaluate: retrain best configs and score them; "
                         "collect: export the finished sweeps of an interrupted run to results/tuning/partial")
    ap.add_argument("--trials", type=int, default=N_TRIALS, help="trials per model per fold (default %(default)s)")
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)), help="outer folds to sweep")
    ap.add_argument("--models", nargs="*", default=list(MODEL_ORDER), choices=list(MODEL_ORDER))
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="epoch cap per trial (default %(default)s)")
    ap.add_argument("--cpus-per-trial", type=int, default=CPUS_PER_TRIAL,
                    help="Ray CPUs per trial; concurrency = available CPUs / this (default %(default)s)")
    ap.add_argument("--gpus-per-trial", type=float, default=GPU_PER_TRIAL,
                    help="GPU share per trial, only used when CUDA is available (default %(default)s)")
    a = ap.parse_args(argv)
    CPUS_PER_TRIAL, GPU_PER_TRIAL, MAX_EPOCHS = a.cpus_per_trial, a.gpus_per_trial, a.max_epochs
    if "collect" in a.steps:
        out = collect_finished(n_trials=a.trials)
        print(f"exported {len(out['sweeps'])} finished sweeps; unfinished: {out['unfinished_sweeps']}")
    if "sweep" in a.steps or "evaluate" in a.steps:
        tls = load_timelines(pd.read_csv(C.ARTIFACTS / "tokens.csv.gz"))
    if "sweep" in a.steps:
        if set(a.folds) != set(range(C.N_FOLDS)) and "evaluate" in a.steps:
            raise SystemExit("evaluate needs every fold swept; run `sweep --folds ...` and `evaluate` separately")
        sweep_all(tls, a.folds, a.models, a.trials)
    if "evaluate" in a.steps:
        evaluate_tuned(tls)


if __name__ == "__main__":
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    sys.exit(main())
