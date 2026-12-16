import json
import os

import numpy as np
import pytest
import torch

from bf import config as C
from bf import tune as T
from bf.experiment import fold_split, folds
from bf.models import MODELS, n_params
from bf.train import pick_device

from conftest import synthetic_timeline

USERS = [f"user{i:02d}" for i in range(60)]


def test_tuning_never_sees_test_participants():
    fs = folds(USERS)
    assert sorted(u for f in fs for u in f) == USERS          # every participant is a test user exactly once
    for fi in range(C.N_FOLDS):
        train, val, test = fold_split(USERS, fi, fs)
        assert len(test) == 12 and len(val) == 6 and len(train) == 42
        assert not set(train + val) & set(test)
        assert sorted(train + val + test) == USERS
        T.check_no_leak(train + val, test)
    with pytest.raises(ValueError):
        T.check_no_leak(["user00", "user01"], ["user01"])


def test_sweep_data_built_from_non_test_participants_only():
    tls = {u: synthetic_timeline(u, days=3, seed=i) for i, u in enumerate(USERS)}
    for fi in range(C.N_FOLDS):
        w_tr, w_va, test = T.sweep_data(tls, fi)
        seen = {w_tr.users[i] for i in np.unique(w_tr.user)} | {w_va.users[i] for i in np.unique(w_va.user)}
        assert seen and not seen & set(test)
        assert not (set(w_tr.users) | set(w_va.users)) & set(test)


def test_original_configs_rebuild_the_hand_picked_models():
    for name in MODELS:
        assert n_params(T.build_model(name, T.ORIGINAL[name])) == n_params(MODELS[name]())


def test_resources_ask_for_a_gpu_share_only_with_cuda():
    assert T.trial_resources(cuda=True) == {"cpu": T.CPUS_PER_TRIAL, "gpu": T.GPU_PER_TRIAL}
    assert T.trial_resources(cuda=False)["gpu"] == 0


def test_device_override(monkeypatch):
    monkeypatch.setenv("BF_DEVICE", "cpu")
    assert pick_device() == torch.device("cpu")
    monkeypatch.delenv("BF_DEVICE")
    expected = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    assert pick_device().type == expected


@pytest.fixture(scope="module")
def ray_local():
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    import ray
    ray.init(num_cpus=2 * T.CPUS_PER_TRIAL, include_dashboard=False, log_to_driver=False, configure_logging=False)
    yield
    ray.shutdown()


@pytest.mark.parametrize("name", list(MODELS))
def test_two_trial_sweep_on_synthetic_data(ray_local, tmp_path, name):
    tls = {f"u{i}": synthetic_timeline(f"u{i}", seed=i) for i in range(4)}
    w_tr, w_va = T.make_windows(tls, ["u0", "u1", "u2"]), T.make_windows(tls, ["u3"])
    s = T.run_sweep(name, w_tr, w_va, n_trials=2, max_epochs=2, grace=1, storage=tmp_path)
    assert s["n_trials"] == 2 and s["n_errors"] == 0
    assert set(s["best_config"]) == set(T.search_space(name))
    assert np.isfinite(s["best_val_nll"])
    assert s["best_val_nll"] == min(t["best_val_nll"] for t in s["trials"])
    assert all(1 <= t["epochs"] <= 2 for t in s["trials"])
    T.build_model(name, s["best_config"])                     # the winning config builds


def test_sweeps_from_separate_runs_add_up(tmp_path):
    def sweep(model, fold, nll):
        cfg = dict(T.ORIGINAL[model])
        return {"model": model, "fold": fold, "best_config": cfg, "best_val_nll": nll,
                "trials": [{"trial": "t0", **cfg, "best_val_nll": nll, "epochs": 3, "stopped_by": "asha"}]}
    T.write_sweeps({"sweeps": [sweep("tcn", 0, 1.9)]}, tmp_path)
    T.write_sweeps({"sweeps": [sweep("tcn", 1, 2.0), sweep("lstm", 1, 2.1)]}, tmp_path)
    best = json.loads((tmp_path / "best_configs.json").read_text())
    assert set(best["tcn"]) == {"0", "1"} and set(best["lstm"]) == {"1"}
    assert len(json.loads((tmp_path / "sweeps.json").read_text())["sweeps"]) == 3


def test_evaluate_refuses_incomplete_sweeps(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "TUNING", tmp_path)
    with pytest.raises(SystemExit):
        T.evaluate_tuned({})
    (tmp_path / "best_configs.json").write_text(json.dumps({"transformer": {"0": {"config": {}}}}))
    with pytest.raises(SystemExit, match="no tuned config"):
        T.evaluate_tuned({})


def test_evaluate_tuned_end_to_end_on_synthetic_users(tmp_path, monkeypatch):
    """Original CV run + retraining from best configs + scoring, with every fit cut to one epoch."""
    import bf.experiment as E
    import bf.train as TR
    real_fit = TR.fit
    one_epoch = lambda *a, **k: real_fit(*a, **{**k, "epochs": 1})
    monkeypatch.setattr(TR, "fit", one_epoch)
    monkeypatch.setattr(E, "fit", one_epoch)
    monkeypatch.setattr(C, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(T, "TUNING", tmp_path / "tuning")
    tls = {u: synthetic_timeline(u, days=2, seed=i) for i, u in enumerate(USERS)}
    E.run_cross_user(tls, seeds=(0,), mc=0)
    best = {m: {str(fi): {"config": T.ORIGINAL[m], "val_nll": 0.0} for fi in range(C.N_FOLDS)} for m in MODELS}
    (tmp_path / "tuning").mkdir()
    (tmp_path / "tuning" / "best_configs.json").write_text(json.dumps(best))
    res = T.evaluate_tuned(tls, seeds=(0,))
    assert res["n_users"] == 60
    for m in MODELS:
        assert f"{m}_tuned" in res["table"] and "nll_vs_original" in res["diffs"][f"{m}_tuned"]
    assert (tmp_path / "tuning" / "cross_user_tuned.md").exists()
