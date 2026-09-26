import numpy as np
import torch

from bf import config as C
from bf.anomaly import eligible_days, inject
from bf.metrics import ece, point_metrics
from bf.models import MODELS
from bf.tokenize import N_TOKENS
from bf.train import fit, predict
from bf.windows import make_windows


def test_model_shapes_and_mc_dropout(tls):
    w = make_windows(tls, ["u0"])
    for name, cls in MODELS.items():
        torch.manual_seed(0)
        m = cls()
        p = predict(m, w)
        assert p.shape == (len(w), C.HORIZON, N_TOKENS)
        assert np.allclose(p.sum(-1), 1, atol=1e-4)
        mean, samples = predict(m, w, mc=4)
        assert samples.shape[0] == 4
        assert samples.std(0).mean() > 0          # dropout is active at test time
        again = predict(m, w)
        assert np.allclose(p, again, atol=1e-5)   # and deterministic mode is restored afterwards


def test_mc_dropout_is_seeded(tls):
    w = make_windows(tls, ["u0"])
    m = MODELS["transformer"]()
    a, _ = predict(m, w, mc=3, seed=1)
    b, _ = predict(m, w, mc=3, seed=1)
    assert np.allclose(a, b)


def test_transformer_learns_synthetic_routine(tls):
    tr = make_windows(tls, ["u0", "u1", "u2"])
    te = make_windows(tls, ["u3"])
    m, _ = fit("transformer", tr, te, seed=0, epochs=8)
    p = predict(m, te)
    y = te.y.reshape(-1)
    keep = y >= 0
    acc = (p.reshape(-1, N_TOKENS)[keep].argmax(1) == y[keep]).mean()
    assert acc > 0.6


def test_metrics():
    y = np.array([0, 1, 2, 2])
    p = np.eye(3)[[0, 1, 2, 1]] * 0.9 + 0.1 / 3
    m = point_metrics(p, y)
    assert m["top1"] == 0.75 and m["top3"] == 1.0
    e, tab = ece(np.array([0.9, 0.9, 0.2, 0.2]), np.array([1, 0, 0, 0.0]), bins=10)
    assert abs(e - (0.5 * 0.4 + 0.5 * 0.2)) < 1e-9
    assert sum(r["n"] for r in tab) == 4


def test_injection_keeps_missingness(tls):
    rng = np.random.default_rng(0)
    tl = tls["u0"]
    d = [x for x in eligible_days(tl) if tl.wd[tl.day == x][0] < 5][0]
    for kind in ("weekend_swap", "time_shift", "other_user"):
        out = inject(tl, d, kind, rng, tls, "u0")
        assert out is not None
        new, changed = out
        assert (new.observed == tl.observed).all()
        assert (new.tok[tl.day != d] == tl.tok[tl.day != d]).all()
        assert 0 <= changed <= 1
