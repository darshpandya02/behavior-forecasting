import numpy as np

from bf import config as C
from bf.baselines import History, point_forecasts, raw_forecasts, to_probs
from bf.tokenize import MASK, MISSING, N_TOKENS
from bf.windows import IGNORE, make_windows, temporal_cut


def test_windows_do_not_leak_future(tls):
    w = make_windows(tls, sorted(tls))
    for i in range(0, len(w), 97):
        tl = tls[w.users[w.user[i]]]
        a = w.anchor[i]
        ctx = w.x[i, :C.CONTEXT]
        start = a - C.CONTEXT
        for j, v in enumerate(ctx):
            t = start + j
            assert v == (tl.tok[t] if t >= 0 else MISSING)
        assert (w.x[i, C.CONTEXT:] == MASK).all()
        for k in range(C.HORIZON):
            if w.y[i, k] != IGNORE:
                assert w.y[i, k] == tl.tok[a + k]


def test_time_features_align(tls):
    w = make_windows(tls, sorted(tls))
    tl = tls[w.users[w.user[5]]]
    a = w.anchor[5]
    assert w.sod[5, C.CONTEXT] == tl.sod[a]
    assert w.wd[5, C.CONTEXT] == tl.wd[a]


def test_target_range_restricts_targets(tls):
    cut = {u: temporal_cut(tls[u]) for u in tls}
    w = make_windows(tls, sorted(tls), target_range=lambda u: (cut[u], len(tls[u].tok)))
    for i in range(len(w)):
        u = w.users[w.user[i]]
        for k in range(C.HORIZON):
            if w.y[i, k] != IGNORE:
                assert w.anchor[i] + k >= cut[u]


def test_yesterday_and_persistence(tls):
    tl = tls["u0"]
    prior = np.full(N_TOKENS, 1 / N_TOKENS)
    h = History(tl, prior)
    t = 3 * C.SLOTS_PER_DAY + 10
    f = point_forecasts(h, t, t + 2, int(tl.sod[t + 2]))
    y = tl.tok[t + 2 - C.SLOTS_PER_DAY]
    assert f["yesterday"] == (y if y < N_TOKENS else -1)
    obs_before = np.flatnonzero(tl.observed[:t])
    assert f["persistence"] == tl.tok[obs_before[-1]]
    counts = np.bincount(tl.tok[:t][tl.observed[:t]], minlength=N_TOKENS)
    assert f["user_majority"] == counts.argmax()


def test_baseline_probs_are_distributions(tls):
    w = make_windows(tls, sorted(tls))
    prior = np.full(N_TOKENS, 1 / N_TOKENS)
    raw = raw_forecasts(tls, w, prior)
    for name in ("yesterday", "last_week", "persistence", "user_majority", "user_profile"):
        p = to_probs(raw, name, 0.3)
        assert np.allclose(p.sum(1), 1)
        keep = (w.y.reshape(-1) != IGNORE) & (raw[name] >= 0)
        assert (p[keep].argmax(1) == raw[name][keep]).all()   # eps <= 0.5 keeps the point forecast on top


def test_profile_baseline_learns_routine(tls):
    w = make_windows(tls, sorted(tls))
    raw = raw_forecasts(tls, w, np.full(N_TOKENS, 1 / N_TOKENS))
    y = w.y.reshape(-1)
    keep = y != IGNORE
    acc = (raw["user_profile"][keep] == y[keep]).mean()
    assert acc > 0.7          # routine has 10% noise
