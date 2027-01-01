"""Independent dual solves and an end-to-end seven-arm synthetic replay."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest

from policies.seed_v0 import training
from scripts.next_hl import coherence_fit as cf, decide


def _dual(x, target, z, option):
    """Independent output-by-output ridge, including original-scale code columns."""
    lam, mult = option
    coef = np.zeros((x.shape[1] + 639, 5))
    for c in range(5):
        stop = 639 if c in (2, 4) else 351
        use = np.flatnonzero(np.ptp(z[:, :stop], axis=0))
        penalty = lam * (10. if c in (2, 4) else 1.)
        scales = np.r_[np.full(x.shape[1], 1 / np.sqrt(penalty)),
                       .1 / (z[:, use].std(0) * np.sqrt(lam * mult))]
        a = np.column_stack((x, z[:, use]))
        a = (a - a.mean(0)) * scales
        dual = np.linalg.solve(np.eye(len(a)) + a @ a.T, target[:, c] - target[:, c].mean())
        coef[np.r_[np.arange(x.shape[1]), x.shape[1] + use], c] = scales * (a.T @ dual)
    return coef, target.mean(0) - np.column_stack((x, z)).mean(0) @ coef


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    rng = np.random.default_rng(207)
    fold = np.repeat(np.arange(5), 8)
    y = np.tile(np.column_stack([rng.permutation(8) % 2 for _ in range(5)]), (5, 1))
    t = rng.normal(0, .05, size=(len(fold), 9))
    t[:, :5] += y
    t[:, -1] = .3
    z = np.zeros((len(fold), 639))
    z[:, [0, 8, 350, 351, 493, 500, 638]] = rng.normal(size=(len(fold), 7))
    z[:, 7] = .7
    codes = {}
    for name, width in zip(cf.NAMES, (6, 6, 6, 3, 3, 3, 0), strict=True):
        a = rng.normal(size=(len(fold), width))
        if width:
            a[:, -1] = 0.
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            a[::8] = 0.
        codes[name] = a
    monkeypatch.setattr(cf, "_features", lambda held, assignment: (t, codes))
    monkeypatch.setattr(cf, "_inputs", lambda: (y, fold, z))
    monkeypatch.setattr(cf, "AUDIT", tmp_path / "audit")
    monkeypatch.setattr(cf.nested, "GRID", tmp_path / "grid")
    monkeypatch.setattr(cf.nested, "OOF", tmp_path / "oof")
    monkeypatch.setattr(decide, "OOF", tmp_path / "oof")
    monkeypatch.setattr(cf.nested, "package", lambda: nullcontext(SimpleNamespace(training=training)))
    return y, fold, z, t, codes


def _reference(held, y, fold, z, t):
    train = ~np.isin(fold, held)
    path = [_dual(t[train], y[train], z[train], option) for option in cf.GRID]
    scores = {}
    for i in held:
        x = np.column_stack((t[fold == i], z[fold == i]))
        scores[f"v{i}"] = np.stack([x @ w + b for w, b in path])
    cf.observe.save(cf.nested.GRID / "K" / (cf.observe.token(held) + ".npz"), **scores)


def test_all_arms_preserve_original_code_scale_and_K_mask(synthetic):
    y, _, z, t, codes = synthetic
    for name in cf.NAMES:
        x = np.column_stack((t, codes[name]))
        w, b = cf._solve(x, y, z)
        cf._check_head(x, z, w, b)
        assert w.shape == (6, x.shape[1] + 639, 5)
        assert not w[:, x.shape[1] + 351:, (0, 1, 3)].any()
        for j, option in enumerate(cf.GRID):
            coef, bias = _dual(x, y, z, option)
            np.testing.assert_allclose(w[j], coef, rtol=0, atol=2e-12)
            np.testing.assert_allclose(b[j], bias, rtol=0, atol=2e-12)
        for idx in (t.shape[1] - 1, x.shape[1] + 7, x.shape[1] + 351):
            w[0, idx, 1] = 1e-16
            with pytest.raises(ValueError, match="forbidden"):
                cf._check_head(x, z, w, b)
            w[0, idx, 1] = 0.


def test_train_only_and_both_inner_grids_are_verified(synthetic, monkeypatch):
    y, fold, z, t, codes = synthetic
    held = (1, 3)
    train = ~np.isin(fold, held)
    _reference(held, y, fold, z, t)
    solve = cf._solve
    calls = []

    def check(x, target, extra):
        name = cf.NAMES[len(calls)]
        calls.append(name)
        np.testing.assert_array_equal(x, np.column_stack((t[train], codes[name][train])))
        np.testing.assert_array_equal(target, y[train])
        np.testing.assert_array_equal(extra, z[train])
        return solve(x, target, extra)

    monkeypatch.setattr(cf, "_solve", check)
    cf._partition(held, y, fold, z)
    assert tuple(calls) == cf.NAMES
    errors, control = cf._replay_partition(held, y, fold, z, {})
    assert max(control, *errors.values()) < 2e-10
    for name, reason in (("Ozero", "Ozero vs K"), ("Oskip", "grid scores")):
        path = cf.nested.GRID / name / "13.npz"
        with np.load(path, allow_pickle=False) as f:
            saved = dict(f)
        assert set(saved) == {"v1", "v3"}
        saved["v3"][2, 1, 0] += .005
        cf.observe.save(path, **saved)
        with pytest.raises(ValueError, match=reason):
            cf._replay_partition(held, y, fold, z, {})
        saved["v3"][2, 1, 0] -= .005
        cf.observe.save(path, **saved)
    cf.observe.save(cf.AUDIT / "13.npz", train_sha256=cf._stamp(np.flatnonzero(~train)))
    with pytest.raises(ValueError, match="partition"):
        cf._replay_partition(held, y, fold, z, {})


def test_nested_fit_replay_and_corrupt_calibration(synthetic):
    y, fold, z, t, _ = synthetic
    for held in cf.observe.PARTS:
        _reference(held, y, fold, z, t)
    cf.fit()
    rows = {name: [dict(fold=i, **decide.prediction(name, i)[2]) for i in cf.FOLDS]
            for name in cf.NAMES}
    rows = json.loads(json.dumps(rows))
    summary = cf.replay(rows)
    assert summary["outer_heads"] == 35 and summary["training_partitions_checked"] == 15
    assert summary["all_grid_max_abs_error"]["Ozero_vs_K"] < 2e-10
    assert set(summary["max_abs_error"]) == {"scores", "mean", "ridge", "probability"}
    assert max(summary["max_abs_error"].values()) < 2e-10
    with pytest.raises(ValueError, match="seven"):
        cf.replay({"O": rows["O"]})
    path = cf.nested.OOF / "O" / "0.npz"
    with np.load(path, allow_pickle=False) as f:
        saved = dict(f)
    saved["slope"][0] += .5
    cf.observe.save(path, **saved)
    with pytest.raises(ValueError, match="slope"):
        cf._replay_partition((0,), y, fold, z, rows)
