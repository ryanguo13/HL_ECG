"""Synthetic P controls, independent dual predictions and whole nested replay."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from policies.seed_v0 import training
from scripts.next_hl import decide, occupancy_fit as pf


def _codes(rng, n):
    def block(width, scale=1.):
        a = rng.normal(size=(n, width))
        a *= scale / np.linalg.norm(a, axis=1, keepdims=True)
        a[::8] = 0.
        return a

    a = block(24, np.sqrt(.5))
    b, whole = block(384, np.sqrt(.5)), block(408)
    return dict(P=np.column_stack((a, b)), Pwhole=whole, Pshift=block(408), Pmix=block(384),
                Pmass=a, Pscatter=b, PfullS=whole[:, 24:], Pecho=block(384),
                Pwide=np.column_stack((np.repeat(a / 4, 16, axis=1), b)), Pzero=np.empty((n, 0)))


def _dual_scores(x, y, z, train, valid):
    """Scale by the registered penalties, then solve in training-row space."""
    result = np.empty((6, valid.sum(), 5))
    for c in range(5):
        stronger = c in (2, 4)
        stop = 639 if stronger else 351
        keep = np.flatnonzero(np.ptp(z[train, :stop], axis=0))
        a = (x - x[train].mean(0)) / np.sqrt(10 if stronger else 1)
        b = (z[:, keep] - z[train][:, keep].mean(0)) * (.1 / z[train][:, keep].std(0))
        prior = y[train, c].mean()
        for j, (lam, mult) in enumerate(pf.GRID):
            u = np.column_stack((a, b / np.sqrt(mult)))
            kernel = u[train] @ u[train].T
            dual = np.linalg.solve(kernel + lam * np.eye(len(kernel)), y[train, c] - prior)
            result[j, :, c] = (u[valid] @ u[train].T) @ dual + prior
    return result


@pytest.fixture
def sample(tmp_path, monkeypatch):
    rng = np.random.default_rng(209)
    fold = np.repeat(np.arange(5), 8)
    y = np.tile(np.column_stack([rng.permutation(8) % 2 for _ in range(5)]), (5, 1))
    t = rng.normal(0, .2, (len(y), 8))
    t[:, :5] += y
    t[:, -1] = .3
    z = np.zeros((len(y), 639))
    z[:, [0, 20, 350, 351, 494, 638]] = rng.normal(size=(len(y), 6))
    z[:, 8] = .7
    codes = _codes(rng, len(y))
    pf._check_codes(codes, len(y))
    monkeypatch.setattr(pf, "_features", lambda held, assignment: (t, codes))
    monkeypatch.setattr(pf, "_inputs", lambda: (y, fold, z))
    monkeypatch.setattr(pf, "AUDIT", tmp_path / "audit")
    monkeypatch.setattr(pf.nested, "GRID", tmp_path / "grid")
    monkeypatch.setattr(pf.nested, "OOF", tmp_path / "oof")
    monkeypatch.setattr(decide, "OOF", tmp_path / "oof")
    monkeypatch.setattr(pf.nested, "package", lambda: nullcontext(SimpleNamespace(training=training)))
    monkeypatch.setattr(pf, "threadpool_limits", lambda n: threadpool_limits(1))
    with threadpool_limits(1):
        yield y, fold, z, t, codes


def _references(held, sample):
    y, fold, z, t, codes = sample
    train = ~np.isin(fold, held)
    for ref, arm in (("K", "Pzero"), ("Oenergy", "Pmix")):
        x = np.column_stack((t, codes[arm]))
        scores = {f"v{i}": _dual_scores(x, y, z, train, fold == i) for i in held}
        pf.observe.save(pf.nested.GRID / ref / (pf.observe.token(held) + ".npz"), **scores)


@pytest.mark.parametrize("key,col", [("Pmass", 1), ("Pscatter", 9), ("PfullS", 72),
                                     ("Pwide", 15), ("Pwide", 384)])
def test_reject_block_rescaling_or_reordering(key, col):
    codes = _codes(np.random.default_rng(42), 3)
    codes[key] = codes[key].copy()
    codes[key][1, col] += .01
    with pytest.raises(ValueError, match=key):
        pf._check_codes(codes, 3)


def test_invalid_code_set_width_and_finiteness():
    codes = _codes(np.random.default_rng(50), 6)
    with pytest.raises(ValueError, match="unexpected"):
        pf._check_codes({**codes, "Pother": codes["P"]}, 6)
    with pytest.raises(ValueError, match="Pzero"):
        pf._check_codes({**codes, "Pzero": np.zeros((6, 1))}, 6)
    codes["Pmix"][1, 0] = np.nan
    with pytest.raises(ValueError, match="Pmix"):
        pf._check_codes(codes, 6)


def test_partition_isolation_and_controls_cover_second_inner_holdout(sample, monkeypatch):
    y, fold, z, t, codes = sample
    held = (1, 4)
    train = ~np.isin(fold, held)
    _references(held, sample)
    calls = []
    solve = pf.coherence_fit._solve

    def recorded(x, target, extra):
        arm = pf.NAMES[len(calls)]
        calls.append(arm)
        np.testing.assert_array_equal(x, np.column_stack((t[train], codes[arm][train])))
        np.testing.assert_array_equal(target, y[train])
        np.testing.assert_array_equal(extra, z[train])
        return solve(x, target, extra)

    monkeypatch.setattr(pf.coherence_fit, "_solve", recorded)
    pf._partition(held, y, fold, z)
    assert tuple(calls) == pf.NAMES
    grids = pf._load(held, np.flatnonzero(train))
    assert max(pf._controls(held, grids, t.shape[1]).values()) < 2e-10
    for arm, label in (("Pmix", "Pmix_vs_Oenergy"), ("Pzero", "Pzero_vs_K"), ("Pwide", "Pwide_vs_P")):
        arr = grids[arm]["v4"]
        arr[-1, 2, 4] += .0001
        with pytest.raises(ValueError, match=label):
            pf._controls(held, grids, t.shape[1])
        arr[-1, 2, 4] -= .0001
    # Sum-preserving corruption should not pass just because the fitted scores agree.
    w = grids["Pwide"]["coef"]
    w[0, t.shape[1]:t.shape[1] + 2, 2] += [.01, -.01]
    with pytest.raises(ValueError, match="individual coefficients"):
        pf._controls(held, grids, t.shape[1])
    w[0, t.shape[1]:t.shape[1] + 2, 2] -= [.01, -.01]
    w[1, -1, 4] += .01
    with pytest.raises(ValueError, match="folded coefficients"):
        pf._controls(held, grids, t.shape[1])
    w[1, -1, 4] -= .01
    grids["Pwide"]["bias"][1, 4] += .01
    with pytest.raises(ValueError, match="Pwide bias"):
        pf._controls(held, grids, t.shape[1])
    with pytest.raises(ValueError, match="partition"):
        pf._load(held, np.flatnonzero(~train))


def test_end_to_end_all_partitions_independent_reference_and_replay(sample, monkeypatch):
    y, fold, z, t, codes = sample
    for held in pf.observe.PARTS:
        _references(held, sample)
    pf.fit()
    rows = {name: [dict(fold=i, **decide.prediction(name, i)[2]) for i in pf.FOLDS]
            for name in pf.NAMES}
    rows = json.loads(json.dumps(rows))
    monkeypatch.setattr(pf.coherence_fit, "_solve", lambda *args: pytest.fail("refit in replay"))
    result = pf.replay(rows)
    assert result["outer_heads"] == 50 and result["training_partitions_checked"] == 15
    assert result["arms"] == 10 and result["held_out_records"] == len(y)
    assert set(result["max_abs_error"]) == {"ridge", "mean", "probability", "scores"}
    assert set(result["all_grid_max_abs_error"]) == {
        "Pzero_vs_K", "Pmix_vs_Oenergy", "Pwide_vs_P", "Pwide_coef_vs_P", "Pwide_bias_vs_P"}
    assert max(*result["max_abs_error"].values(), *result["all_grid_max_abs_error"].values()) < 2e-10
    x = np.column_stack((t, codes["P"]))
    with np.load(pf.nested.GRID / "P" / "3.npz", allow_pickle=False) as saved:
        expected = _dual_scores(x, y, z, fold != 3, fold == 3)
        np.testing.assert_allclose(saved["v3"], expected, rtol=0, atol=2e-12)
        assert not saved["coef"][:, x.shape[1] + 351:, (0, 1, 3)].any()
    with pytest.raises(ValueError, match="ten"):
        pf.replay({"P": rows["P"]})
    for path, key, reason, held in (
            (pf.nested.GRID / "Pecho" / "02.npz", "v2", "grid scores", (0, 2)),
            (pf.nested.OOF / "P" / "0.npz", "slope", "slope", (0,))):
        with np.load(path, allow_pickle=False) as saved:
            changed = dict(saved)
        changed[key].flat[-1] += .1
        pf.observe.save(path, **changed)
        with pytest.raises(ValueError, match=reason):
            pf._partition(held, y, fold, z, rows)
