"""Synthetic checks only. All grid files live in pytest's temporary directory."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.next_hl import morphology_fit as mf


def _data():
    rng = np.random.default_rng(315)
    fold = np.repeat(np.arange(5), 6)
    x = rng.normal(size=(len(fold), mf.D))
    x[:, mf.mb.PARENT] *= np.linspace(.05, 3., 272)
    x[:, mf.mb.ODD] = np.tanh(x[:, mf.mb.PARENT])
    x[:, 1623:] = x[:, mf.mb.ODD] ** 2
    z = rng.normal(size=(len(fold), 639))
    z[:, 0] = 1.
    y = rng.integers(2, size=(len(fold), 5))
    return x, y, fold, z


def _dual(x, y, z, option, c):
    """An independent sample-space ridge solution in the specified coordinates."""
    mask, base = mf.constraint.specification("K")
    lam, mult = option
    use = mask[:, c] & (np.ptp(z, axis=0) > 0)
    rows = np.column_stack((x, z[:, use]))
    scale = np.r_[np.full(x.shape[1], 1 / np.sqrt(lam * base[c])),
                  .1 / z[:, use].std(0) / np.sqrt(lam * mult)]
    design = (rows - rows.mean(0)) * scale
    alpha = np.linalg.solve(np.eye(len(y)) + design @ design.T, y - y.mean())
    w = (design.T @ alpha) * scale
    full = np.zeros(x.shape[1] + z.shape[1])
    full[np.r_[np.ones(x.shape[1], bool), use]] = w
    return full, y.mean() - rows.mean(0) @ w


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(mf.nested, "GRID", tmp_path / "grid")
    monkeypatch.setattr(mf.nested, "OOF", tmp_path / "oof")
    monkeypatch.setattr(mf, "AUDIT", tmp_path / "audit")
    x, y, fold, z = _data()
    monkeypatch.setattr(mf.nested, "t_matrix", lambda held, f: x)
    return x, y, fold, z


def test_reduced_primal_matches_dual_and_outer_replay(synthetic, monkeypatch):
    x, y, fold, z = synthetic
    i = 2
    train = fold != i
    monkeypatch.setattr(mf, "GRID", [(10., 10.)])
    bases = mf._bases(x[train])
    with threadpool_limits(2):
        heads = mf._solve(x[train], y[train], z[train], bases)
    mf._check_heads(heads, bases)
    test = np.column_stack((x[~train], z[~train]))
    slope, offset, auc = np.linspace(.5, 2., 5), np.arange(5.) / 10, np.array([.8])
    monkeypatch.setattr(mf.nested, "choose", lambda *args: (0, slope, offset, auc))
    row = dict(fold=i, chosen=list(mf.GRID[0]))
    for name, (weights, biases) in heads.items():
        basis = bases[name]
        w, b = weights[0], biases[0]
        for c in range(5):
            a = basis.transform(x[train]) if c == mf.H else x[train]
            coef, intercept = _dual(a, y[train, c], z[train], mf.GRID[0], c)
            if c == mf.H:
                coef = np.r_[basis.expand(coef[:basis.width, None])[:, 0], coef[basis.width:]]
            np.testing.assert_allclose(w[:, c], coef, rtol=0, atol=2e-12)
            assert b[c] == pytest.approx(intercept, abs=2e-12)
        scores = mf._scores(test, weights, biases)
        data = dict(best=np.array(0), scores=scores[0], coef=w, bias=b, slope=slope, offset=offset,
                    inner_auc=auc, prob=expit(scores[0] * slope + offset))
        path = mf.nested.OOF / name / "2.npz"
        mf.observe.save(path, **data)
        args = (name, i, row, fold, y, x[train], y[train], z[train], basis, heads[name], {"v2": scores})
        assert max(mf._outer(*args).values()) < 1e-9
        mf.observe.save(path, **(data | {"prob": np.zeros_like(data["prob"])}))
        with pytest.raises(ValueError, match="probability"):
            mf._outer(*args)


def _fake_paths(x, y, z, bases):
    """Exercise every storage and grading path without repeated large solves."""
    rng = np.random.default_rng(52)
    mask, _ = mf.constraint.specification("K")
    w = rng.normal(size=(len(mf.GRID), mf.D + z.shape[1], 5))
    w[:, mf.D:][:, ~mask] = 0.
    b = rng.normal(size=(len(mf.GRID), 5))
    heads = {}
    for name, basis in bases.items():
        a = w.copy()
        a[:, :mf.D, mf.H] = basis.expand(basis.reduce(a[:, :mf.D, mf.H].T)).T
        heads[name] = a, b.copy()
    return heads


def test_all_inner_cells_training_only_and_replay_detects_drift(synthetic, monkeypatch):
    x, y, fold, z = synthetic
    held = (1, 3)
    train = mf.observe.training_indices(fold, held)
    bases = mf._bases(x[train])
    expected = _fake_paths(x[train], y[train], z[train], bases)

    def solve(a, target, extra, selected):
        np.testing.assert_array_equal(a, x[train])
        np.testing.assert_array_equal(target, y[train])
        np.testing.assert_array_equal(extra, z[train])
        np.testing.assert_array_equal(selected["M"].rho, bases["M"].rho)
        return _fake_paths(a, target, extra, selected)

    monkeypatch.setattr(mf, "_solve", solve)
    # Held-out observations are unrelated probes. Calling fit_basis on them would fail.
    x[fold == 1, -1] += .4
    ref = {f"v{i}": mf._scores(np.column_stack((x, z))[fold == i], *expected["Mopen"])
           for i in held}
    path = mf.nested.GRID / "K/13.npz"
    mf.observe.save(path, **ref)
    mf._partition(held, y, fold, z)
    for name in mf.NAMES:
        with np.load(mf.nested.GRID / name / "13.npz", allow_pickle=False) as f:
            assert set(f.files) == {"v1", "v3"}
            assert f["v1"].shape == (6, 6, 5)
    errors, controls = mf._replay_partition(held, y, fold, z, {})
    assert max(*errors.values(), *controls.values()) < mf.ATOL
    ref["v3"][-1, 0, -1] += .01
    mf.observe.save(path, **ref)
    with pytest.raises(ValueError, match="Mopen vs K"):
        mf._replay_partition(held, y, fold, z, {})
    with np.load(mf.AUDIT / "13.npz", allow_pickle=False) as f:
        altered = dict(f)
    altered["rho"][0] += .01
    mf.observe.save(mf.AUDIT / "13.npz", **altered)
    with pytest.raises(ValueError, match="selection"):
        mf._load(held, bases, train)


@pytest.mark.parametrize("name,column,target,error", [
    ("M", "parent", 4, "equality"), ("Mshift", "parent", 4, "equality"),
    ("Mdrop", "odd", 4, "Dropped"), ("Mlow", "parent", 3, "sharing"),
    ("Mpruned", "qr", 1, "forbidden"),
])
def test_constraints_checked_even_on_last_unselected_cell(name, column, target, error):
    x, y, _, z = _data()
    bases = mf._bases(x)
    heads = _fake_paths(x, y, z, bases)
    mf._check_heads(heads, bases)
    idx = bases[name].selected[0]
    row = {"parent": mf.mb.PARENT[idx], "odd": mf.mb.ODD[idx], "qr": -1}[column]
    heads[name][0][-1, row, target] += .001
    with pytest.raises(ValueError, match=error):
        mf._check_heads(heads, bases)


def test_fit_schedule_without_joint_or_real_data(monkeypatch):
    calls, finalized = [], []
    monkeypatch.setattr(mf, "_inputs", lambda: (None, None, None))
    monkeypatch.setattr(mf, "_partition", lambda held, *args: calls.append(held))
    monkeypatch.setattr(mf.nested, "finalize", lambda name, i, fold, y: finalized.append((name, i)))
    mf.fit()
    assert tuple(calls) == mf.observe.PARTS and len(calls) == 15
    assert finalized == [(k, i) for k in mf.NAMES for i in mf.FOLDS]
    with pytest.raises(ValueError, match="six"):
        mf.replay({})
