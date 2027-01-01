"""Synthetic AC grouped fit, nested selection, cache validation and replay."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import hadamard
from threadpoolctl import threadpool_limits

from policies.seed_v0 import training
from scripts.next_hl import cross, cross_fit as fit, cross_ledger


def _off(matrix, y):
    """Direct small primal systems for the historical ABoff numerical control."""
    w, b = np.zeros((6, 3350, 5)), np.zeros((6, 5))
    for j in range(5):
        use = np.ptp(matrix, axis=0) > 0
        if j == 1:
            use[2303:2711] = False
        if j not in (2, 4):
            use[-288:] = False
        x = matrix[:, use]
        center, prior = x.mean(0), y[:, j].mean()
        irel = np.flatnonzero(use) >= 2711
        scale = np.where(irel, .1 / x.std(0), 1.)
        x = (x - center) * scale
        for g, (lam, mult) in enumerate(fit.GRID):
            penalty = lam * np.where(irel, mult, 10 if j in (2, 4) else 1)
            w[g, use, j] = scale * np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ (y[:, j] - prior))
            b[g, j] = prior - center @ w[g, use, j]
    return w, b


@pytest.fixture
def grouped(monkeypatch, tmp_path):
    rng = np.random.default_rng(2870)
    # Orthogonal binary targets in each group make all six grids tie on AUROC.
    y = np.repeat((hadamard(8)[:, 1:6] + 1) // 2, 5, axis=0)
    n = len(y)
    fold = np.arange(n, dtype=np.uint8) % 5
    missing = np.arange(n) < 26
    t, f, z, h = (np.zeros((n, k)) for k in (1895, 408, 408, 639))
    t[:, :5] = 2 * y - 1 + rng.normal(0, .01, y.shape)
    for a in (f, z, h):
        a[:, [0, -1]] = rng.normal(0, .1, (n, 2))
    f[missing], z[missing] = 0., 0.
    codes = np.zeros((n, fit.design.PACKED))
    for j in (0, 383, 384, 959, 960, 1536, 2687):
        codes[~missing, j] = rng.uniform(0, .1, (~missing).sum())
    blocks = fit.design._arms(codes)
    history = fit.ab.design._arms(np.zeros((5, n, 408)))
    history["ABpool"][:, 24:] = codes[:, :384]
    matrix = np.column_stack((t, f, z, h))

    def reference(held, stamp):
        ids = np.flatnonzero(~np.isin(fold, held))
        old = fit._digest(ids, y, fold, t, f, z, h, np.asarray(fit.GRID))
        assert stamp == fit.ab._signature(old, history, missing)
        w, b = _off(matrix[ids], y[ids])
        pred = {i: {"ABoff": np.stack([matrix[fold == i] @ u + v for u, v in zip(w, b, strict=True)])}
                for i in held}
        return {"ABoff": (w, b)}, pred

    monkeypatch.setattr(fit, "AUDIT", tmp_path / "audit")
    monkeypatch.setattr(fit.nested, "GRID", tmp_path / "grid")
    monkeypatch.setattr(fit.nested, "OOF", tmp_path / "oof")
    monkeypatch.setattr(fit.nested, "package", lambda: nullcontext(SimpleNamespace(training=training)))
    monkeypatch.setattr(fit.ab, "_inputs", lambda: (y, fold, h))
    monkeypatch.setattr(fit.direction, "locked", lambda: None)
    monkeypatch.setattr(fit.aa, "_features", lambda *_: (t, f, z, missing))
    monkeypatch.setattr(fit.ab.design, "load", lambda *_: history)
    monkeypatch.setattr(fit.ab, "_load", reference)
    monkeypatch.setattr(fit.design, "load", lambda *_: blocks)
    monkeypatch.setattr(fit, "threadpool_limits", lambda _: threadpool_limits(1))
    with threadpool_limits(1):
        yield SimpleNamespace(inputs=(y, fold, h), blocks=blocks, codes=codes, missing=missing, history=history)


def test_all_partitions_selection_calibration_and_ledger(grouped, monkeypatch):
    assert cross.NAMES == fit.NAMES == tuple(cross_ledger.WIDTHS)
    y, fold, h = grouped.inputs
    cross.main("fit")
    for name in fit.NAMES:
        for i in fit.FOLDS:
            with np.load(fit.nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
                assert data["coef"].shape == (3350 + cross_ledger.WIDTHS[name], 5)
                assert data["best"] == 5 and np.all(data["inner_auc"] == 1.)
                assert data["prob"].shape == (8, 5)

    monkeypatch.setattr(fit.solver, "solve", lambda *_: pytest.fail("Unexpected refit"))
    fit._partition((0, 4), *grouped.inputs)
    reports = {}
    monkeypatch.setattr(cross, "locked", lambda: None)
    monkeypatch.setattr(cross, "publish", reports.__setitem__)
    cross.main("replay")
    replay = reports["cross_replay"]
    assert replay["outer_heads"] == 40 and replay["held_out_records"] == len(y)
    assert replay["prediction_hashes_match"] and replay["selection_and_calibration_match"]
    assert replay["exact_zeros"] and replay["arms"] == 8
    rows = [{"fold": i, "n": int((fold == i).sum())} for i in fit.FOLDS]
    cross_ledger._partitions(replay, {"T": rows})

    path = fit.nested.OOF / "AC" / "0.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["prob"][0, 1] = .5
    fit.observe.save(path, **arrays)
    with pytest.raises(ValueError, match="probability"):
        fit._partition((0,), y, fold, h, replay=True)


def test_partial_grid_cannot_resume_replay_and_completed_grid_is_bound(grouped, monkeypatch):
    args = (1, 3), *grouped.inputs
    path = fit.nested.GRID / "AC" / "13.npz"
    fit.observe.save(path, coef=np.zeros(1))
    with pytest.raises(FileNotFoundError):
        fit._partition(*args, replay=True)
    fit._partition(*args)
    monkeypatch.setattr(fit.solver, "solve", lambda *_: pytest.fail("Unexpected refit"))
    grouped.blocks["ACrms"][28, -1] += .5  # A held-out row is bound too.
    with pytest.raises(ValueError, match="observations"):
        fit._partition(*args)
    grouped.blocks["ACrms"][28, -1] = grouped.codes[28, -1]
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["v3"][5, -1, 1] += .01
    fit.observe.save(path, **arrays)
    with pytest.raises(ValueError, match="grid changed"):
        fit._partition(*args, replay=True)


def test_signature_binds_each_packed_block_and_validates_fallback(grouped):
    missing = grouped.missing
    stamp = fit._signature("old", grouped.blocks, missing)
    for j in (0, 384, 960, 1536, 2112):
        codes = grouped.codes.copy()
        codes[-1, j] += .1
        assert stamp != fit._signature("old", fit.design._arms(codes), missing)
    with pytest.raises(ValueError, match="fallback"):
        fit._signature("old", grouped.blocks, missing.astype(int))
    grouped.blocks["ACabs"][0, -1] = .1
    with pytest.raises(ValueError, match="fallback"):
        fit._signature("old", grouped.blocks, missing)


def test_historical_diagonal_and_score_controls(grouped):
    grouped.history["ABpool"][-1, -1] += .01
    with pytest.raises(ValueError, match="ABpool"):
        fit._partition((1,), *grouped.inputs)
    assert not fit.AUDIT.exists()
    pred = {k: np.zeros((6, 8, 5)) for k in fit.NAMES}
    ref = pred["ACoff"].copy()
    pred["AC"][:, :, 1] = 1.
    assert not any(fit._controls(pred, ref).values())
    pred["ACcross"][5, -1, 4] = .01
    with pytest.raises(ValueError, match="ACcross"):
        fit._controls(pred, ref)
    with pytest.raises(ValueError, match="ABoff"):
        fit._controls(pred, ref + .01)
