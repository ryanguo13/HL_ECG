"""End-to-end AB partition checks use synthetic rows and temporary grids only."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import direction_fit as fit


def _synthetic(monkeypatch, tmp_path, held):
    rng = np.random.default_rng(2608)
    n = 40
    y, fold = rng.integers(2, size=(n, 5)), np.arange(n) % 5
    t, f, z, h = (np.zeros((n, k)) for k in (1895, 408, 408, 639))
    for a in (t, f, z, h):
        a[:, [0, -1]] = rng.normal(size=(n, 2))
    missing = np.arange(n) < 2
    f[missing], z[missing] = 0., 0.
    blocks = {name: rng.normal(size=(n, 408)) for name in fit.NAMES[:5]}
    for v in blocks.values():
        v[missing] = 0.
    d = blocks["AB"]
    blocks.update(ABq=d[:, :24], ABs=d[:, 24:], ABoff=d[:, :0])
    train = np.flatnonzero(~np.isin(fold, held))
    old = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    # Small independent oracle for ABoff and the unchanged non-MI outputs.
    matrix = np.column_stack((t, f, z, h))
    w, b = np.zeros((6, 3350, 5)), np.zeros((6, 5))
    for j in range(5):
        use = np.ptp(matrix[train], axis=0) > 0
        if j == 1:
            use[2303:2711] = False
        if j in (0, 1, 3):
            use[-288:] = False
        x = matrix[train][:, use]
        target = y[train, j]
        scaled = np.flatnonzero(use) >= 2711
        s = np.where(scaled, .1 / x.std(0), 1.)
        center = x.mean(0)
        x = (x - center) * s
        for g, (lam, mult) in enumerate(fit.GRID):
            diagonal = lam * np.where(scaled, mult, 10 if j in (2, 4) else 1)
            w[g, use, j] = s * np.linalg.solve(x.T @ x + np.diag(diagonal), x.T @ (target - target.mean()))
            b[g, j] = target.mean() - center @ w[g, use, j]

    def oracle(part, stamp):
        assert held == part and old == stamp
        pred = {i: {"AAmi0": fit._scores(matrix[fold == i], w, b)} for i in held}
        return {"AAmi0": (w, b)}, {}, {}, pred

    monkeypatch.setattr(fit, "AUDIT", tmp_path / "audit")
    monkeypatch.setattr(fit.nested, "GRID", tmp_path / "grid")
    monkeypatch.setattr(fit.aa, "_features", lambda *_: (t, f, z, missing))
    monkeypatch.setattr(fit.design, "load", lambda *_: blocks)
    monkeypatch.setattr(fit.aa, "_load", oracle)
    return (held, y, fold, h), blocks


@pytest.mark.parametrize("held", [(0,), (1, 3)])
def test_full_synthetic_partition_grid_replay_and_binding(monkeypatch, tmp_path, held):
    args, blocks = _synthetic(monkeypatch, tmp_path, held)
    called = []

    def outer(name, i, *_):
        called.append((name, i))
        return 0.

    monkeypatch.setattr(fit.aa, "_outer", outer)
    with threadpool_limits(1):
        with pytest.raises(FileNotFoundError):
            fit._partition(*args, replay=True)
        row = fit._partition(*args)
        assert row["train"] == 40 - 8*len(held) and row["missing"] == 2
        assert set(row["controls"]) == set(fit.SAME)
        assert max(row["controls"].values()) < 1e-10
        monkeypatch.setattr(fit.solver, "solve", lambda *_: pytest.fail("Unexpected refit"))
        fit._partition(*args)
        replay = fit._partition(*args, replay=True)
        assert set(replay["max_error"]) == {"mean", "ridge", "scores", "probability"}
        assert max(replay["max_error"].values()) < 1e-9
        assert called == ([(k, held[0]) for k in fit.NAMES] if len(held) == 1 else [])
        before = blocks["ABpool"][4, 43]
        blocks["ABpool"][4, 43] = before + .02
        with pytest.raises(ValueError, match="observations"):
            fit._partition(*args, replay=True)
        blocks["ABpool"][4, 43] = before
        path = fit.nested.GRID / "ABs" / (fit.observe.token(held) + ".npz")
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays[f"v{held[-1]}"][0, 0, 1] += 1e-6
        fit.observe.save(path, **arrays)
        with pytest.raises(ValueError, match="grid changed"):
            fit._partition(*args, replay=True)


def test_missing_and_control_guards(monkeypatch, tmp_path):
    (held, y, fold, h), blocks = _synthetic(monkeypatch, tmp_path, (0,))
    blocks["ABmean"][1, 0] = .1
    with pytest.raises(ValueError, match="fallback"):
        fit._partition(held, y, fold, h)
    preds = {k: np.zeros((6, 4, 5)) for k in fit.NAMES}
    ref = preds["ABoff"].copy()
    preds["AB"][:, :, 1] += 1.
    assert not any(fit._controls(preds, ref).values())
    preds["ABq"][5, -1, -1] += 1e-4
    with pytest.raises(ValueError, match="ABq"):
        fit._controls(preds, ref)
    with pytest.raises(ValueError, match="AAmi0"):
        fit._controls(preds, ref+1e-3)
