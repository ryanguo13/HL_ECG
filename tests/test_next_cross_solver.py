"""All AC heads versus independently formed primal systems. Synthetic rows only."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import cross_check, cross_solver as ac


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    with threadpool_limits(1):
        yield


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(2461)
    n = 63
    t, f, z, h = (np.full((n, k), .3) for k in (1895, 408, 408, 639))
    for x, indices in ((t, [0, 624, 1894]), (f, [0, 407]), (z, [0, 407]), (h, [0, 350, 351, 638])):
        x[:, indices] = rng.normal(size=(n, len(indices))) * np.geomspace(.003, 6., len(indices))
    y = rng.integers(2, size=(n, 5))
    d0 = np.zeros((n, 384))
    d0[:, [0, 15, 383]] = rng.normal(size=(n, 3))
    d = d0 - d0.reshape(n, 24, 16).mean(2).repeat(16, axis=1)
    blocks = {}
    for k in ("AC", "ACshift", "ACabs", "ACrms"):
        c = np.full((n, 576), .01)
        c[:, [0, 1, 575]] = rng.normal(size=(n, 3))
        blocks[k] = np.column_stack((d, c))
    c = blocks["AC"][:, 384:]
    blocks.update(ACraw=np.column_stack((d0, c)), ACdiag=d, ACcross=c, ACoff=d[:, :0])
    for a in (t, f, z, h, y, *blocks.values()):
        a.flags.writeable = False
    args = t, f, z, h, y, blocks
    return args, ac.solve(*args)


def test_all_arms_outputs_and_grid_against_direct_solve(fitted):
    (t, f, z, h, y, blocks), heads = fitted
    assert tuple(heads) == tuple(cross_check.WIDTHS)
    for name, block in blocks.items():
        matrix = np.column_stack((t, f, z, block, h))
        w, b = heads[name]
        assert w.shape == (6, matrix.shape[1], 5) and b.shape == (6, 5)
        for j in range(5):
            allowed = np.ptp(matrix, axis=0) > 0
            if j == 1:
                allowed[2303:2711] = False
            else:
                allowed[2711:-639] = False
            if j not in (2, 4):
                allowed[-288:] = False
            assert not w[:, ~allowed, j].any()
            x = matrix[:, allowed]
            center = x.mean(0)
            irel = np.flatnonzero(allowed) >= matrix.shape[1] - 639
            scale = np.where(irel, .1/x.std(0), 1.)
            x = (x-center)*scale
            for g, (lam, mult) in enumerate(ac.GRID):
                penalty = lam*np.where(irel, mult, 10 if j in (2, 4) else 1)
                direct = np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ (y[:, j]-y[:, j].mean()))
                np.testing.assert_allclose(w[g, allowed, j], scale*direct, rtol=0, atol=2e-10)
                assert b[g, j] == pytest.approx(y[:, j].mean()-center @ (scale*direct), abs=2e-10)


def test_replay_checks_free_forbidden_constant_and_intercept(fitted):
    args, heads = fitted
    errors = cross_check.verify(*args, heads)
    assert errors["mean"] < 1e-12 and errors["ridge"] < 1e-9
    w, b = heads["AC"]
    for row, col in ((2303, 1), (2711, 0), (-1, 3), (1800, 2), (2711+100, 1)):
        bad = w.copy()
        bad[-1, row, col] += 1e-18
        with pytest.raises(ValueError, match="forbidden"):
            cross_check.verify(*args, dict(heads, AC=(bad, b)))
    matrix = np.column_stack((*args[:3], args[-1]["AC"], args[3]))
    for row, col in ((0, 3), (2303, 0), (2711, 1), (2711+384, 1), (-1, 4)):
        bad = w.copy()
        bad[-1, row, col] += .3
        offset = b - matrix.mean(0) @ (bad-w)
        with pytest.raises(ValueError, match="normal equation"):
            cross_check.verify(*args, dict(heads, AC=(bad, offset)))
    with pytest.raises(ValueError, match="mean"):
        cross_check.verify(*args, dict(heads, AC=(w, b+.01)))
    with pytest.raises(ValueError, match="Incomplete"):
        cross_check.verify(*args, {"AC": (w, b)})


def test_reject_unshared_columns_and_nonfinite_design(fitted):
    (*old, blocks), _ = fitted
    for k, j in (("ACdiag", 0), ("ACcross", 575), ("ACshift", 15), ("ACraw", 384)):
        changed = blocks[k].copy()
        changed[0, j] += .5
        with pytest.raises(ValueError, match="shared"):
            ac.solve(*old, {**blocks, k: changed})
    changed = blocks["ACraw"].copy()
    changed[0, 0] += .5
    with pytest.raises(ValueError, match="D0"):
        ac.solve(*old, dict(blocks, ACraw=changed))
    with pytest.raises(ValueError, match="shape"):
        ac.solve(*old, dict(blocks, ACoff=changed))
    with pytest.raises(ValueError, match="finite"):
        ac.solve(*old, dict(blocks, ACrms=changed*np.nan))


def test_entirely_constant_partition(fitted):
    (t, f, z, h, y, blocks), _ = fitted
    args = (np.zeros_like(t), np.zeros_like(f), np.zeros_like(z), np.zeros_like(h),
            y, {k: np.zeros_like(v) for k, v in blocks.items()})
    solved = ac.solve(*args)
    for w, b in solved.values():
        assert not w.any()
        np.testing.assert_allclose(b, np.tile(y.mean(0), (6, 1)), rtol=0, atol=1e-14)
    assert cross_check.verify(*args, solved)["ridge"] == 0.
