"""Independent direct primal solves and validation of the registered AB grid."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import direction_check as check, direction_solver as ab


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    with threadpool_limits(1):
        yield


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(2402)
    n = 51
    t, f, z, h = (np.full((n, k), .3) for k in (1895, 408, 408, 639))
    for x, indices in ((t, [0, 42, 1894]), (f, [2, 40, 407]), (z, [4, 20, 407]),
                       (h, [0, 19, 350, 351, 638])):
        x[:, indices] = rng.normal(size=(n, len(indices))) * np.geomspace(.01, 3., len(indices))
    y = rng.integers(2, size=(n, 5))
    blocks = {name: np.zeros((n, 408)) for name in ab.NAMES[:5]}
    for v in blocks.values():
        v[:, [0, 23, 24, 407]] = rng.normal(size=(n, 4))
    d = blocks["AB"]
    blocks.update(ABq=d[:, :24], ABs=d[:, 24:], ABoff=d[:, :0])
    arrays = t, f, z, h, y, blocks
    inputs = [t, f, z, h, y, *blocks.values()]
    before = [v.copy() for v in inputs]
    solved = ab.solve(*arrays)
    for u, v in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(u, v)
    return arrays, solved


def test_all_ab_arms_all_outputs_match_direct_system(fitted):
    (t, f, z, h, y, blocks), heads = fitted
    assert tuple(heads) == ("AB", "ABalt", "ABabs", "ABmean", "ABpool", "ABq", "ABs", "ABoff")
    for name, data in blocks.items():
        w, bias = heads[name]
        matrix = np.column_stack((t, f, z, data, h))
        assert w.shape == (6, matrix.shape[1], 5) and bias.shape == (6, 5)
        for j in range(5):
            keep = np.ptp(matrix, axis=0) > 0
            if j == 1:
                keep[2303:2711] = False
            else:
                keep[2711:-639] = False
            if j not in (2, 4):
                keep[-288:] = False
            assert not w[:, ~keep, j].any()
            raw = matrix[:, keep]
            x = raw - raw.mean(0)
            scaled = np.flatnonzero(keep) >= matrix.shape[1] - 639
            scale = np.where(scaled, .1 / x.std(0), 1.)
            x *= scale
            for g, (lam, mult) in enumerate(ab.GRID):
                d = lam * np.where(scaled, mult, 10 if j in (2, 4) else 1)
                direct = np.linalg.solve(x.T @ x + np.diag(d), x.T @ (y[:, j] - y[:, j].mean()))
                np.testing.assert_allclose(w[g, keep, j], direct * scale, atol=2e-10, rtol=0)
                expected = y[:, j].mean() - raw.mean(0) @ (direct * scale)
                assert bias[g, j] == pytest.approx(expected, abs=2e-10)


def test_independent_replay_catches_nonzero_forbidden_and_bad_free_weights(fitted):
    args, heads = fitted
    errors = check.verify(*args, heads)
    assert errors["ridge"] < 1e-9 and errors["mean"] < 1e-12
    w, b = heads["ABmean"]
    for coord, output in ((2307, 1), (2711, 3), (w.shape[1]-1, 0), (3, 1)):
        bad = w.copy()
        bad[-1, coord, output] += 1e-18
        with pytest.raises(ValueError, match="forbidden"):
            check.verify(*args, dict(heads, ABmean=(bad, b)))
    for coord, output in ((0, 0), (2711, 1), (w.shape[1]-1, 4)):
        bad = w.copy()
        bad[-1, coord, output] += .1
        raw = np.column_stack((*args[:3], args[-1]["ABmean"], args[3]))
        offset = b - raw.mean(0) @ (bad - w)
        with pytest.raises(ValueError, match="normal equation"):
            check.verify(*args, dict(heads, ABmean=(bad, offset)))
    with pytest.raises(ValueError, match="mean"):
        check.verify(*args, dict(heads, ABmean=(w, b+.1)))


def test_reject_wrong_deletion_shape_and_nonfinite_inputs(fitted):
    args, heads = fitted
    *base, blocks = args
    with pytest.raises(ValueError, match="deletion"):
        ab.solve(*base, dict(blocks, ABs=-blocks["ABs"]))
    with pytest.raises(ValueError, match="shape"):
        ab.solve(*base, dict(blocks, ABoff=blocks["AB"]))
    with pytest.raises(ValueError, match="finite"):
        ab.solve(*base, dict(blocks, ABabs=blocks["ABabs"]+np.nan))
    with pytest.raises(ValueError, match="Incomplete"):
        check.verify(*args, {"AB": heads["AB"]})
