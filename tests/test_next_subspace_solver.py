"""Synthetic AA checks against separate SVD and direct ridge implementations."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import subspace_solver as aa


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    with threadpool_limits(1):
        yield


@pytest.fixture(scope="module")
def fitted():
    # Many constants in the official layout allow small independent primal solves.
    rng = np.random.default_rng(625)
    n = 84
    t, f, h = (np.full((n, width), .37) for width in (1895, 408, 639))
    t[:, :61] = rng.normal(size=(n, 61))
    f[:, :9] = rng.normal(size=(n, 9))
    h[:, [0, 22, 350, 351, 550, 638]] = rng.normal(size=(n, 6)) * np.geomspace(.03, 2., 6)
    z = rng.normal(size=(n, 408)) * .1
    y = rng.integers(2, size=(n, 5))
    data = (t, f, z, h, y)
    original = [a.copy() for a in data]
    solved = aa.solve(*data)
    for before, after in zip(original, data, strict=True):
        np.testing.assert_array_equal(before, after)
    return data, solved


def _visible(data, output):
    t, f, _, h, _ = data
    old = np.column_stack((t, f))
    idx = np.flatnonzero(np.ptp(old, axis=0))
    visible = np.flatnonzero(np.ptp(h, axis=0))
    if output not in (2, 4):
        visible = visible[visible < 351]
    scale = .1 / h[:, visible].std(0)
    return old[:, idx], idx, h[:, visible] * scale, visible, scale


def test_subspaces_match_direct_svd_and_reference_ridge(fitted):
    data, (_, bases, diag) = fitted
    assert set(bases) == {"AA", "AAlow", "AAperm", "AAhalf"}
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag
    z = data[2] - data[2].mean(0)
    old, _, h, _, _ = _visible(data, 1)
    x = np.column_stack((old, h))
    x -= x.mean(0)
    d = np.diag(np.repeat([10., 100.], [old.shape[1], h.shape[1]]))
    # SVD avoids the solver's Gram eigendecomposition and both Schur complements.
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    valid = s > 1e-6 * s.max()
    assert diag["rank"] == valid.sum() == len(z) - 1
    xz = x.T @ u[:, valid]
    eigen, directions = np.linalg.eigh(xz.T @ np.linalg.solve(x.T @ x + d, xz))
    directions = (vt[valid].T / s[valid]) @ directions
    np.testing.assert_allclose([diag["rho_min"], diag["rho_max"]], eigen[[0, -1]], atol=1e-12, rtol=0)
    for name, i in (("top12", -12), ("top24", -24), ("low24", 24)):
        assert diag["gaps"][name] == pytest.approx(eigen[i] - eigen[i - 1], abs=1e-12)
    for key, cols in (("AA", slice(-24, None)), ("AAhalf", slice(-12, None)), ("AAlow", slice(24))):
        expected = np.linalg.qr(directions[:, cols])[0]
        actual = bases[key]
        np.testing.assert_allclose(actual @ (actual.T @ expected), expected, atol=1e-10, rtol=0)
    for name, basis in bases.items():
        k = 12 if name == "AAhalf" else 24
        np.testing.assert_allclose(basis.T @ basis, np.eye(k), atol=1e-12, rtol=0)
    perm = np.vstack((bases["AA"][12:24], bases["AA"][:12], bases["AA"][216:], bases["AA"][24:216]))
    np.testing.assert_array_equal(bases["AAperm"], perm)
    assert diag["max_residual"] < 1e-10 and diag["max_orthogonality_error"] < 1e-10


def test_every_arm_grid_and_output_matches_direct_ridge(fitted):
    data, (heads, bases, _) = fitted
    t, f, z, h, y = data
    assert tuple(heads) == aa.NAMES and len(aa.GRID) == 6
    for j in range(5):
        old, idx, extra, visible, scale = _visible(data, j)
        # Use the registered arm definitions without the solver's routing function.
        full, off = np.eye(408), np.empty((408, 0))
        modes = dict.fromkeys(aa.NAMES, full)
        modes.update(AAall=bases["AA"], AAoff=off)
        if j == 1:
            modes.update(**bases, AAmi0=off)
        for name, u in modes.items():
            w, b = heads[name]
            assert w.shape == (6, 3350, 5) and b.shape == (6, 5)
            design = np.column_stack((old, z @ u, extra))
            centered = design - design.mean(0)
            gram = centered.T @ centered
            rhs = centered.T @ (y[:, j] - y[:, j].mean())
            end = old.shape[1] + u.shape[1]
            for g, (lam, mult) in enumerate(aa.GRID):
                penalties = np.repeat([lam * (10 if j in (2, 4) else 1), lam * mult], [end, len(visible)])
                direct = np.linalg.solve(gram + np.diag(penalties), rhs)
                raw = np.zeros(3350)
                raw[idx] = direct[:len(idx)]
                raw[2303:2711] = u @ direct[len(idx):end]
                raw[2711 + visible] = scale * direct[end:]
                intercept = y[:, j].mean() - design.mean(0) @ direct
                np.testing.assert_allclose(w[g, :, j], raw, atol=2e-10, rtol=0)
                np.testing.assert_allclose(b[g, j], intercept, atol=2e-10, rtol=0)
            assert not w[:, 2711:, j][:, np.ptp(h, axis=0) == 0].any()
            if j not in (2, 4):
                assert not w[:, 3062:, j].any()
            if not u.shape[1]:
                assert not w[:, 2303:2711, j].any()
    matrix = np.column_stack((t, f, z, h))
    for w, b in heads.values():
        scores = (matrix @ w).mean(1) + b
        np.testing.assert_allclose(scores, np.tile(y.mean(0), (6, 1)), atol=2e-12, rtol=0)


def test_rotation_preserves_original_penalty(fitted):
    _, (_, bases, _) = fitted
    rng = np.random.default_rng(920)
    x, rhs = rng.normal(size=(46, 408)), rng.normal(size=(408, 5))
    u = bases["AA"]
    rotation = np.linalg.qr(rng.normal(size=(24, 24)))[0]
    a = aa._restricted(x.T @ x, rhs, 10., u)
    b = aa._restricted(x.T @ x, rhs, 10., u @ rotation)
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


def test_rank_threshold_and_each_ambiguous_cut_abort():
    b = np.diag(np.r_[np.ones(47), 1e-12, np.zeros(360)])
    with pytest.raises(ValueError, match="rank 47"):
        aa._spaces(b * .5, b)
    for i in (-12, -24, 24):
        rho = np.linspace(.01, .99, 408)
        rho[i] = rho[i - 1] + 1e-11
        with pytest.raises(ValueError, match="spectral cut"):
            aa._spaces(np.diag(rho), np.eye(408))


def test_reject_changed_layout_and_nonfinite_training_rows():
    args = [np.zeros((2, n)) for n in (1895, 408, 408, 639, 5)]
    with pytest.raises(ValueError, match="aligned"):
        aa.solve(*args[:-1], args[-1][:1])
    args[2][1, 407] = np.nan
    with pytest.raises(ValueError, match="finite"):
        aa.solve(*args)
