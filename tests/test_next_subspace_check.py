"""Synthetic AA verifier tests. No grouped data or production solver."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import subspace_check as check


def _synthetic():
    """Solve small dual systems in raw rows, independently of the verifier."""
    rng = np.random.default_rng(510)
    n = 13
    t, f = np.zeros((n, 1895)), np.zeros((n, 408))
    t[:, :3], f[:, :2] = rng.normal(size=(n, 3)), rng.normal(size=(n, 2))
    t[:, 1] += 2.3
    f[:, 0] -= .4
    z = rng.normal(.1, .15, (n, 408))
    h = np.full((n, 639), .3)
    h[:, [0, 350, 351, 638]] = rng.normal(size=(n, 4)) * [4., .2, 7., .05] + [.2, 9., 0., 1.]
    y = rng.integers(0, 2, (n, 5))
    u = np.linalg.qr(rng.normal(size=(408, 48)), mode="reduced")[0]
    top = u[:, :24]
    perm = np.vstack((np.roll(top[:24], 12, axis=0), np.roll(top[24:], 12*16, axis=0)))
    bases = dict(AA=top, AAlow=u[:, 24:], AAhalf=top[:, :12], AAperm=perm)
    heads = {}
    for name in ("AA", "AAlow", "AAperm", "AAopen", "AAmi0", "AAhalf", "AAall", "AAoff"):
        w = np.zeros((6, 3350, 5))
        b = np.zeros((6, 5))
        for j in range(5):
            if name == "AAoff" or j == 1 and name == "AAmi0":
                basis = np.empty((408, 0))
            elif name == "AAall":
                basis = top
            elif j == 1 and name in bases:
                basis = bases[name]
            else:
                basis = None
            projected = z if basis is None else z @ basis
            extra = np.array([0, 350, 351, 638] if j in (2, 4) else [0, 350])
            scale = .1 / h[:, extra].std(0)
            x = np.column_stack((t[:, :3], f[:, :2], projected, h[:, extra] * scale))
            centered = x - x.mean(0)
            target = y[:, j] - y[:, j].mean()
            cut = 5 + projected.shape[1]
            for i, (lam, m) in enumerate(check.GRID):
                penalty = np.full(x.shape[1], float(lam * m))
                penalty[:cut] = lam * (10 if j in (2, 4) else 1)
                a = centered / np.sqrt(penalty)
                dual = np.linalg.solve(np.eye(n) + a @ a.T, target)
                v = a.T @ dual / np.sqrt(penalty)
                b[i, j] = y[:, j].mean() - x.mean(0) @ v
                w[i, :3, j] = v[:3]
                w[i, 1895:1897, j] = v[3:5]
                w[i, 2303:2711, j] = v[5:cut] if basis is None else basis @ v[5:cut]
                w[i, 2711 + extra, j] = v[cut:] * scale
        heads[name] = (w, b)
    return t, f, z, h, y, heads, bases


@pytest.fixture(scope="module")
def problem():
    with threadpool_limits(1):
        yield _synthetic()


def _copy(problem, name):
    *rows, heads, bases = problem
    return (*rows, {**heads, name: tuple(a.copy() for a in heads[name])}, bases)


def test_dual_solutions_pass_in_rotated_bases_without_mutation(problem):
    t, f, z, h, y, heads, bases = problem
    before = [x.copy() for x in (t, f, z, h, y, *bases.values())]
    rng = np.random.default_rng(612)
    rotated = {k: u @ np.linalg.qr(rng.normal(size=(u.shape[1],) * 2))[0] for k, u in bases.items()}
    for basis in (bases, rotated):
        errors = check.verify(t, f, z, h, y, dict(reversed(list(heads.items()))), basis)
        assert json.loads(json.dumps(errors, allow_nan=False)) == errors
        assert set(errors) == {"ridge", "mean", "subspace"}
        assert all(type(v) is float and 0 <= v < 1e-10 for v in errors.values())
    for old, new in zip(before, (t, f, z, h, y, *bases.values()), strict=True):
        np.testing.assert_array_equal(old, new)
    # The discarded directions genuinely carry a nonzero normal residual.
    w, b = (a[0] for a in heads["AA"])
    score = np.column_stack((t, f, z, h)) @ w[:, 1] + b[1]
    residual = z.T @ (score - y[:, 1]) + w[2303:2711, 1]
    assert np.linalg.norm(residual) > .1
    assert np.linalg.norm(bases["AA"].T @ residual) < 1e-10


@pytest.mark.parametrize("name,column,j", [
    ("AAmi0", 2303, 1), ("AAoff", 2710, 4), ("AA", 2711 + 351, 0),
    ("AAopen", 2711 + 638, 1), ("AAall", 2711 + 351, 3), ("AAperm", 2711 + 1, 2)])
def test_forbidden_and_constant_zeros_are_exact(problem, name, column, j):
    data = _copy(problem, name)
    data[-2][name][0][5, column, j] = 1e-30
    with pytest.raises(ValueError, match="forbidden"):
        check.verify(*data)


@pytest.mark.parametrize("name,j", [
    ("AA", 1), ("AAlow", 1), ("AAhalf", 1), ("AAperm", 1), ("AAall", 0), ("AAall", 4)])
def test_membership_is_checked_on_each_restricted_output(problem, name, j):
    data = _copy(problem, name)
    data[-2][name][0][4, 2500, j] += .01
    with pytest.raises(ValueError, match="subspace"):
        check.verify(*data)


@pytest.mark.parametrize("name,j,column", [
    ("AAoff", 1, 0), ("AAopen", 2, 1895), ("AAmi0", 0, 2303), ("AAopen", 1, 2710),
    ("AAlow", 4, 2711 + 638), ("AAhalf", 1, 2711 + 350), ("AAall", 3, 2711)])
def test_stationarity_in_each_block_after_bias_repair(problem, name, j, column):
    data = _copy(problem, name)
    w, b = data[-2][name]
    w[3, column, j] += .001
    b[3, j] -= .001 * np.column_stack(data[:4])[:, column].mean()
    with pytest.raises(ValueError, match="ridge"):
        check.verify(*data)


def test_projected_equation_bias_and_basis_fail_separately(problem):
    *rows, heads, bases = _copy(problem, "AA")
    w, b = heads["AA"]
    b[1, 1] += 1e-9
    with pytest.raises(ValueError, match="mean"):
        check.verify(*rows, heads, bases)
    b[1, 1] -= 1e-9
    delta = .002 * bases["AA"][:, 0]
    w[1, 2303:2711, 1] += delta
    b[1, 1] -= rows[2].mean(0) @ delta
    with pytest.raises(ValueError, match="ridge"):
        check.verify(*rows, heads, bases)
    with pytest.raises(ValueError, match="orthogonality"):
        check.verify(*rows, heads, {**bases, "AA": bases["AA"] * 1.01})


def test_reject_incomplete_or_nonfinite_inputs(problem):
    t, f, z, h, y, heads, bases = _copy(problem, "AAoff")
    for args in ((t[:, :-1], f, z, h, y, heads, bases), (t, f, z, h, y, {}, bases),
                 (t, f, z, h, y, heads, {}), (t, f, z, h, y, heads, {**bases, "AAhalf": bases["AA"]})):
        with pytest.raises(ValueError):
            check.verify(*args)
    heads["AAoff"][1][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        check.verify(t, f, z, h, y, heads, bases)
