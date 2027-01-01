"""Geometry of the saved AA bases on grouped-fit training rows. No target solves."""

import numpy as np
from scipy.linalg import eigvalsh, solve
from threadpoolctl import threadpool_limits

from . import enrichment, observe, subspace, subspace_fit as fit
from .c_cube import publish
from .order_ledger import _read
from .subspace_check import MI, RANKS, Z
from .subspace_solver import GRID


CELL = (10., 10.)
CUTS = {"AA": slice(-24, None), "AAhalf": slice(-12, None), "AAlow": slice(24)}
BLOCKS = dict(shape=slice(583), fisher=slice(583, 1351), bounded=slice(1351, 1895),
              F=slice(1895, 2303), H=slice(2303, 2654))


def _center(x):
    c = x.mean(0)
    fixed = np.ptp(x, axis=0) == 0
    c[fixed] = x[0, fixed]
    x -= c
    return fixed


def _design(t, f, h):
    x = np.column_stack((t, f, h[:, :351]))
    active = ~_center(x)[BLOCKS["H"]]
    last = x[:, BLOCKS["H"]]
    last[:, active] *= .1 / last[:, active].std(0)
    return x, np.repeat([10., 100.], [2303, 351])


def _moments(x, z, penalty):
    """Recompute the registered X smoother P, via cross-products only."""
    gram, cross = x.T @ x, x.T @ z
    gram.flat[::len(gram)+1] += penalty
    bridge = solve(gram, cross, assume_a="pos")
    b = z.T @ z
    a = cross.T @ bridge
    a = (a + a.T) / 2
    # P is not idempotent. This is Z' (I-P)^2 Z, not Z' (I-P) Z.
    residual = b - a - bridge.T @ (penalty[:, None] * bridge)
    return b, a, residual, cross, bridge


def _measure(b, a, residual, u, n):
    """Both original-unit and whitened shares are invariant to rotation within U."""
    g, k, m = (u.T @ mat @ u for mat in (b, a, residual))
    rho = eigvalsh(k, g)
    energy = np.trace(g)
    # Trace of the difference between joint and old training smoothers.
    extra_df = np.trace(solve(g - k + CELL[0] * np.eye(len(g)), m, assume_a="pos"))
    stats = dict(variance=energy / n, retained=energy / np.trace(b),
                 effective_rank=energy**2 / np.sum(g*g), shared=np.trace(k) / energy,
                 whitened=rho.mean(), rho_min=rho[0], rho_max=rho[-1],
                 residual_variance=np.trace(m) / n, extra_df=extra_df)
    return stats, rho


def _overlap(u, v, b):
    """Mean squared canonical correlation between equal-width projected blocks."""
    cross = u.T @ b @ v
    left = solve(u.T @ b @ u, cross, assume_a="pos")
    right = solve(v.T @ b @ v, cross.T, assume_a="pos")
    return np.trace(left @ right) / u.shape[1]


def _verify(bases, heads):
    if set(bases) != set(RANKS):
        raise ValueError("Incomplete AA bases")
    errors = []
    for name, width in RANKS.items():
        u = bases[name]
        if u.shape != (408, width):
            raise ValueError("Wrong AA basis width")
        w = heads[name][0][:, Z, MI].T
        errors.extend((np.linalg.norm(u.T @ u - np.eye(width)), np.linalg.norm(w - u @ (u.T @ w))))
    # Shift the occupancy and all corresponding axes, allowing a change of QR basis.
    shifted = bases["AA"][np.r_[12:24, :12, 216:408, 24:216]]
    perm = bases["AAperm"]
    errors.append(np.linalg.norm(shifted - perm @ (perm.T @ shifted)))
    if not np.max(errors) < 1e-7:
        raise ValueError("AA basis, MI coefficients or permutation changed")
    return float(np.max(errors))


def _partition(held, y, fold, h, registered):
    ids = observe.training_indices(fold, held)
    t, f, z, missing = fit._features(held, fold)
    signature = fit._digest(ids, y, fold, t, f, z, h, np.asarray(GRID))
    heads, bases, diag, _ = fit._load(held, signature)
    if (registered["held"] != list(held) or registered["train"] != len(ids)
            or registered["missing"] != int(missing.sum()) or registered["spectrum"] != diag):
        raise ValueError("AA replay and saved partition disagree")
    err = _verify(bases, heads)
    x, penalty = _design(t[ids], f[ids], h[ids])
    z = z[ids]
    _center(z)
    del t, f
    b, a, residual, cross, bridge = _moments(x, z, penalty)
    eig = eigvalsh(b)
    if not (diag["rank"] == len(b) and eig[0] > 1e-12 * eig[-1]):
        raise ValueError("Expected full numerical rank for the recorded Z")
    rho = eigvalsh(a, b)
    gaps = [rho[i] - rho[i-1] for i in (-12, -24, 24)]
    np.testing.assert_allclose([eig[0], eig[-1], rho[0], rho[-1], *gaps],
                               [diag[k] for k in ("b_min", "b_max", "rho_min", "rho_max")]
                               + [diag["gaps"][k] for k in ("top12", "top24", "low24")],
                               rtol=0, atol=1e-9)
    arms = {}
    for name, u in bases.items():
        stat, values = _measure(b, a, residual, u, len(ids))
        if name in CUTS:
            np.testing.assert_allclose(values, rho[CUTS[name]], rtol=0, atol=1e-9)
        # Signed block contributions to tr(U' A U) / tr(U' B U).
        energy = stat["variance"] * len(ids)
        for key, sl in BLOCKS.items():
            stat[key] = np.sum((cross[sl] @ u) * (bridge[sl] @ u)) / energy
        arms[name] = {k: round(float(v), 10) for k, v in stat.items()}
    u, v = bases["AA"], bases["AAperm"]
    return dict(held=list(held), train=len(ids), max_basis_error=err, arms=arms,
                coefficient_overlap=round(float(np.sum((u.T @ v)**2) / 24), 10),
                observation_overlap=round(float(_overlap(u, v, b)), 10))


def summarize(rows):
    if [tuple(row["held"]) for row in rows] != list(observe.PARTS):
        raise ValueError("Incomplete grouped-fit training partitions")
    for r in rows:
        if set(r["arms"]) != set(RANKS) or not 0 <= r["max_basis_error"] < 1e-7:
            raise ValueError("Invalid AA basis audit")
        for name, s in r["arms"].items():
            if not (0 < s["retained"] <= 1 and 1 <= s["effective_rank"] <= RANKS[name]
                    and 0 <= s["extra_df"] <= RANKS[name] and 0 <= s["rho_min"] <= s["rho_max"] <= 1
                    and all(s["rho_min"] <= s[k] <= s["rho_max"] for k in ("shared", "whitened"))
                    and 0 <= s["residual_variance"] <= s["variance"] * (1 - s["shared"]) + 2e-10
                    and abs(sum(s[k] for k in BLOCKS) - s["shared"]) < 4e-10):
                raise ValueError("Invalid projected energy or sharing")
    return {name: {k: round(float(np.mean([r["arms"][name][k] for r in rows])), 9)
                   for k in rows[0]["arms"][name]} for name in RANKS}


def audit():
    y, fold, h = fit.history._inputs()
    enrichment.locked()
    locked = subspace.locked()
    if any(tuple(r["chosen"]) != CELL for name in (*RANKS, "AAmi0") for r in locked[name]):
        raise ValueError("Expected the common selected AA grid point")
    rows = []
    for held, reg in zip(observe.PARTS, _read("subspace_replay")["partitions"], strict=True):
        rows.append(_partition(held, y, fold, h, reg))
        print("AA geometry", held, "verified", flush=True)
    return dict(grid=list(CELL), widths=RANKS, partitions=rows, means=summarize(rows))


if __name__ == "__main__":
    with threadpool_limits(2):
        publish("aa_geometry", audit())
