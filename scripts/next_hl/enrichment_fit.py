"""Fit-only V grids. Share the T elimination inside a training partition, never across folds."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from . import coherence_fit, constraint, masked_ridge, nested, observe, occupancy, repolarization
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores, _stamp

NAMES = ("V", "Vshift", "Vraw", "Vcat", "Vdup", "Vfull", "VnoR", "VnoD")
WIDTHS = (816, 816, 816, 816, 816, 408, 792, 432)
GRID = constraint.GRID
AUDIT = PRIVATE / "enrichment_heads"


def _inputs():
    from . import enrichment_design as design

    if (tuple(design.NAMES) != NAMES or tuple(map(design.width, NAMES)) != WIDTHS
            or any(nested.options(k) != GRID for k in NAMES)
            or GRID != [(a, b) for a in (1., 10., 100.) for b in (1., 10.)]):
        raise ValueError("Changed V design or grid")
    z = constraint.audited_inputs(False)
    occupancy.locked()
    y, fold = observe.index()
    if z.shape != (len(y), 639) or not np.isfinite(z).all():
        raise ValueError("Invalid Irel block")
    return y, fold, z


def _basis(codes, n):
    """Lay out F, J, shifted J, raw J and the two Vcat blocks once."""
    if set(codes) != set(NAMES):
        raise ValueError("Incomplete V design")
    for name, width in zip(NAMES, WIDTHS, strict=True):
        x = codes[name]
        if x.shape != (n, width) or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError("Invalid V observations for " + name)
    blocks = np.column_stack((codes["V"], codes["Vshift"][:, 408:],
                              codes["Vraw"][:, 408:], codes["Vcat"]))
    f = np.arange(408)
    layout = dict(V=np.arange(816), Vshift=np.r_[f, 816:1224], Vraw=np.r_[f, 1224:1632],
                  Vcat=np.arange(1632, 2448), Vdup=np.r_[f, f], Vfull=f,
                  VnoR=np.r_[f, 432:816], VnoD=np.arange(432))
    for name, columns in layout.items():
        if not np.array_equal(blocks[:, columns], codes[name]):
            raise ValueError("Changed common block or deletion scale in " + name)
    return blocks, layout


def _center(a):
    mean = a.mean(0)
    fixed = np.ptp(a, axis=0) == 0
    mean[fixed] = a[0, fixed]
    return a - mean, mean


def _solve(t, y, z, blocks, layout):
    """Eliminate T at each actual base penalty. Only Irel is scaled to training SD 0.1."""
    t, y, z = masked_ridge._inputs(t, y, z)
    mask, base = constraint.specification("K")
    active = np.ptp(z, axis=0) > 0
    systems = masked_ridge._requests({"K": mask}, np.asarray(GRID), None, {"K": base}, active, 5)
    u, mean = _center(t)
    d, q = t.shape[1], blocks.shape[1]
    v, mu = _center(np.column_stack((blocks, z)))
    scale = np.zeros(z.shape[1])
    scale[active] = .1 / v[:, q:][:, active].std(0)
    v[:, q:] *= scale
    prior = y.mean(0)
    target = y - prior
    gram, rhs = u.T @ u, u.T @ target
    cross, small, right = u.T @ v, v.T @ v, v.T @ target
    del u, v
    heads = {k: np.zeros((len(GRID), d + len(cols) + len(scale), 5)) for k, cols in layout.items()}
    for penalty, requests in systems.items():
        factor = masked_ridge._factor(gram, penalty)
        old = cho_solve(factor, rhs, check_finite=False)
        bridge = cho_solve(factor, cross, check_finite=False)
        schur, residual = small - cross.T @ bridge, right - cross.T @ old
        for name, cols in layout.items():
            width = len(cols)
            for allowed, diagonal, tasks in requests.values():
                # Only this arm's columns and visible Irel columns enter its system.
                # Repeated Vdup indices give two free copies with separate penalties.
                ids = np.r_[cols, q + allowed]
                outputs = sorted({j for _, _, j in tasks})
                part = masked_ridge._factor(schur[np.ix_(ids, ids)], np.r_[np.full(width, penalty), diagonal])
                new = cho_solve(part, residual[np.ix_(ids, outputs)], check_finite=False)
                original = old[:, outputs] - bridge[:, ids] @ new
                for _, g, j in tasks:
                    col = outputs.index(j)
                    w = heads[name][g, :, j]
                    w[:d] = original[:, col]
                    w[d:d + width] = new[:width, col]
                    w[d + width + allowed] = scale[allowed] * new[width:, col]
    return {name: (w, prior - np.r_[mean, mu[layout[name]], mu[q:]] @ w)
            for name, w in heads.items()}


def _control(held, grid):
    path = nested.GRID / "Pwhole" / (observe.token(held) + ".npz")
    with np.load(path, allow_pickle=False) as reference:
        return max(_error(grid[f"v{i}"], reference[f"v{i}"], "Vfull vs Pwhole") for i in held)


def _digest(*arrays):
    h = sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(memoryview(a).cast("B"))
    return np.array(h.hexdigest())


def _save(held, ids, stamp, grids):
    """Save a completion marker last. An interruption before it leaves a rebuildable partition."""
    token = observe.token(held) + ".npz"
    audit = dict(train_sha256=_stamp(ids), inputs_sha256=stamp)
    for name, grid in grids.items():
        audit[name + "_sha256"] = _digest(*(grid[k] for k in sorted(grid)))
        saved = grid.copy()
        if len(held) == 2:
            for key in ("coef", "bias"):
                audit[name + "_" + key] = saved.pop(key)
        observe.save(nested.GRID / name / token, **saved)
    observe.save(AUDIT / token, **audit)


def _load(held, ids, stamp):
    token = observe.token(held) + ".npz"
    grids = {}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        if (not np.array_equal(audit["train_sha256"], _stamp(ids))
                or not np.array_equal(audit["inputs_sha256"], stamp)):
            raise ValueError("Changed V training partition or design")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as saved:
                grid = {f"v{i}": saved[f"v{i}"] for i in held}
                for key in ("coef", "bias"):
                    grid[key] = saved[key] if len(held) == 1 else audit[name + "_" + key]
            if not np.array_equal(audit[name + "_sha256"], _digest(*(grid[k] for k in sorted(grid)))):
                raise ValueError("Changed V grid or head for " + name)
            grids[name] = grid
    return grids


def _partition(held, y, fold, z, rows=None):
    from . import enrichment_design as design

    ids = observe.training_indices(fold, held)
    t = nested.t_matrix(held, fold)
    if t.shape != (len(y), 1895) or t.dtype != np.float64 or not np.isfinite(t).all():
        raise ValueError("Invalid T matrix")
    blocks, layout = _basis(design.load(held, fold), len(y))
    stamp = _digest(fold, y, t, z, blocks, np.asarray(GRID), *layout.values())
    base, target, extra = t[ids], y[ids], z[ids]
    checking = rows is not None
    cached = (AUDIT / (observe.token(held) + ".npz")).exists()
    if checking or cached:
        grids = _load(held, ids, stamp)
    else:
        with runtime_guard():
            heads = _solve(base, target, extra, blocks[ids], layout)
        grids = {name: dict(coef=w, bias=b) for name, (w, b) in heads.items()}
    errors = dict(ridge=0., mean=0., scores=0., probability=0.)
    for name, cols in layout.items():
        grid = grids[name]
        w, b = grid["coef"], grid["bias"]
        x = np.column_stack((base, blocks[np.ix_(ids, cols)]))
        coherence_fit._check_head(x, extra, w, b)
        for i in held:
            key, valid = f"v{i}", np.flatnonzero(fold == i)
            matrix = np.column_stack((t[valid], blocks[np.ix_(valid, cols)], z[valid]))
            if checking or cached:
                actual = np.stack([matrix @ a + c for a, c in zip(w, b, strict=True)])
                errors["scores"] = max(errors["scores"], _error(actual, grid[key], "V grid scores"))
                if checking and len(held) == 1:
                    checks = coherence_fit._outer(name, i, rows[name][i], fold, y, x, target,
                                                  extra, w, b, grid[key])
                    for field, value in checks.items():
                        errors[field] = max(errors[field], value)
            else:
                grid[key] = _scores(matrix, w, b)
                if not np.isfinite(grid[key]).all():
                    raise ValueError("Non-finite V scores")
            del matrix
        del x
    control = _control(held, grids["Vfull"])
    if not checking and not cached:
        _save(held, ids, stamp, grids)
    return errors, control


def fit():
    with threadpool_limits(4):
        y, fold, z = _inputs()
        start = perf_counter()
        for held in observe.PARTS:
            _, gap = _partition(held, y, fold, z)
            print("V partition", observe.token(held), f"{perf_counter() - start:.1f}s", gap, flush=True)
        for name in NAMES:
            for i in FOLDS:
                nested.finalize(name, i, fold, y)


def replay(rows):
    if set(rows) != set(NAMES):
        raise ValueError("Expected all eight V arms")
    with threadpool_limits(3):
        y, fold, z = _inputs()
        repolarization._check_predictions(rows, NAMES)
        errors, maximum = {}, 0.
        for held in observe.PARTS:
            current, gap = _partition(held, y, fold, z, rows)
            maximum = max(maximum, gap)
            for key, value in current.items():
                errors[key] = max(errors.get(key, 0.), value)
            print("Verified V", observe.token(held), errors, flush=True)
    return dict(arms=len(NAMES), held_out_records=len(y), outer_heads=len(NAMES) * len(FOLDS),
                prediction_hashes_match=True, selection_and_calibration_match=True, exact_zeros=True,
                max_abs_error=errors, all_grid_max_abs_error={"Vfull_vs_Pwhole": maximum},
                training_partitions_checked=len(observe.PARTS))
