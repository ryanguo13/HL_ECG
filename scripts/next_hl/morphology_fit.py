"""Fold-local M paths and replay. Only the HYP coordinates of T are restricted."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source, runtime_guard
from harness.metrics import SUPERCLASS_NAMES
from . import constraint, masked_ridge, morphology_basis as mb, nested, observe, repolarization
from .split import FOLDS, PRIVATE, ROOT

NAMES = mb.NAMES
GRID = constraint.GRID
AUDIT = PRIVATE / "morphology"
ATOL = 2e-10
D = mb.WIDTH
H = SUPERCLASS_NAMES.index("HYP")


def _inputs():
    audit_source((ROOT / "scripts/next_hl/morphology_basis.py").read_bytes(), "training.py")
    if H != 4 or any(nested.options(k) != GRID for k in NAMES):
        raise ValueError("Changed class order or grid")
    with observe.package() as mod:
        np.testing.assert_array_equal(mod.inference._T_COLUMNS, mb.PARENT)
    z = constraint.audited_inputs(False)
    y, fold = observe.index()
    return y, fold, z


def _bases(x):
    """One common ranking per training partition, including when the mask is empty."""
    with runtime_guard():
        high = mb.fit_basis(x, "M")
        return {k: mb.MorphologyBasis(k, high.rho) for k in NAMES}


def _selection(bases, ids):
    return dict(train_sha256=np.array(sha256(ids.astype("<i8").tobytes()).hexdigest()),
                rho=bases["M"].rho, **{k: b.selected for k, b in bases.items()})


def _solve(x, target, z, bases):
    """Share only identical normal equations from this partition and grid point."""
    mask, base = constraint.specification("K")
    with runtime_guard():
        full = masked_ridge.paths(x, target, z, {"Mopen": mask}, GRID,
                                  base_relative={"Mopen": base})["Mopen"]
        weights, biases = (np.stack(a) for a in zip(*full, strict=True))
        heads = {"Mopen": (weights, biases)}
        for name, basis in bases.items():
            if name == "Mopen":
                continue
            path = masked_ridge.paths(basis.transform(x), target[:, H:], z, {name: mask[:, H:]},
                                      GRID, base_relative={name: base[H:]})[name]
            w, b = weights.copy(), biases.copy()
            for j, (reduced, offset) in enumerate(path):
                w[j, :D, H:] = basis.expand(reduced[:basis.width])
                w[j, D:, H:] = reduced[basis.width:]
                b[j, H:] = offset
            heads[name] = w, b
    return heads


def _check_heads(heads, bases):
    mask, _ = constraint.specification("K")
    expected = (len(GRID), D + len(mask), 5)
    shared, bias = heads["Mopen"]
    for name in NAMES:
        w, b = heads[name]
        if (w.shape != expected or b.shape != (len(GRID), 5)
                or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (w, b))
                or np.any(w[:, D:][:, ~mask])):
            raise ValueError("Invalid path or forbidden coefficient")
        if (not np.array_equal(w[:, :, :H], shared[:, :, :H])
                or not np.array_equal(b[:, :H], bias[:, :H])):
            raise ValueError("Non-HYP equation sharing mismatch")
        cols = bases[name].selected
        if name == "Mdrop":
            if w[:, mb.ODD[cols], H].any():
                raise ValueError("Dropped odd column is nonzero")
        else:
            partner = np.roll(cols, 68) if name == "Mshift" else cols
            if not np.array_equal(w[:, mb.PARENT[cols], H], w[:, mb.ODD[partner], H]):
                raise ValueError("Violated HYP equality")


def _scores(matrix, w, b):
    s = matrix @ np.hstack(w)
    return s.reshape(len(matrix), len(GRID), 5).transpose(1, 0, 2) + b[:, None, :]


def _error(a, b, key, tol=ATOL):
    if np.shape(a) != np.shape(b):
        raise ValueError("Shape mismatch for " + key)
    err = float(np.max(np.abs(a - b)))
    if not err < tol:
        raise ValueError(f"Mismatch for {key}: {err}")
    return err


def _controls(held, predictions):
    """The historical K file is used solely as a numerical test oracle."""
    errors = dict(Mopen_vs_K=0., non_HYP_vs_K=0.)
    with np.load(nested.GRID / "K" / (observe.token(held) + ".npz"), allow_pickle=False) as f:
        for i in held:
            key = f"v{i}"
            ref = f[key]
            for name, saved in predictions.items():
                field = "Mopen_vs_K" if name == "Mopen" else "non_HYP_vs_K"
                end = 5 if name == "Mopen" else H
                err = _error(saved[key][:, :, :end], ref[:, :, :end], name + " vs K")
                errors[field] = max(errors[field], err)
    return errors


def _partition(held, y, fold, z):
    ids = observe.training_indices(fold, held)
    t = nested.t_matrix(held, fold)
    x = t[ids]
    bases = _bases(x)
    heads = _solve(x, y[ids], z[ids], bases)
    _check_heads(heads, bases)
    matrices = {i: np.column_stack((t[fold == i], z[fold == i])) for i in held}
    predictions = {k: {f"v{i}": _scores(matrix, *heads[k]) for i, matrix in matrices.items()}
                   for k in NAMES}
    if not all(np.isfinite(a).all() for scores in predictions.values() for a in scores.values()):
        raise ValueError("Non-finite grid scores")
    _controls(held, predictions)
    token = observe.token(held) + ".npz"
    audit = _selection(bases, ids)
    for name in NAMES:
        w, b = heads[name]
        if len(held) == 1:
            predictions[name].update(coef=w, bias=b)
        else:
            # Keep the standard inner grid format. Retain private heads for full replay.
            audit[name + "_coef"], audit[name + "_bias"] = w, b
        observe.save(nested.GRID / name / token, **predictions[name])
    observe.save(AUDIT / token, **audit)


def fit():
    with threadpool_limits(4):
        y, fold, z = _inputs()
        start = perf_counter()
        for held in observe.PARTS:
            _partition(held, y, fold, z)
            print("Solved M", observe.token(held), f"{perf_counter() - start:.1f}s", flush=True)
        for name in NAMES:
            for outer in FOLDS:
                nested.finalize(name, outer, fold, y)


def _load(held, bases, ids):
    token = observe.token(held) + ".npz"
    heads, predictions = {}, {}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        for key, expected in _selection(bases, ids).items():
            if not np.array_equal(audit[key], expected):
                raise ValueError("Training-only selection changed: " + key)
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as f:
                if len(held) == 1:
                    heads[name] = f["coef"], f["bias"]
                else:
                    heads[name] = audit[name + "_coef"], audit[name + "_bias"]
                predictions[name] = {f"v{i}": f[f"v{i}"] for i in held}
    _check_heads(heads, bases)
    return heads, predictions


def _normal_equations(x, target, z, basis, option, w, b):
    """Check free coordinates, not the unconstrained residual of a tied coefficient."""
    mask, base = constraint.specification("K")
    old = masked_ridge.check_solution(x, target[:, :H], z, mask[:, :H], option, w[:, :H],
                                      b[:H], base_relative=base[:H])
    reduced = np.vstack((basis.reduce(w[:D, H:]), w[D:, H:]))
    hyp = masked_ridge.check_solution(basis.transform(x), target[:, H:], z, mask[:, H:], option,
                                      reduced, b[H:], base_relative=base[H:])
    return max(old, hyp)


def _outer(name, i, row, fold, y, x, target, z, basis, head, grid):
    best, slope, offset, auc = nested.choose(name, i, fold, y)
    with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as f:
        if (row["fold"] != i or list(GRID[best]) != list(row["chosen"])
                or f["best"].shape != () or f["best"].dtype.kind not in "iu" or int(f["best"]) != best):
            raise ValueError("Changed selected grid entry")
        w, b = head[0][best], head[1][best]
        scores = grid[f"v{i}"][best]
        for key, expected in (("coef", w), ("bias", b), ("scores", scores), ("slope", slope),
                              ("offset", offset), ("inner_auc", auc)):
            if not np.array_equal(f[key], expected):
                raise ValueError("Selected head mismatch: " + key)
        probability = _error(expit(scores * slope + offset), f["prob"], "probability")
    residual = _normal_equations(x, target, z, basis, GRID[best], w, b)
    if not residual < 1e-7:
        raise ValueError("Restricted normal equations failed")
    mean = x.mean(0) @ w[:D] + z.mean(0) @ w[D:] + b
    return dict(ridge=residual, mean=_error(mean, target.mean(0), "training mean"),
                probability=probability)


def _replay_partition(held, y, fold, z, rows):
    ids = observe.training_indices(fold, held)
    t = nested.t_matrix(held, fold)
    x, target, extra = t[ids], y[ids], z[ids]
    bases = _bases(x)
    heads, predictions = _load(held, bases, ids)
    controls = _controls(held, predictions)
    controls["expansion"] = 0.
    errors = dict(ridge=0., mean=0., scores=0., probability=0.)
    for i in held:
        matrix = np.column_stack((t[fold == i], z[fold == i]))
        for name in NAMES:
            w, b = heads[name]
            basis = bases[name]
            scores = predictions[name][f"v{i}"]
            # Independent single-matrix application per grid cell, plus direct reduced scoring.
            full = np.stack([matrix @ weights + bias for weights, bias in zip(w, b, strict=True)])
            errors["scores"] = max(errors["scores"], _error(full, scores, "grid scores"))
            reduced = basis.transform(matrix[:, :D]) @ basis.reduce(w[:, :D, H].T)
            reduced += matrix[:, D:] @ w[:, D:, H].T + b[:, H]
            err = _error(reduced.T, full[:, :, H], "HYP expansion")
            controls["expansion"] = max(controls["expansion"], err)
            if len(held) == 1:
                checks = _outer(name, i, rows[name][i], fold, y, x, target, extra, basis,
                                heads[name], predictions[name])
                for key, value in checks.items():
                    errors[key] = max(errors[key], value)
    return errors, controls


def replay(rows):
    if set(rows) != set(NAMES):
        raise ValueError("Expected exactly the six M arms")
    with threadpool_limits(4):
        y, fold, z = _inputs()
        repolarization._check_predictions(rows, NAMES)
        errors, controls = {}, {}
        for held in observe.PARTS:
            result = _replay_partition(held, y, fold, z, rows)
            for totals, current in zip((errors, controls), result, strict=True):
                for key, value in current.items():
                    totals[key] = max(totals.get(key, 0.), value)
            print("Verified M", observe.token(held), errors, flush=True)
    return dict(arms=len(NAMES), held_out_records=len(y), outer_heads=len(NAMES) * len(FOLDS),
                prediction_hashes_match=True, selection_and_calibration_match=True, exact_zeros=True,
                max_abs_error=errors, all_grid_max_abs_error=controls,
                training_partitions_checked=len(observe.PARTS), exact_HYP_constraints=True)
