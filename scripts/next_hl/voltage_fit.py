"""Fold-local K ridge with arm-specific voltage products visible only to HYP."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source, runtime_guard
from harness.metrics import SUPERCLASS_NAMES
from . import constraint, masked_ridge, nested, observe, repolarization, voltage_design as vd
from .morphology_fit import _error
from .split import FOLDS, PRIVATE

NAMES = vd.NAMES
GRID = constraint.GRID
AUDIT = PRIVATE / "voltage"
H = SUPERCLASS_NAMES.index("HYP")


def _inputs():
    audit_source(vd.training_source(), "training.py")
    if (H != 4 or NAMES != ("N", "Nsort", "Nshift", "NS", "NC", "Nzero")
            or tuple(map(vd.width, NAMES)) != (2, 2, 2, 1, 1, 0)
            or any(nested.options(k) != GRID for k in NAMES)):
        raise ValueError("Changed voltage design or grid")
    z = constraint.audited_inputs(False)
    y, fold = observe.index()
    if z.shape != (len(y), 639):
        raise ValueError("Invalid Irel block")
    return y, fold, z


def _features(held, fold):
    t = nested.t_matrix(held, fold)
    with runtime_guard():
        add = vd.additions(t)
    if tuple(add) != NAMES or any(
            a.shape != (len(fold), vd.width(k)) or a.dtype != np.float64 or not np.isfinite(a).all()
            for k, a in add.items()):
        raise ValueError("Invalid voltage measurements")
    return t, add


def _mask(allowed):
    common, _ = constraint.specification("K")
    extra = np.zeros((len(allowed), 5), dtype=bool)
    extra[:, H] = allowed
    return np.vstack((common, extra))


def _solve(x, target, z, add):
    """Fit one union design, removing all other arms' exact zeros before storage."""
    owners = np.repeat(NAMES, [vd.width(k) for k in NAMES])
    masks = {k: _mask(owners == k) for k in NAMES}
    combined = np.column_stack((z, *(add[k] for k in NAMES)))
    _, base = constraint.specification("K")
    with runtime_guard():
        paths = masked_ridge.paths(x, target, combined, masks, GRID,
                                   base_relative=dict.fromkeys(NAMES, base))
    heads = {}
    for k, path in paths.items():
        w, b = (np.stack(a) for a in zip(*path, strict=True))
        if np.any(w[:, x.shape[1]:][:, ~masks[k]]):
            raise ValueError("Unmasked voltage coefficient in union design")
        keep = np.r_[np.ones(x.shape[1] + z.shape[1], dtype=bool), owners == k]
        heads[k] = w[:, keep], b
    return heads


def _check_heads(heads, x, z, add):
    common = x.shape[1] + z.shape[1]
    fixed = np.r_[np.ptp(x, axis=0) == 0, np.ptp(z, axis=0) == 0]
    shared, bias = heads["Nzero"]
    for name in NAMES:
        w, b = heads[name]
        mask = _mask(np.ones(vd.width(name), dtype=bool))
        constants = np.r_[fixed, np.ptp(add[name], axis=0) == 0]
        if (w.shape != (len(GRID), common + vd.width(name), 5) or b.shape != (len(GRID), 5)
                or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (w, b))
                or np.any(w[:, x.shape[1]:][:, ~mask]) or np.any(w[:, constants])):
            raise ValueError("Invalid voltage head or forbidden coefficient")
        if (not np.array_equal(w[:, :common, :H], shared[:, :, :H])
                or not np.array_equal(b[:, :H], bias[:, :H])):
            raise ValueError("Shared non-HYP coefficients changed")


def _controls(held, predictions):
    """Compare raw predictions after solving, never use K weights or scores to fit."""
    errors = dict(Nzero_vs_K=0., non_HYP_vs_K=0.)
    with np.load(nested.GRID / "K" / (observe.token(held) + ".npz"), allow_pickle=False) as ref:
        for i in held:
            key = f"v{i}"
            old = ref[key]
            for name in NAMES:
                field, end = ("Nzero_vs_K", 5) if name == "Nzero" else ("non_HYP_vs_K", H)
                err = _error(predictions[name][key][:, :, :end], old[:, :, :end], name + " vs K")
                errors[field] = max(errors[field], err)
    return errors


def _stamp(ids):
    return np.array(sha256(ids.astype("<i8").tobytes()).hexdigest())


def _scores(matrix, w, b):
    raw = matrix @ np.hstack(w)
    return raw.reshape(len(matrix), len(w), 5).transpose(1, 0, 2) + b[:, None, :]


def _partition(held, y, fold, z):
    ids = observe.training_indices(fold, held)
    t, add = _features(held, fold)
    x, train, local = t[ids], z[ids], {k: a[ids] for k, a in add.items()}
    heads = _solve(x, y[ids], train, local)
    _check_heads(heads, x, train, local)
    predictions = {k: {} for k in NAMES}
    for i in held:
        valid = fold == i
        common = np.column_stack((t[valid], z[valid]))
        for name in NAMES:
            matrix = np.column_stack((common, add[name][valid]))
            scores = _scores(matrix, *heads[name])
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite voltage grid")
            predictions[name][f"v{i}"] = scores
    _controls(held, predictions)
    token = observe.token(held) + ".npz"
    audit = dict(train_sha256=_stamp(ids))
    for name in NAMES:
        w, b = heads[name]
        if len(held) == 1:
            predictions[name].update(coef=w, bias=b)
        else:
            audit[name + "_coef"], audit[name + "_bias"] = w, b
        observe.save(nested.GRID / name / token, **predictions[name])
    observe.save(AUDIT / token, **audit)


def fit():
    with threadpool_limits(4):
        y, fold, z = _inputs()
        start = perf_counter()
        for held in observe.PARTS:
            _partition(held, y, fold, z)
            print("Solved N", observe.token(held), f"{perf_counter() - start:.1f}s", flush=True)
        for name in NAMES:
            for outer in FOLDS:
                nested.finalize(name, outer, fold, y)


def _load(held, ids):
    token = observe.token(held) + ".npz"
    heads, predictions = {}, {}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        if not np.array_equal(audit["train_sha256"], _stamp(ids)):
            raise ValueError("Voltage training partition changed")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as f:
                if len(held) == 1:
                    heads[name] = f["coef"], f["bias"]
                else:
                    heads[name] = audit[name + "_coef"], audit[name + "_bias"]
                predictions[name] = {f"v{i}": f[f"v{i}"] for i in held}
    return heads, predictions


def _outer(name, i, row, fold, y, x, target, z, head, scores):
    best, slope, offset, auc = nested.choose(name, i, fold, y)
    w, b = head[0][best], head[1][best]
    with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as f:
        if (row["fold"] != i or list(GRID[best]) != list(row["chosen"])
                or f["best"].shape != () or f["best"].dtype.kind not in "iu" or int(f["best"]) != best):
            raise ValueError("Changed voltage selection")
        for key, expected in (("coef", w), ("bias", b), ("scores", scores[best]),
                              ("slope", slope), ("offset", offset), ("inner_auc", auc)):
            if not np.array_equal(f[key], expected):
                raise ValueError("Changed voltage head: " + key)
        probability = _error(expit(scores[best] * slope + offset), f["prob"], "probability")
    _, base = constraint.specification("K")
    mask = _mask(np.ones(vd.width(name), dtype=bool))
    ridge = masked_ridge.check_solution(x, target, z, mask, GRID[best], w, b, base_relative=base)
    if not ridge < 1e-7:
        raise ValueError("Voltage normal equations failed")
    mean = x.mean(0) @ w[:x.shape[1]] + z.mean(0) @ w[x.shape[1]:] + b
    return dict(ridge=ridge, mean=_error(mean, target.mean(0), "training mean"), probability=probability)


def _replay_partition(held, y, fold, z, rows):
    ids = observe.training_indices(fold, held)
    t, add = _features(held, fold)
    x, train, local = t[ids], z[ids], {k: a[ids] for k, a in add.items()}
    heads, predictions = _load(held, ids)
    _check_heads(heads, x, train, local)
    controls = _controls(held, predictions)
    errors = dict(ridge=0., mean=0., scores=0., probability=0.)
    for i in held:
        valid = fold == i
        for name in NAMES:
            matrix = np.column_stack((t[valid], z[valid], add[name][valid]))
            scores = predictions[name][f"v{i}"]
            actual = np.stack([matrix @ w + b for w, b in zip(*heads[name], strict=True)])
            errors["scores"] = max(errors["scores"], _error(actual, scores, "grid scores"))
            if len(held) == 1:
                extra = np.column_stack((train, local[name]))
                checks = _outer(name, i, rows[name][i], fold, y, x, y[ids], extra, heads[name], scores)
                for key, value in checks.items():
                    errors[key] = max(errors[key], value)
    return errors, controls


def replay(rows):
    if set(rows) != set(NAMES):
        raise ValueError("Expected all six voltage arms")
    with threadpool_limits(4):
        y, fold, z = _inputs()
        repolarization._check_predictions(rows, NAMES)
        errors, controls = {}, {}
        for held in observe.PARTS:
            result = _replay_partition(held, y, fold, z, rows)
            for totals, current in zip((errors, controls), result, strict=True):
                for key, value in current.items():
                    totals[key] = max(totals.get(key, 0.), value)
            print("Verified N", observe.token(held), errors, flush=True)
    return dict(arms=len(NAMES), held_out_records=len(y), outer_heads=len(NAMES) * len(FOLDS),
                prediction_hashes_match=True, selection_and_calibration_match=True, exact_zeros=True,
                max_abs_error=errors, all_grid_max_abs_error=controls,
                training_partitions_checked=len(observe.PARTS))
