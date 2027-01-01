"""Fold-local coherence grids and replay on the K design. No historical scores in training."""

from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import constraint, masked_ridge, nested, observe, repolarization
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores, _stamp

NAMES = ("O", "Oskip", "Oshift", "Ocommon", "Odiff", "Oenergy", "Ozero")
WIDTHS = (768, 768, 768, 384, 384, 384, 0)
GRID = constraint.GRID
AUDIT = PRIVATE / "coherence_heads"


def _inputs():
    from . import coherence_design as design

    if (design.NAMES != NAMES or tuple(map(design.width, NAMES)) != WIDTHS
            or any(nested.options(k) != GRID for k in NAMES)
            or GRID != [(lam, m) for lam in (1., 10., 100.) for m in (1., 10.)]):
        raise ValueError("Changed coherence arms, widths or grid")
    z = constraint.audited_inputs(False)
    constraint.published()  # Verify original K and T selections and prediction digests.
    y, fold = observe.index()
    if z.shape != (len(y), 639) or not np.isfinite(z).all():
        raise ValueError("Invalid K additions")
    return y, fold, z


def _features(held, fold):
    from . import coherence_design as design

    t = nested.t_matrix(held, fold)
    codes = design.load(held, fold)
    if set(codes) != set(NAMES):
        raise ValueError("Missing coherence codes")
    for name, width in zip(("T", *NAMES), (1895, *WIDTHS), strict=True):
        a = t if name == "T" else codes[name]
        if a.shape != (len(fold), width) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Invalid partition observations for " + name)
    return t, codes


def _solve(x, target, z):
    # The new code is on the original T scale. Only z gets K's SD and multiplier.
    path = constraint.solve(x, target, z, ("K",), grid=GRID)["K"]
    return tuple(np.stack(values) for values in zip(*path, strict=True))


def _check_head(x, z, w, b):
    mask, _ = constraint.specification("K")
    constants = np.r_[np.ptp(x, axis=0) == 0, np.ptp(z, axis=0) == 0]
    if (w.shape != (len(GRID), len(constants), 5) or b.shape != (len(GRID), 5)
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (w, b))
            or np.any(w[:, x.shape[1]:][:, ~mask]) or np.any(w[:, constants])):
        raise ValueError("Invalid coherence head or nonzero forbidden coefficient")


def _control(held, predictions):
    """Only Ozero is equivalent to K. Check every cell on both inner holdouts."""
    path = nested.GRID / "K" / (observe.token(held) + ".npz")
    with np.load(path, allow_pickle=False) as ref:
        return max(_error(predictions[f"v{i}"], ref[f"v{i}"], "Ozero vs K") for i in held)


def _partition(held, y, fold, z):
    ids = observe.training_indices(fold, held)
    token = observe.token(held) + ".npz"
    t, codes = _features(held, fold)
    base, target, extra = t[ids], y[ids], z[ids]
    audit = dict(train_sha256=_stamp(ids))
    for name in NAMES:
        # Materialize just one augmented base at a time, retaining only small heads.
        x = np.column_stack((base, codes[name][ids])) if codes[name].shape[1] else base
        w, b = _solve(x, target, extra)
        _check_head(x, extra, w, b)
        predictions = {}
        for i in held:
            valid = fold == i
            matrix = np.column_stack((t[valid], codes[name][valid], z[valid]))
            values = _scores(matrix, w, b)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite coherence grid predictions")
            predictions[f"v{i}"] = values
        if name == "Ozero":
            _control(held, predictions)
        if len(held) == 1:
            predictions.update(coef=w, bias=b)
        else:
            audit[name + "_coef"], audit[name + "_bias"] = w, b
        observe.save(nested.GRID / name / token, **predictions)
        del x, matrix
    observe.save(AUDIT / token, **audit)


def fit():
    with threadpool_limits(4):
        y, fold, z = _inputs()
        start = perf_counter()
        for held in observe.PARTS:
            _partition(held, y, fold, z)
            print("Solved O", observe.token(held), f"{perf_counter() - start:.1f}s", flush=True)
        for name in NAMES:
            for i in FOLDS:
                nested.finalize(name, i, fold, y)


def _outer(name, i, row, fold, y, x, target, z, w, b, scores):
    best, slope, offset, auc = nested.choose(name, i, fold, y)
    with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as saved:
        if (row["fold"] != i or list(row["chosen"]) != list(GRID[best])
                or saved["best"].shape != () or saved["best"].dtype.kind not in "iu"
                or int(saved["best"]) != best):
            raise ValueError("Changed coherence selection")
        for key, expected in (("coef", w[best]), ("bias", b[best]), ("scores", scores[best]),
                              ("slope", slope), ("offset", offset), ("inner_auc", auc)):
            if not np.array_equal(saved[key], expected):
                raise ValueError("Changed coherence outer head: " + key)
        prob = _error(expit(scores[best] * slope + offset), saved["prob"], "probability")
    mask, base = constraint.specification("K")
    ridge = masked_ridge.check_solution(x, target, z, mask, GRID[best], w[best], b[best],
                                       base_relative=base)
    if not ridge < 1e-7:
        raise ValueError("Failed coherence normal equations")
    mean = np.r_[x.mean(0), z.mean(0)] @ w[best] + b[best]
    return dict(ridge=ridge, mean=_error(mean, target.mean(0), "training mean"), probability=prob)


def _replay_partition(held, y, fold, z, rows):
    ids = observe.training_indices(fold, held)
    token = observe.token(held) + ".npz"
    with np.load(AUDIT / token, allow_pickle=False) as f:
        if not np.array_equal(f["train_sha256"], _stamp(ids)):
            raise ValueError("Changed coherence training partition")
        audit = dict(f)
    t, codes = _features(held, fold)
    base, target, extra = t[ids], y[ids], z[ids]
    errors = dict(ridge=0., mean=0., scores=0., probability=0.)
    for name in NAMES:
        x = np.column_stack((base, codes[name][ids])) if codes[name].shape[1] else base
        with np.load(nested.GRID / name / token, allow_pickle=False) as f:
            if len(held) == 1:
                w, b = f["coef"], f["bias"]
            else:
                w, b = audit[name + "_coef"], audit[name + "_bias"]
            _check_head(x, extra, w, b)
            if name == "Ozero":
                control = _control(held, f)
            for i in held:
                valid = fold == i
                matrix = np.column_stack((t[valid], codes[name][valid], z[valid]))
                scores = f[f"v{i}"]
                # Independent of the packed multi-grid product used during fitting.
                actual = np.stack([matrix @ a + d for a, d in zip(w, b, strict=True)])
                errors["scores"] = max(errors["scores"], _error(actual, scores, "grid scores"))
                if len(held) == 1:
                    checks = _outer(name, i, rows[name][i], fold, y, x, target, extra, w, b, scores)
                    for key, value in checks.items():
                        errors[key] = max(errors[key], value)
        del x, matrix
    return errors, control


def replay(rows):
    if set(rows) != set(NAMES):
        raise ValueError("Expected all seven coherence arms")
    with threadpool_limits(3):
        y, fold, z = _inputs()
        repolarization._check_predictions(rows, NAMES)
        errors, maximum = {}, 0.
        for held in observe.PARTS:
            current, control = _replay_partition(held, y, fold, z, rows)
            maximum = max(maximum, control)
            for key, value in current.items():
                errors[key] = max(errors.get(key, 0.), value)
            print("Verified O", observe.token(held), errors, flush=True)
    return dict(arms=len(NAMES), held_out_records=len(y), outer_heads=len(NAMES) * len(FOLDS),
                prediction_hashes_match=True, selection_and_calibration_match=True, exact_zeros=True,
                max_abs_error=errors, all_grid_max_abs_error={"Ozero_vs_K": maximum},
                training_partitions_checked=len(observe.PARTS))
