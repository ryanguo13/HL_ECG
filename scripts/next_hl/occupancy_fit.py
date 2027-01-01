"""Fit and replay the registered P arms, one training partition and arm at a time."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import coherence, coherence_fit, constraint, nested, observe, repolarization
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores, _stamp

NAMES = ("P", "Pwhole", "Pshift", "Pmix", "Pmass", "Pscatter", "PfullS", "Pecho", "Pwide", "Pzero")
WIDTHS = (408, 408, 408, 384, 24, 384, 384, 384, 768, 0)
GRID = constraint.GRID
AUDIT = PRIVATE / "occupancy_heads"


def _inputs():
    from . import occupancy_design as design

    if (tuple(design.NAMES) != NAMES or tuple(map(design.width, NAMES)) != WIDTHS
            or any(nested.options(name) != GRID for name in NAMES)
            or GRID != [(a, b) for a in (1., 10., 100.) for b in (1., 10.)]):
        raise ValueError("Changed occupancy arms, widths or grid")
    z = constraint.audited_inputs(False)
    coherence.locked()  # Includes the published T/K references and Oenergy prediction digests.
    y, fold = observe.index()
    if z.shape != (len(y), 639) or not np.isfinite(z).all():
        raise ValueError("Invalid Irel block")
    return y, fold, z


def _check_codes(codes, n):
    if set(codes) != set(NAMES):
        raise ValueError("Missing or unexpected occupancy arm")
    for key, width in zip(NAMES, WIDTHS, strict=True):
        a = codes[key]
        if a.shape != (n, width) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Invalid occupancy observations for " + key)
    _error(codes["P"][:, :24], codes["Pmass"], "Pmass scale")
    _error(codes["P"][:, 24:], codes["Pscatter"], "Pscatter scale")
    _error(codes["Pwhole"][:, 24:], codes["PfullS"], "PfullS scale")
    _error(codes["Pwide"][:, 384:], codes["Pscatter"], "Pwide B")
    wide = codes["Pwide"][:, :384].reshape(n, 24, 16)
    _error(wide, np.broadcast_to(codes["Pmass"][:, :, None] / 4, wide.shape), "Pwide A")


def _features(held, fold):
    from . import occupancy_design as design

    t = nested.t_matrix(held, fold)
    if t.shape != (len(fold), 1895) or t.dtype != np.float64 or not np.isfinite(t).all():
        raise ValueError("Invalid T matrix")
    codes = design.load(held, fold, t)
    _check_codes(codes, len(fold))
    return t, codes


def _controls(held, grids, split):
    """Reference predictions are read only after the independent solves."""
    errors = {}
    token = observe.token(held) + ".npz"
    for name, ref in (("Pzero", "K"), ("Pmix", "Oenergy")):
        label = f"{name}_vs_{ref}"
        with np.load(nested.GRID / ref / token, allow_pickle=False) as saved:
            errors[label] = max(_error(grids[name][f"v{i}"], saved[f"v{i}"], label) for i in held)
    p, wide = grids["P"], grids["Pwide"]
    errors["Pwide_vs_P"] = max(_error(wide[f"v{i}"], p[f"v{i}"], "Pwide_vs_P") for i in held)
    w = wide["coef"]
    repeated = w[:, split:split + 384].reshape(len(GRID), 24, 16, 5)
    mapped = np.concatenate((w[:, :split], repeated.sum(2) / 4, w[:, split + 384:]), axis=1)
    expected = np.broadcast_to(p["coef"][:, split:split + 24, None, :] / 4, repeated.shape)
    errors["Pwide_coef_vs_P"] = max(_error(mapped, p["coef"], "Pwide folded coefficients"),
                                    _error(repeated, expected, "Pwide individual coefficients"))
    errors["Pwide_bias_vs_P"] = _error(wide["bias"], p["bias"], "Pwide bias")
    return errors


def _save(held, train, grids):
    token = observe.token(held) + ".npz"
    audit = dict(train_sha256=_stamp(train))
    for name, grid in grids.items():
        if len(held) == 2:
            for key in ("coef", "bias"):
                audit[f"{name}_{key}"] = grid.pop(key)
        observe.save(nested.GRID / name / token, **grid)
    observe.save(AUDIT / token, **audit)


def _load(held, train):
    token = observe.token(held) + ".npz"
    grids = {}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        if not np.array_equal(audit["train_sha256"], _stamp(train)):
            raise ValueError("Changed occupancy training partition")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as saved:
                grid = {f"v{i}": saved[f"v{i}"] for i in held}
                for key in ("coef", "bias"):
                    grid[key] = saved[key] if len(held) == 1 else audit[f"{name}_{key}"]
                grids[name] = grid
    return grids


def _partition(held, y, fold, z, rows=None):
    """Share design assembly. During replay load all heads and never call the solver."""
    train = observe.training_indices(fold, held)
    checking = rows is not None
    grids = _load(held, train) if checking else {}
    t, codes = _features(held, fold)
    base, target, extra = t[train], y[train], z[train]
    errors = dict(ridge=0., mean=0., scores=0., probability=0.)
    for name in NAMES:
        code = codes[name]
        x = np.column_stack((base, code[train])) if code.shape[1] else base
        if checking:
            w, b = grids[name]["coef"], grids[name]["bias"]
        else:
            w, b = coherence_fit._solve(x, target, extra)
            grids[name] = dict(coef=w, bias=b)
        coherence_fit._check_head(x, extra, w, b)
        for i in held:
            key, valid = f"v{i}", fold == i
            matrix = np.column_stack((t[valid], code[valid], z[valid]))
            if checking:
                scores = grids[name][key]
                actual = np.stack([matrix @ a + d for a, d in zip(w, b, strict=True)])
                errors["scores"] = max(errors["scores"], _error(actual, scores, "grid scores"))
                if len(held) == 1:
                    checks = coherence_fit._outer(name, i, rows[name][i], fold, y, x, target,
                                                  extra, w, b, scores)
                    for field, value in checks.items():
                        errors[field] = max(errors[field], value)
            else:
                grids[name][key] = _scores(matrix, w, b)
                if not np.isfinite(grids[name][key]).all():
                    raise ValueError("Non-finite occupancy scores")
            del matrix
        del x
    controls = _controls(held, grids, t.shape[1])
    if not checking:
        _save(held, train, grids)
    return errors, controls


def fit():
    with threadpool_limits(4):
        y, fold, z = _inputs()
        start = perf_counter()
        for held in observe.PARTS:
            _partition(held, y, fold, z)
            print("Solved P", observe.token(held), f"{perf_counter() - start:.1f}s", flush=True)
        for name in NAMES:
            for i in FOLDS:
                nested.finalize(name, i, fold, y)


def replay(rows):
    if set(rows) != set(NAMES):
        raise ValueError("Expected all ten occupancy arms")
    with threadpool_limits(3):
        y, fold, z = _inputs()
        repolarization._check_predictions(rows, NAMES)
        errors, controls = {}, {}
        for held in observe.PARTS:
            results = _partition(held, y, fold, z, rows)
            for totals, current in zip((errors, controls), results, strict=True):
                for key, value in current.items():
                    totals[key] = max(totals.get(key, 0.), value)
            print("Verified P", observe.token(held), errors, flush=True)
    return dict(arms=len(NAMES), held_out_records=len(y), outer_heads=len(NAMES) * len(FOLDS),
                prediction_hashes_match=True, selection_and_calibration_match=True, exact_zeros=True,
                max_abs_error=errors, all_grid_max_abs_error=controls,
                training_partitions_checked=len(observe.PARTS))
