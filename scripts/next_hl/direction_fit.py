"""Fit the registered AB grid or independently replay all saved grouped-fit partitions."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from . import direction_check, direction_design as design, direction_solver as solver
from . import enrichment, enrichment_fit, nested, observe, subspace, subspace_fit as aa
from .direction_solver import GRID, NAMES
from .enrichment_fit import _digest
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores


AUDIT = PRIVATE / "direction_heads"
SAME = ("off_AAmi0", "unchanged_outputs")


def _inputs():
    if (tuple(design.NAMES) != NAMES or {k: design.width(k) for k in NAMES} != direction_check.WIDTHS
            or any(nested.options(k) != GRID for k in NAMES)):
        raise ValueError("AB design or grid drift")
    y, fold, h = enrichment_fit._inputs()
    enrichment.locked()
    subspace.locked()
    return y, fold, h


def _signature(old, blocks, missing):
    """Bind the full AA design plus the five independent AB inputs and all deletion rules."""
    solver.validate(blocks, len(missing))
    if any(blocks[k][missing].any() for k in NAMES):
        raise ValueError("Nonzero AB fallback")
    return _digest(old, missing, np.asarray(NAMES), np.asarray([design.width(k) for k in NAMES]),
                   *(blocks[k] for k in NAMES[:5]))


def _save(held, stamp, heads, predictions):
    """The last file is the completion marker. Partial grids alone cannot authorize reuse."""
    token = observe.token(held) + ".npz"
    audit = dict(inputs=stamp)
    for name in NAMES:
        w, b = heads[name]
        scores = {f"v{i}": predictions[i][name] for i in held}
        audit[name] = _digest(w, b, *scores.values())
        observe.save(nested.GRID / name / token, coef=w, bias=b, **scores)
    audit["evidence"] = _digest(*(audit[k] for k in sorted(audit)))
    observe.save(AUDIT / token, **audit)


def _load(held, stamp):
    token = observe.token(held) + ".npz"
    heads, predictions = {}, {i: {} for i in held}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        if (set(audit.files) != {"inputs", "evidence", *NAMES} or not np.array_equal(audit["inputs"], stamp)
                or not np.array_equal(audit["evidence"],
                                      _digest(*(audit[k] for k in sorted(audit) if k != "evidence")))):
            raise ValueError("AB training partition, observations or audit changed")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as saved:
                heads[name] = saved["coef"], saved["bias"]
                for i in held:
                    predictions[i][name] = saved[f"v{i}"]
            if not np.array_equal(audit[name], _digest(*heads[name], *(predictions[i][name] for i in held))):
                raise ValueError("AB head or grid changed")
    return heads, predictions


def _controls(pred, reference):
    other = [0, 2, 3, 4]
    off = pred["ABoff"]
    return dict(off_AAmi0=_error(off, reference, "ABoff vs AAmi0"),
                unchanged_outputs=max(_error(pred[k][:, :, other], off[:, :, other], k) for k in NAMES[:-1]))


def _partition(held, y, fold, h, replay=False):
    ids = observe.training_indices(fold, held)
    t, f, z, missing = aa._features(held, fold)
    old = _digest(ids, y, fold, t, f, z, h, np.asarray(GRID))
    blocks = design.load(held, fold)
    stamp = _signature(old, blocks, missing)
    train = t[ids], f[ids], z[ids], h[ids], y[ids], {k: blocks[k][ids] for k in NAMES}
    cached = (AUDIT / (observe.token(held) + ".npz")).exists()
    if cached or replay:
        heads, stored = _load(held, stamp)
    else:
        with runtime_guard():
            heads = solver.solve(*train)
    errors = dict(scores=0., probability=0.)
    if replay:
        errors.update(direction_check.verify(*train, heads))
    # Historical heads serve only as a numerical oracle after the AB solve.
    reference, _, _, old_scores = aa._load(held, old)
    control = dict.fromkeys(SAME, 0.)
    predictions = {}
    for i in (None, *held):
        if i is None:
            a, b, c, d, _, added = train
        else:
            valid = fold == i
            a, b, c, d = t[valid], f[valid], z[valid], h[valid]
            added = {k: blocks[k][valid] for k in NAMES}
        pred = {}
        for name in NAMES:
            x = np.column_stack((a, b, c, added[name], d))
            w, bias = heads[name]
            scores = _scores(x, w, bias)
            if scores.shape != (6, len(x), 5) or not np.isfinite(scores).all():
                raise ValueError("Invalid AB scores")
            if i is not None and (cached or replay):
                check = np.stack([x @ u + v for u, v in zip(w, bias, strict=True)])
                saved = stored[i][name]
                errors["scores"] = max(errors["scores"], _error(scores, saved, "AB grid"),
                                       _error(check, saved, "AB grid replay"))
                if replay and len(held) == 1:
                    errors["probability"] = max(errors["probability"],
                                                aa._outer(name, i, fold, y, heads[name], saved))
            pred[name] = scores
            del x
        if i is None:
            ref = _scores(np.column_stack((a, b, c, d)), *reference["AAmi0"])
        else:
            ref = old_scores[i]["AAmi0"]
            predictions[i] = pred
        for key, err in _controls(pred, ref).items():
            control[key] = max(control[key], err)
    if not cached and not replay:
        _save(held, stamp, heads, predictions)
    return dict(held=list(held), train=len(ids), missing=int(missing.sum()), max_error=errors, controls=control)


def run(replay=False):
    start = perf_counter()
    with threadpool_limits(4):
        y, fold, h = _inputs()
        results = []
        for held in observe.PARTS:
            row = _partition(held, y, fold, h, replay)
            results.append(row)
            print("AB", held, round(perf_counter() - start, 1), max(row["controls"].values()), flush=True)
        if not replay:
            for name in NAMES:
                for i in FOLDS:
                    nested.finalize(name, i, fold, y)
            return
        errors = {k: max(r["max_error"][k] for r in results) for k in ("ridge", "mean", "scores", "probability")}
        return dict(arms=len(NAMES), outer_heads=len(NAMES)*len(FOLDS), held_out_records=len(y),
                    training_partitions_checked=len(results), prediction_hashes_match=True,
                    selection_and_calibration_match=True, exact_zeros=True, partitions=results,
                    max_abs_error=errors, all_grid_max_abs_error={k: max(r["controls"][k] for r in results)
                                                                for k in SAME})
