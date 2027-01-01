"""Train or replay only AD grouped-fit partitions. Never fit on a replay or a cache hit."""

from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from . import conditional_check, conditional_design as design, conditional_solver as solver
from . import cross, cross_fit as ac, nested, observe, subspace_fit as aa
from .conditional_solver import GRID, NAMES
from .enrichment_fit import _digest
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores


AUDIT = PRIVATE / "conditional_heads"
SAME = ("dup_AC", "off_ACoff", "unchanged_outputs")


def _inputs():
    widths = {k: design.width(k) for k in NAMES}
    if (tuple(design.NAMES) != NAMES or widths != conditional_check.WIDTHS
            or any(len(solver.LAYOUT[k]) != widths[k] or nested.options(k) != GRID for k in NAMES)):
        raise ValueError("AD design or grid drift")
    y, fold, h = ac._inputs()
    cross.locked()
    return y, fold, h


def _signature(old, blocks, missing):
    """Bind all five unique blocks and check every shared/deleted coordinate before reuse."""
    arrays = solver.validate(blocks, len(missing))
    if missing.dtype != bool or missing.ndim != 1 or any(x[missing].any() for x in arrays):
        raise ValueError("Nonzero or invalid AD fallback")
    return _digest(old, missing, np.asarray(NAMES), np.asarray([design.width(k) for k in NAMES]), *arrays)


def _save(held, stamp, heads, predictions):
    token = observe.token(held) + ".npz"
    audit = dict(inputs=stamp)
    for name in NAMES:
        scores = {f"v{i}": predictions[i][name] for i in held}
        w, b = heads[name]
        audit[name] = _digest(w, b, *scores.values())
        observe.save(nested.GRID / name / token, coef=w, bias=b, **scores)
    # Write the completion marker last so partial grids cannot authorize reuse.
    audit["evidence"] = _digest(*(audit[k] for k in sorted(audit)))
    observe.save(AUDIT / token, **audit)


def _load(held, stamp):
    token = observe.token(held) + ".npz"
    heads, predictions = {}, {i: {} for i in held}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        if (set(audit.files) != {"inputs", "evidence", *NAMES} or not np.array_equal(audit["inputs"], stamp)
                or not np.array_equal(audit["evidence"],
                                      _digest(*(audit[k] for k in sorted(audit) if k != "evidence")))):
            raise ValueError("AD training partition, observations or audit changed")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as saved:
                if set(saved.files) != {"coef", "bias", *(f"v{i}" for i in held)}:
                    raise ValueError("AD grid layout changed")
                heads[name] = saved["coef"], saved["bias"]
                for i in held:
                    predictions[i][name] = saved[f"v{i}"]
            if not np.array_equal(audit[name], _digest(*heads[name], *(predictions[i][name] for i in held))):
                raise ValueError("AD head or grid changed")
    return heads, predictions


def _reference(held, fold, old, missing):
    """Read the previous AC partition only for full-grid controls."""
    blocks = ac.design.load(held, fold)
    heads, stored = ac._load(held, ac._signature(old, blocks, missing))
    refs = ("AC", "ACoff")
    return (blocks["AC"], {k: heads[k] for k in refs},
            {i: {k: stored[i][k] for k in refs} for i in held})


def _controls(pred, reference):
    other = [0, 2, 3, 4]
    return dict(dup_AC=_error(pred["ADdup"], reference["AC"], "ADdup vs AC"),
                off_ACoff=_error(pred["ADoff"], reference["ACoff"], "ADoff vs ACoff"),
                unchanged_outputs=max(_error(pred[k][:, :, other], reference["ACoff"][:, :, other], k)
                                      for k in NAMES))


def _partition(held, y, fold, h, replay=False):
    ids = observe.training_indices(fold, held)
    t, f, z, missing = aa._features(held, fold)
    old = _digest(ids, y, fold, t, f, z, h, np.asarray(GRID))
    ac_block, reference, old_scores = _reference(held, fold, old, missing)
    blocks = design.load(held, fold)
    _error(blocks["ADdup"][:, :384], ac_block[:, :384], "AD vs AC diagonal")
    _error(blocks["ADdup"][:, 384:960]*np.sqrt(2.), ac_block[:, 384:], "ADdup vs AC cross block")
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
        errors.update(conditional_check.verify(*train, heads))
    control = dict.fromkeys(SAME, 0.)
    predictions = {}
    for i in (None, *held):
        if i is None:
            a, b, c, d, _, added = train
            ref = {"ACoff": _scores(np.column_stack((a, b, c, d)), *reference["ACoff"]),
                   "AC": _scores(np.column_stack((a, b, c, ac_block[ids], d)), *reference["AC"])}
        else:
            valid = fold == i
            a, b, c, d = t[valid], f[valid], z[valid], h[valid]
            added = {k: blocks[k][valid] for k in NAMES}
            ref = old_scores[i]
        pred = {}
        for name in NAMES:
            x = np.column_stack((a, b, c, added[name], d))
            w, bias = heads[name]
            scores = _scores(x, w, bias)
            if scores.shape != (6, len(x), 5) or not np.isfinite(scores).all():
                raise ValueError("Invalid AD scores")
            if i is not None and (cached or replay):
                check = np.stack([x @ u + v for u, v in zip(w, bias, strict=True)])
                saved = stored[i][name]
                errors["scores"] = max(errors["scores"], _error(scores, saved, "AD grid"),
                                       _error(check, saved, "AD grid replay"))
                if replay and len(held) == 1:
                    errors["probability"] = max(errors["probability"],
                                                aa._outer(name, i, fold, y, heads[name], saved))
            pred[name] = scores
            del x
        if i is not None:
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
            print("AD", held, round(perf_counter()-start, 1), max(row["controls"].values()), flush=True)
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
