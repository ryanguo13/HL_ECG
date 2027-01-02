"""Train or replay only AP grouped-fit partitions. Never fit on a replay or a cache hit."""

from itertools import combinations
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from . import allocation_check, allocation_design as design, allocation_solver as solver
from . import nested, observe, subspace_fit as aa, warp, warp_fit as al
from .allocation_solver import GRID, NAMES
from .enrichment_fit import _digest
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores
from .orientation_fit import _reference


AUDIT = PRIVATE / "allocation_heads"
SAME = ("off_AC", "base_AL", "unchanged_outputs", "duplicate_scores", "duplicate_penalty")


def _inputs():
    widths = {k: design.width(k) for k in NAMES}
    if (list(GRID) != allocation_check.CELLS or tuple(design.NAMES) != NAMES or tuple(design.CODES) != solver.FULL
            or tuple(allocation_check.WIDTHS) != NAMES
            or widths != allocation_check.WIDTHS
            or any(len(solver.LAYOUT[k]) != widths[k] or nested.options(k) != GRID for k in NAMES)):
        raise ValueError("AP design or grid drift")
    y, fold, h = al._inputs()
    warp.locked()
    return y, fold, h


def _signature(old, blocks, missing, missing_i):
    """Bind the AC training partition, all AP columns and the two independent fallbacks."""
    arrays = solver.validate(blocks, len(missing))
    if (missing.dtype != bool or missing.ndim != 1 or missing_i.dtype != bool
            or missing_i.shape != missing.shape or any(x[missing_i].any() for x in arrays)):
        raise ValueError("Nonzero or invalid AP fallback")
    return _digest(old, missing, missing_i, np.asarray(NAMES),
                   np.asarray([design.width(k) for k in NAMES]), *arrays)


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
            raise ValueError("AP training partition, observations or audit changed")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as saved:
                if set(saved.files) != {"coef", "bias", *(f"v{i}" for i in held)}:
                    raise ValueError("AP grid layout changed")
                heads[name] = saved["coef"], saved["bias"]
                for i in held:
                    predictions[i][name] = saved[f"v{i}"]
            if not np.array_equal(audit[name], _digest(*heads[name], *(predictions[i][name] for i in held))):
                raise ValueError("AP head or grid changed")
    return heads, predictions


def _al_reference(held, fold, ac_stamp, missing, blocks, support, observations=None):
    """AL is read only for control comparisons, never passed to the AP solver."""
    if observations is None:
        observations = al.design.load(held, fold), al.design.support(fold)
    prior, valid = observations
    if not np.array_equal(valid, support) or not np.array_equal(prior["AL"], blocks["APbase"]):
        raise ValueError("APbase observations or support differ from AL")
    stamp = al._signature(ac_stamp, prior, missing, ~support)
    heads, saved = al._load(held, stamp)
    return heads["AL"], {i: saved[i]["AL"] for i in held}


def _controls(pred, reference, same):
    other = [0, 1, 3]
    return dict(off_AC=_error(pred["APoff"], reference, "APoff vs AC"),
                base_AL=_error(pred["APbase"], same, "APbase vs AL"),
                unchanged_outputs=max(_error(pred[k][:, :, other], reference[:, :, other], k)
                                      for k in NAMES))


def _selections(fold, y):
    """Independently check all 35 outer choices after verifying every inner grid."""
    for name in NAMES:
        for outer in FOLDS:
            paths, targets = [], []
            for inner in FOLDS:
                if inner == outer:
                    continue
                key = observe.token(tuple(sorted((inner, outer))))
                with np.load(nested.GRID / name / (key + ".npz"), allow_pickle=False) as saved:
                    paths.append(saved[f"v{inner}"])
                targets.append(y[fold == inner])
            best, slope, offset, auc = allocation_check.selection(paths, targets)
            with np.load(nested.OOF / name / f"{outer}.npz", allow_pickle=False) as saved:
                if saved["best"].dtype.kind not in "iu" or not np.array_equal(saved["best"], best):
                    raise ValueError("AP inner grid selection drift for " + name)
                for key, expected in (("inner_auc", auc), ("slope", slope), ("offset", offset)):
                    _error(saved[key], expected, f"{name} outer {outer} {key}")


def _partition(held, y, fold, h, replay=False, observations=None, al_observations=None):
    ids = observe.training_indices(fold, held)
    t, f, z, missing = aa._features(held, fold)
    old = _digest(ids, y, fold, t, f, z, h, np.asarray(GRID))
    ac_block, reference, old_scores, ac_stamp = _reference(held, fold, old, missing)
    if observations is None:
        observations = design.load(held, fold), design.support(fold)
    blocks, support = observations
    if support.shape != fold.shape or support.dtype != bool:
        raise ValueError("Invalid AP support mask")
    missing_i = ~support
    stamp = _signature(ac_stamp, blocks, missing, missing_i)
    al_head, al_scores = _al_reference(held, fold, ac_stamp, missing, blocks, support, al_observations)
    added = {k: blocks[k][ids] for k in solver.FULL}
    # validate() checked these shared columns before taking training views.
    added.update(APq=added["AP"][:, :528], APr=blocks["APr"][ids], APoff=added["AP"][:, :0])
    train = t[ids], f[ids], z[ids], ac_block[ids], h[ids], y[ids], added
    cached = (AUDIT / (observe.token(held) + ".npz")).exists()
    if cached or replay:
        heads, stored = _load(held, stamp)
    else:
        with runtime_guard():
            heads = solver.solve(*train)
    errors = dict(scores=0., probability=0.)
    if replay:
        errors.update(allocation_check.verify(*train, heads))
    control = dict.fromkeys(SAME, 0.)
    predictions = {}
    for i in (None, *held):
        if i is None:
            a, b, c, d, e, _, added = train
            ref = _scores(np.column_stack((a, b, c, d, e)), *reference)
        else:
            valid = fold == i
            a, b, c, d, e = t[valid], f[valid], z[valid], ac_block[valid], h[valid]
            added = {k: blocks[k][valid] for k in NAMES}
            ref = old_scores[i]
            same = al_scores[i]
            if replay:
                # Validate archived held-out controls against their own heads as well.
                for arm, head, raw, label in (("APbase", al_head, same, "AL"), ("APoff", reference, ref, "AC")):
                    x = np.column_stack((a, b, c, d, added[arm], e))
                    errors["scores"] = max(errors["scores"], _error(_scores(x, *head), raw, f"{arm} vs {label}"))
                    del x
        pred = {}
        for name in NAMES:
            x = np.column_stack((a, b, c, d, added[name], e))
            if i is None and name == "APbase":
                # The full input was compared to AL row by row before any fitting.
                same = _scores(x, *al_head)
            w, bias = heads[name]
            scores = _scores(x, w, bias)
            if scores.shape != (6, len(x), 5) or not np.isfinite(scores).all():
                raise ValueError("Invalid AP scores")
            if name == "AP":
                for key, err in allocation_check.duplicate(x, w, bias, scores).items():
                    control[key] = max(control[key], err)
            if replay or (cached and i is not None):
                # Replay the six physical matrix products independently on training
                # rows as well. Only held-out scores are persisted.
                check = np.stack([x @ u + v for u, v in zip(w, bias, strict=True)])
                expected = scores if i is None else stored[i][name]
                errors["scores"] = max(errors["scores"], _error(check, expected, "AP grid replay"))
                if i is not None:
                    errors["scores"] = max(errors["scores"], _error(scores, expected, "AP grid"))
                if replay and i is not None and len(held) == 1:
                    errors["probability"] = max(errors["probability"],
                                                aa._outer(name, i, fold, y, heads[name], expected))
            pred[name] = scores
            del x
        if i is not None:
            predictions[i] = pred
        for key, err in _controls(pred, ref, same).items():
            control[key] = max(control[key], err)
    if not cached and not replay:
        _save(held, stamp, heads, predictions)
    return dict(held=list(held), train=len(ids), missing=int(missing.sum()), missing_i=int(missing_i.sum()),
                max_error=errors, controls=control)


def run(replay=False):
    start = perf_counter()
    expected = tuple(combinations(range(5), 1)) + tuple(combinations(range(5), 2))
    if tuple(FOLDS) != tuple(range(5)) or tuple(observe.PARTS) != expected:
        raise ValueError("Expected five outer and ten inner AP training partitions")
    with threadpool_limits(4):
        y, fold, h = _inputs()
        # All AP quantities precede fitting and depend on one waveform only.
        observations = design.load((FOLDS[0],), fold), design.support(fold)
        allocation_check.observations(observations[0])
        al_observations = al.design.load((FOLDS[0],), fold), al.design.support(fold)
        results = []
        for held in observe.PARTS:
            row = _partition(held, y, fold, h, replay, observations, al_observations)
            results.append(row)
            print("AP", held, round(perf_counter()-start, 1), max(row["controls"].values()), flush=True)
        if not replay:
            for name in NAMES:
                for i in FOLDS:
                    nested.finalize(name, i, fold, y)
            return
        _selections(fold, y)
        errors = {k: max(r["max_error"][k] for r in results) for k in ("ridge", "mean", "scores", "probability")}
        return dict(arms=len(NAMES), outer_heads=len(NAMES)*len(FOLDS), held_out_records=len(y),
                    training_partitions_checked=len(results), prediction_hashes_match=True,
                    selection_and_calibration_match=True, exact_zeros=True, partitions=results,
                    max_abs_error=errors, all_grid_max_abs_error={k: max(r["controls"][k] for r in results)
                                                                for k in SAME})
