"""Train or replay only AL grouped-fit partitions. Never fit on a replay or a cache hit."""

from itertools import combinations
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from . import warp_check, warp_design as design, warp_solver as solver
from . import nested, observe, subspace_fit as aa, transfer, transfer_fit as ag
from .warp_solver import GRID, NAMES
from .enrichment_fit import _digest
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores
from .orientation_fit import _reference


AUDIT = PRIVATE / "warp_heads"
SAME = ("off_AC", "same_AG", "unchanged_outputs", "duplicate_scores", "duplicate_penalty")


def _inputs():
    widths = {k: design.width(k) for k in NAMES}
    if (tuple(design.NAMES) != NAMES or tuple(design.CODES) != solver.FULL
            or tuple(warp_check.WIDTHS) != NAMES
            or widths != warp_check.WIDTHS
            or any(len(solver.LAYOUT[k]) != widths[k] or nested.options(k) != GRID for k in NAMES)):
        raise ValueError("AL design or grid drift")
    y, fold, h = ag._inputs()
    transfer.locked()
    return y, fold, h


def _signature(old, blocks, missing, missing_i):
    """Bind the AC training partition, all AL columns and the two independent fallbacks."""
    arrays = solver.validate(blocks, len(missing))
    if (missing.dtype != bool or missing.ndim != 1 or missing_i.dtype != bool
            or missing_i.shape != missing.shape or any(x[missing_i].any() for x in arrays)):
        raise ValueError("Nonzero or invalid AL fallback")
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
            raise ValueError("AL training partition, observations or audit changed")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as saved:
                if set(saved.files) != {"coef", "bias", *(f"v{i}" for i in held)}:
                    raise ValueError("AL grid layout changed")
                heads[name] = saved["coef"], saved["bias"]
                for i in held:
                    predictions[i][name] = saved[f"v{i}"]
            if not np.array_equal(audit[name], _digest(*heads[name], *(predictions[i][name] for i in held))):
                raise ValueError("AL head or grid changed")
    return heads, predictions


def _ag_reference(held, fold, ac_stamp, missing, blocks, support, observations=None):
    """AG is read only for control comparisons, never passed to the AL solver."""
    if observations is None:
        observations = ag.design.load(held, fold), ag.design.support(fold)
    prior, valid = observations
    if not np.array_equal(valid, support) or not np.array_equal(prior["AG"], blocks["ALsame"]):
        raise ValueError("ALsame observations or support differ from AG")
    stamp = ag._signature(ac_stamp, prior, missing, ~support)
    heads, saved = ag._load(held, stamp)
    return heads["AG"], {i: saved[i]["AG"] for i in held}


def _controls(pred, reference, same):
    other = [0, 1, 3]
    return dict(off_AC=_error(pred["ALoff"], reference, "ALoff vs AC"),
                same_AG=_error(pred["ALsame"], same, "ALsame vs AG"),
                unchanged_outputs=max(_error(pred[k][:, :, other], reference[:, :, other], k)
                                      for k in NAMES))


def _partition(held, y, fold, h, replay=False, observations=None, ag_observations=None):
    ids = observe.training_indices(fold, held)
    t, f, z, missing = aa._features(held, fold)
    old = _digest(ids, y, fold, t, f, z, h, np.asarray(GRID))
    ac_block, reference, old_scores, ac_stamp = _reference(held, fold, old, missing)
    if observations is None:
        observations = design.load(held, fold), design.support(fold)
    blocks, support = observations
    if support.shape != fold.shape or support.dtype != bool:
        raise ValueError("Invalid AL support mask")
    missing_i = ~support
    stamp = _signature(ac_stamp, blocks, missing, missing_i)
    ag_head, ag_scores = _ag_reference(held, fold, ac_stamp, missing, blocks, support, ag_observations)
    added = {k: blocks[k][ids] for k in solver.FULL}
    # validate() checked these shared columns before taking training views.
    added.update(ALq=added["AL"][:, :192], ALr=added["AL"][:, 192:], ALoff=added["AL"][:, :0])
    train = t[ids], f[ids], z[ids], ac_block[ids], h[ids], y[ids], added
    cached = (AUDIT / (observe.token(held) + ".npz")).exists()
    if cached or replay:
        heads, stored = _load(held, stamp)
    else:
        with runtime_guard():
            heads = solver.solve(*train)
    errors = dict(scores=0., probability=0.)
    if replay:
        errors.update(warp_check.verify(*train, heads))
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
            same = ag_scores[i]
        pred = {}
        for name in NAMES:
            x = np.column_stack((a, b, c, d, added[name], e))
            if i is None and name == "ALsame":
                # The full input was compared to AG row by row before any fitting.
                same = _scores(x, *ag_head)
            w, bias = heads[name]
            scores = _scores(x, w, bias)
            if scores.shape != (6, len(x), 5) or not np.isfinite(scores).all():
                raise ValueError("Invalid AL scores")
            if name == "ALsame":
                for key, err in warp_check.duplicate(x, w, bias, scores).items():
                    control[key] = max(control[key], err)
            if replay or (cached and i is not None):
                # Replay the six physical matrix products independently on training
                # rows as well. Only held-out scores are persisted.
                check = np.stack([x @ u + v for u, v in zip(w, bias, strict=True)])
                expected = scores if i is None else stored[i][name]
                errors["scores"] = max(errors["scores"], _error(check, expected, "AL grid replay"))
                if i is not None:
                    errors["scores"] = max(errors["scores"], _error(scores, expected, "AL grid"))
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
        raise ValueError("Expected five outer and ten inner AL training partitions")
    with threadpool_limits(4):
        y, fold, h = _inputs()
        # All AL quantities precede fitting and depend on one waveform only.
        observations = design.load((FOLDS[0],), fold), design.support(fold)
        ag_observations = ag.design.load((FOLDS[0],), fold), ag.design.support(fold)
        results = []
        for held in observe.PARTS:
            row = _partition(held, y, fold, h, replay, observations, ag_observations)
            results.append(row)
            print("AL", held, round(perf_counter()-start, 1), max(row["controls"].values()), flush=True)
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
