"""Training and independent grid replay for AA. Data and heads stay in grouped fit."""

import json
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from policies.candidates.next_p.features import _p_power
from policies.candidates.next_v.features import _v_blocks
from . import constraint, enrichment, enrichment_fit as history, nested, observe, p_shards
from .enrichment_fit import _digest
from .morphology_fit import _error
from .split import FOLDS, PRIVATE
from .voltage_fit import _scores


NAMES = ("AA", "AAlow", "AAperm", "AAopen", "AAmi0", "AAhalf", "AAall", "AAoff")
BASES = ("AA", "AAlow", "AAperm", "AAhalf")
AUDIT = PRIVATE / "subspace_heads"
SAME = ("open_Vraw", "off_Vfull", "mi0_Vfull", "unchanged_outputs")


def _features(held, fold):
    strips = p_shards.read(held, fold)
    if not np.array_equal(strips.ids, np.arange(len(fold))):
        raise ValueError("Changed row order")
    ticks = strips.ticks
    v = np.empty((len(ticks), 816))
    for start in range(0, len(ticks), 512):
        sl = slice(start, start + 512)
        v[sl] = _v_blocks(("Vraw",), strips.Q[sl], strips.S[sl], ticks[sl], strips.prior, _p_power)["Vraw"]
    missing = (ticks < 200) | (ticks >= 980)
    if not np.isfinite(v).all() or np.any(v[missing]) or missing.sum() != 26:
        raise ValueError("Invalid AA support or fallback")
    return nested.t_matrix(held, fold), v[:, :408], v[:, 408:], missing


def _reference(held, arm):
    """Check the archived fit grid against the original V completion digest, including inner heads."""
    token = observe.token(held) + ".npz"
    with (np.load(history.AUDIT / token, allow_pickle=False) as meta,
          np.load(nested.GRID / arm / token, allow_pickle=False) as saved):
        grid = {f"v{i}": saved[f"v{i}"] for i in held}
        for k in ("coef", "bias"):
            grid[k] = saved[k] if len(held) == 1 else meta[arm + "_" + k]
        if not np.array_equal(meta[arm + "_sha256"], _digest(*(grid[k] for k in sorted(grid)))):
            raise ValueError("Changed grouped V control")
    return grid


def _controls(pred, raw, full):
    other = [0, 2, 3, 4]
    return dict(open_Vraw=_error(pred["AAopen"], raw, "AAopen"),
                off_Vfull=_error(pred["AAoff"], full, "AAoff"),
                mi0_Vfull=_error(pred["AAmi0"][:, :, 1], full[:, :, 1], "MI disabled"),
                unchanged_outputs=max(_error(pred[k][:, :, other], pred["AAopen"][:, :, other], k)
                                      for k in (*BASES, "AAmi0")))


def _save(held, stamp, heads, bases, diagnostics, predictions):
    token = observe.token(held) + ".npz"
    audit = dict(inputs=stamp, diagnostics=np.array(json.dumps(diagnostics, allow_nan=False)), **bases)
    for name in NAMES:
        w, b = heads[name]
        scores = {f"v{i}": predictions[i][name] for i in held}
        audit[name + "_digest"] = _digest(w, b, *scores.values())
        observe.save(nested.GRID / name / token, coef=w, bias=b, **scores)
    audit["evidence"] = _digest(*(audit[k] for k in sorted(audit)))
    observe.save(AUDIT / token, **audit)


def _load(held, stamp):
    token = observe.token(held) + ".npz"
    heads, predictions = {}, {i: {} for i in held}
    with np.load(AUDIT / token, allow_pickle=False) as audit:
        if (not np.array_equal(audit["inputs"], stamp)
                or not np.array_equal(audit["evidence"],
                                      _digest(*(audit[k] for k in sorted(audit) if k != "evidence")))):
            raise ValueError("Changed AA design or audit")
        for name in NAMES:
            with np.load(nested.GRID / name / token, allow_pickle=False) as f:
                heads[name] = (f["coef"], f["bias"])
                for i in held:
                    predictions[i][name] = f[f"v{i}"]
            digest = _digest(*heads[name], *(predictions[i][name] for i in held))
            if not np.array_equal(digest, audit[name + "_digest"]):
                raise ValueError("AA grid or head changed")
        return heads, {k: audit[k] for k in BASES}, json.loads(str(audit["diagnostics"])), predictions


def _outer(name, i, fold, y, head, scores):
    best, slope, offset, auc = nested.choose(name, i, fold, y)
    with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as saved:
        for k, expected in dict(best=best, slope=slope, offset=offset, inner_auc=auc, coef=head[0][best],
                                bias=head[1][best], scores=scores[best]).items():
            if not np.array_equal(saved[k], expected):
                raise ValueError("AA selection, coefficients or calibration changed: " + k)
        return _error(saved["prob"], expit(scores[best] * slope + offset), "AA probability")


def _partition(held, y, fold, h, replay):
    from . import subspace_solver as solver

    ids = observe.training_indices(fold, held)
    t, f, z, missing = _features(held, fold)
    signature = _digest(ids, y, fold, t, f, z, h, np.asarray(solver.GRID))
    train = t[ids], f[ids], z[ids], h[ids], y[ids]
    token = observe.token(held)
    cached = (AUDIT / (token + ".npz")).exists()
    if cached or replay:
        heads, bases, diag, stored = _load(held, signature)
    else:
        with runtime_guard():
            heads, bases, diag = solver.solve(*train)
    if set(heads) != set(NAMES) or set(bases) != set(BASES):
        raise ValueError("Incomplete AA partition")
    raw, full = (_reference(held, name) for name in ("Vraw", "Vfull"))
    errors = dict(scores=0., probability=0.)
    if replay:
        from .subspace_check import verify
        errors.update(verify(*train, heads, bases))
    control, predictions = dict.fromkeys(SAME, 0.), {}
    for i in held:
        valid = fold == i
        x = np.column_stack((t[valid], f[valid], z[valid], h[valid]))
        pred = {k: _scores(x, *heads[k]) for k in NAMES}
        if any(a.shape != (6, len(x), 5) or not np.isfinite(a).all() for a in pred.values()):
            raise ValueError("Invalid AA prediction")
        if cached or replay:
            for name in NAMES:
                w, b = heads[name]
                check = np.stack([x @ a + d for a, d in zip(w, b, strict=True)])
                errors["scores"] = max(errors["scores"], _error(check, stored[i][name], "AA grid"))
                if replay and len(held) == 1:
                    errors["probability"] = max(errors["probability"],
                                                _outer(name, i, fold, y, heads[name], stored[i][name]))
            pred = stored[i]
        for key, value in _controls(pred, raw[f"v{i}"], full[f"v{i}"]).items():
            control[key] = max(control[key], value)
        predictions[i] = pred
    if not cached and not replay:
        _save(held, signature, heads, bases, diag, predictions)
    return dict(held=list(held), train=len(ids), missing=int(missing.sum()), spectrum=diag,
                max_error=errors, controls=control)


def run(replay=False):
    from . import subspace_solver as solver
    if tuple(solver.NAMES) != NAMES or list(solver.GRID) != constraint.GRID:
        raise ValueError("AA design drift")
    start = perf_counter()
    with threadpool_limits(4):
        y, fold, h = history._inputs()
        enrichment.locked()
        results = []
        for held in observe.PARTS:
            row = _partition(held, y, fold, h, replay)
            results.append(row)
            print("AA", held, round(perf_counter() - start, 1), row["spectrum"]["rank"],
                  max(row["controls"].values()), flush=True)
        if not replay:
            for name in NAMES:
                for i in FOLDS:
                    nested.finalize(name, i, fold, y)
            return
        errors = {k: max(r["max_error"][k] for r in results) for k in ("ridge", "mean", "scores", "probability")}
        return dict(arms=len(NAMES), outer_heads=len(NAMES)*len(FOLDS), held_out_records=len(y),
                    training_partitions_checked=len(results), prediction_hashes_match=True,
                    selection_and_calibration_match=True, exact_zeros=True, partitions=results,
                    max_abs_error=errors, max_subspace_error=max(r["max_error"]["subspace"] for r in results),
                    all_grid_max_abs_error={k: max(r["controls"][k] for r in results) for k in SAME})
