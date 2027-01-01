"""Matched, within-fold review of shared fit false negatives. No new fitting."""

import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from .blocks import WIDTH, load_blocks
from .metrics import _groups
from .nested import OOF, t_matrix, verify_inputs
from .observe import index, training_indices
from .split import FOLDS, PRIVATE, PUBLIC

ARMS = {"HYP_CD": "A", "STTC_MI": "B", "MI_only": "C", "CD_other": "D"}
MODELS = ("T", *ARMS.values(), "E")


def _scale(train):
    """Constant columns may have nonzero floating-point std after centering."""
    scale = train.std(axis=0)
    scale[np.ptp(train, axis=0) == 0] = 0.
    return scale


def _read(name, outer, x, extra):
    with np.load(OOF / name / f"{outer}.npz", allow_pickle=False) as f:
        coef, bias = f["coef"], f["bias"]
        raw, prob, slope, offset = f["scores"], f["prob"], f["slope"], f["offset"]
    width = x.shape[1] + (0 if extra is None else extra.shape[1])
    if (coef.shape != (width, 5) or raw.shape != (len(x), 5) or prob.shape != raw.shape
            or any(a.shape != (5,) for a in (bias, slope, offset))
            or any(not np.isfinite(a).all() for a in (coef, bias, raw, prob, slope, offset))
            or (slope <= 0).any() or ((prob < 0) | (prob > 1)).any()):
        raise ValueError(f"Invalid outer predictions for {name}")
    replay = x @ coef[:x.shape[1]] + bias
    if extra is not None:
        replay += extra @ coef[x.shape[1]:]
    calibrated = expit(raw * slope + offset)
    if (not np.allclose(replay, raw, rtol=0, atol=1e-10)
            or not np.allclose(calibrated, prob, rtol=0, atol=1e-14)
            or not np.array_equal(calibrated > .5, prob > .5)):
        raise ValueError(f"Out-of-fold replay failed for {name}")
    return dict(coef=coef, scores=raw, prob=prob)


def _representative(pool, t_prob):
    ids = np.flatnonzero(pool)
    if not len(ids):
        return None
    margin = .5 - t_prob[ids]
    # Both middle order statistics are equally near an even pool's median.
    # Take the earliest fit row in a tie, without rounding the midpoint.
    middle = [(len(ids) - 1) // 2, len(ids) // 2]
    centers = np.partition(margin, middle)[middle]
    return int(ids[np.isin(margin, centers).argmax()])


def _nearest(x, scale, i, pool):
    ids = np.flatnonzero(pool)
    keep = scale > 0
    if not len(ids) or not keep.any():
        return None, None
    delta = (x[ids] - x[i])[:, keep] / scale[keep]
    rms = np.sqrt(np.square(delta).mean(axis=1))
    k = int(rms.argmin())
    return int(ids[k]), float(rms[k])


def _gap(x, extra, base, arm, i, j, c):
    dx = x[i] - x[j]
    t_gap = float(base["scores"][i, c] - base["scores"][j, c])
    arm_gap = float(arm["scores"][i, c] - arm["scores"][j, c])
    w = arm["coef"][:, c]
    old = float(dx @ w[:len(dx)])
    added = float((extra[i] - extra[j]) @ w[len(dx):])
    expected = [dx @ base["coef"][:, c], old + added]
    if not np.allclose([t_gap, arm_gap], expected, rtol=0., atol=1e-10):
        raise ValueError("Raw score gap did not reconstruct")
    return dict(t_gap=t_gap, refit_old=old, added=added, arm_gap=arm_gap,
                old_minus_t=old - t_gap, arm_minus_t=arm_gap - t_gap)


def _case(y, ids, x, scale, blocks, outputs, group):
    target, mask = _groups(y.astype(bool, copy=False))[group]
    c = SUPERCLASS_NAMES.index(target)
    name = ARMS[group]
    base = outputs["T"]
    prob = base["prob"][:, c]
    truth = y[:, c].astype(bool)
    missed = mask & truth & np.logical_and.reduce([outputs[k]["prob"][:, c] <= .5 for k in MODELS])
    tp, tn = mask & truth & (prob > .5), mask & ~truth & (prob <= .5)
    row = dict(shared_fn=int(missed.sum()), t_tp=int(tp.sum()), t_tn=int(tn.sum()),
               active_columns=int((scale > 0).sum()), fn=None, tp=None, tn=None, gap=None)
    i = _representative(missed, prob)
    if i is None:
        return row

    def record(r):
        return dict(fit_index=int(ids[r]), prob={k: float(outputs[k]["prob"][r, c]) for k in MODELS})

    row["fn"] = record(i)
    for role, pool in (("tp", tp), ("tn", tn)):
        j, distance = _nearest(x, scale, i, pool)
        if j is not None:
            row[role] = dict(**record(j), distance=distance)
            if role == "tp":
                row["gap"] = _gap(x, blocks[name], base, outputs[name], i, j, c)
    return row


def _median(values):
    # A single observation would disclose the individual value.
    return float(np.median(values)) if len(values) > 1 else None


def _summary(rows):
    gaps = [r["gap"] for r in rows if r["gap"] is not None]
    pairs = [r for r in rows if r["tp"] is not None and r["tn"] is not None]
    distances = {role: [r[role]["distance"] for r in rows if r[role] is not None]
                 for role in ("tp", "tn")}
    closer = [r["tp"]["distance"] - r["tn"]["distance"] for r in pairs]
    fields = ("t_gap", "refit_old", "added", "arm_gap", "old_minus_t", "arm_minus_t")
    median = {key: _median([g[key] for g in gaps]) for key in fields}
    median.update({role + "_rms": _median(ds) for role, ds in distances.items()})
    direction = {}
    for key in ("refit_old", "added", "old_minus_t", "arm_minus_t"):
        direction[key] = dict(positive=sum(g[key] > 0 for g in gaps),
                              negative=sum(g[key] < 0 for g in gaps),
                              zero=sum(g[key] == 0 for g in gaps))
    direction.update(closer_tp=sum(d < 0 for d in closer), closer_tn=sum(d > 0 for d in closer),
                     equally_close=sum(d == 0 for d in closer),
                     added_opposes_refit_old=sum(g["added"] * g["refit_old"] < 0 for g in gaps))
    totals = {key: sum(r[key] for r in rows) for key in ("shared_fn", "t_tp", "t_tn")}
    totals.update(selected=sum(r["fn"] is not None for r in rows), matched_tp=len(gaps),
                  matched_tn=len(distances["tn"]), matched_both=len(pairs))
    return dict(totals=totals, median=median, directions=direction)


def analyze():
    verify_inputs()
    y, fold = index()
    blocks = load_blocks(tuple(ARMS.values()))
    details = []
    for outer in FOLDS:
        ids = np.flatnonzero(fold == outer)
        matrix = t_matrix((outer,), fold)
        if matrix.shape != (len(y), 1895) or not np.isfinite(matrix).all():
            raise ValueError("Expected the outer T matrix")
        scale = _scale(matrix[training_indices(fold, (outer,))])
        x = matrix[ids]
        del matrix
        z = {name: blocks[name][ids] for name in ARMS.values()}
        if any(a.shape != (len(ids), WIDTH[k]) or not np.isfinite(a).all() for k, a in z.items()):
            raise ValueError("Invalid outer feature block")
        outputs = {k: _read(k, outer, x, z.get(k)) for k in MODELS}
        cases = {g: _case(y[ids], ids, x, scale, z, outputs, g) for g in ARMS}
        details.append(dict(outer=outer, groups=cases))
    public = {
        "models": list(MODELS), "arms": ARMS, "outer_folds": len(FOLDS),
        "selection": "Shared p <= 0.5 false negative nearest the median T margin in each group and fold.",
        "neighbors": "T-correct positives and negatives in that group and fold. RMS over T columns "
                     "scaled by outer training population std, excluding constants. Ties use fit order.",
        "gaps": "Raw FN minus matched TP. refit_old + added = arm_gap with the arm's own coefficients. "
                "Positive added favors the FN relative to the TP. Medians need at least two matches.",
        "groups": {g: _summary([r["groups"][g] for r in details]) for g in ARMS},
    }
    return public, details


def main():
    with threadpool_limits(1):
        public, details = analyze()
    for folder, result in ((PRIVATE, details), (PUBLIC, public)):
        path = folder / "neighbors.json"
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing neighbor audit changed in {folder}")
        if not path.exists():
            path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
