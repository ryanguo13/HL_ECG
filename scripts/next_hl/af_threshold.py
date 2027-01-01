"""Reconcile AF rank reversals with strict half-probability decisions on grouped fit."""

import numpy as np
from scipy.special import expit

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import alignment, observe
from .c_cube import publish
from .k_cases import _corners
from .metrics import _groups
from .nested import OOF
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS


GROUPS = ("HYP_no_STTC", "STTC_MI")
STATES = ("00", "01", "10", "11")
UPPER = (.01, .05, .1, .25, .5)


def _arm(name, i):
    with np.load(OOF / name / f"{i}.npz", allow_pickle=False) as d:
        raw, prob, slope, offset = (d[k] for k in ("scores", "prob", "slope", "offset"))
    if (not np.isfinite(slope).all() or not (slope > 0).all()
            or not np.allclose(expit(raw * slope + offset), prob, rtol=0, atol=2e-10)):
        raise ValueError("Nonmonotone or inconsistent calibration")
    cut = -offset / slope
    if not np.array_equal(raw > cut, prob > .5):
        raise ValueError("Raw and probability decisions differ")
    return raw, prob, cut


def _account(truth, scores, cuts):
    """Two endpoint states for each pair, with half credit for ties."""
    if not truth.any() or truth.all():
        raise ValueError("Empty ranking side")
    old, new = scores > cuts[:, None]
    states = 2 * old + new
    sides = {}
    for key, mask in (("positive", truth), ("negative", ~truth)):
        sides[key] = {}
        for code, state in enumerate(STATES):
            take = mask & (states == code)
            sides[key][state] = dict(n=int(take.sum()), raw_change_sum=float(
                (scores[1, take] - scores[0, take]).sum()))
    # The 4 x 4 cells are mutually exclusive, including pairs with two crossing records.
    counts = np.zeros((3, 16), dtype=np.int64)
    for start, loss in _loss_blocks(truth, scores):
        difference = loss[0] - loss[1]
        cell = 4 * states[truth][start:start + len(difference), None] + states[~truth][None, :]
        for k, weights in enumerate((np.maximum(difference, 0), np.maximum(-difference, 0),
                                     np.minimum(*loss))):
            counts[k] += np.bincount(cell.ravel(), weights.ravel(), minlength=16).astype(np.int64)
    return dict(cuts=cuts.tolist(), corners=_corners(truth, scores, cuts), **sides,
                **dict(zip(("fixed", "introduced", "shared"), (counts.reshape(3, 4, 4) / 2).tolist(),
                           strict=True)))


def _low(truth, scores, prob):
    """Fixed 00/00 pairs. Split by the original positive probability, never re-threshold."""
    below = (prob <= .5).all(axis=0)
    pos, neg = truth & below, ~truth & below
    p_scores, n_scores = scores[:, pos], scores[:, neg]
    # Axis zero is the head on the positive, then the head on the negative.
    d = p_scores[:, None, :, None] - n_scores[None, :, None, :]
    loss = (d < 0).astype(np.int8) + (d <= 0)
    delta = loss[0, 0] - loss[1, 1]
    positive = (loss[0, 0] - loss[1, 0] + loss[0, 1] - loss[1, 1]).sum(axis=1) / 4
    changed = delta.sum(axis=1) / 2
    bins = np.searchsorted(UPPER, prob[0, pos])
    result = []
    for k in range(len(UPPER)):
        take = bins == k
        net = changed[take]
        result.append(dict(n=int(take.sum()), fixed=float(np.maximum(delta[take], 0).sum()/2),
                           introduced=float(np.maximum(-delta[take], 0).sum()/2),
                           better=int((net > 0).sum()), worse=int((net < 0).sum()),
                           positive=float(positive[take].sum()),
                           negative=float((net - positive[take]).sum())))
    return result


def _validate(row, source):
    pos, neg = [[row[side][s]["n"] for s in STATES] for side in ("positive", "negative")]
    p0, p1, p2, _ = pos
    _, n1, n2, n3 = neg
    if (sum(pos) != source["positive"] or sum(neg) != source["negative"]
            or sum(pos) * sum(neg) != source["pairs"]):
        raise ValueError("Wrong support")
    joint = source["arms"]["AF"]["vs"]["AC"]
    for field, count in dict(wins=p1+n2, losses=p2+n1, both_wrong=p0+n3).items():
        if joint[field] != count:
            raise ValueError("Changed threshold decisions")
    for name, corner in (("AC", "old"), ("AF", "new")):
        if any(source["arms"][name][k] != row["corners"][corner][k] for k in ("fn", "fp")):
            raise ValueError("Changed threshold errors")
    tables = [np.asarray(row[k]) for k in ("fixed", "introduced", "shared")]
    for key, table in zip(("fixed", "introduced", "shared"), tables, strict=True):
        if (table.shape != (4, 4) or not np.all(table >= 0) or not np.all(table * 2 % 1 == 0)
                or table.sum() != joint[key]):
            raise ValueError("Inconsistent pair accounting")
    if np.any(sum(tables) > np.outer(pos, neg)):
        raise ValueError("Too many pairs in a state")
    bins = row["low_by_positive"]
    if (len(bins) != len(UPPER) or sum(b["n"] for b in bins) != p0
            or any(sum(b[k] for b in bins) != row[k][0][0] for k in ("fixed", "introduced"))
            or any(b["positive"] + b["negative"] != b["fixed"] - b["introduced"] for b in bins)):
        raise ValueError("Broken low-score decomposition")


def summarize(rows):
    stable = np.array([True, False, False, True])
    both = stable[:, None] & stable[None, :]
    keys = {"low": (0, 0), "high": (3, 3), "opposite": both & ~np.eye(4, dtype=bool),
            "crossing": ~both, "all": np.s_[:, :]}
    out = {}
    for key, indices in keys.items():
        sums, rates = [], []
        for row in rows:
            n = np.prod([sum(x["n"] for x in row[s].values()) for s in ("positive", "negative")])
            fixed, added = [np.asarray(row[k])[indices].sum() for k in ("fixed", "introduced")]
            sums.append([fixed, added])
            rates.append((fixed - added) / n)
        out[key] = dict(fixed=float(sum(x[0] for x in sums)), introduced=float(sum(x[1] for x in sums)),
                        net=[float(x-y) for x, y in sums], mean_contribution=float(np.mean(rates)))
    return out


def audit():
    alignment.locked()
    original = _read("alignment_cases")["groups"]
    y, fold = observe.index()
    panels = {k: [] for k in GROUPS}
    for i in FOLDS:
        arms = [_arm(name, i) for name in ("AC", "AF")]
        labels = y[fold == i].astype(bool)
        for group, panel in panels.items():
            target, keep = _groups(labels)[group]
            j = CLASSES.index(target)
            scores = np.stack([r[keep, j] for r, _, _ in arms])
            prob = np.stack([p[keep, j] for _, p, _ in arms])
            row = _account(labels[keep, j], scores, np.array([c[j] for _, _, c in arms]))
            row["low_by_positive"] = _low(labels[keep, j], scores, prob)
            _validate(row, original[group]["folds"][i])
            panel.append(row)
    return dict(order="AC,AF; state bits indicate p>0.5, rows positive, columns negative",
                states=list(STATES), upper_inclusive=list(UPPER), groups=panels,
                summary={k: summarize(v) for k, v in panels.items()})


if __name__ == "__main__":
    publish("af_threshold", audit())
