"""Fit-only AE ranking changes on the same pairs and the same ECG endpoints."""

from fractions import Fraction

import numpy as np

from . import orientation
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .orientation_cases import CLASSES, MODELS
from .orientation_overlap import ARMS as TIMING
from .split import FOLDS

ARMS = ("AC", *TIMING, "AEamp", "AEsym", "AEskew")
TYPES = {"STTC": ["MI", "HYP", "CD"], "HYP": ["STTC", "MI", "CD"]}
GROUPS = {"STTC": ("STTC", "***"), "STTC_MI": ("STTC", "1**"),
          "HYP": ("HYP", "***"), "HYP_no_STTC": ("HYP", "0**"), "HYP_CD": ("HYP", "**1")}
BITS = np.array([32, 16, 8, 4, 2, 1], np.int8)
CODE = np.arange(64)
FLIP = ((CODE[:, None] & BITS) > 0).astype(int)
# Signed gains on AC-wrong half-pairs. Reverse on AC-right half-pairs.
CONTRASTS = {name: FLIP[:, j] for j, name in enumerate(ARMS[1:])}
CONTRASTS.update({"AE-" + name: FLIP[:, 0] - FLIP[:, j] for j, name in enumerate(ARMS[1:]) if j})
for prefix in ("111", "100"):
    joint = (CODE >> 3 == int(prefix, 2)).astype(int)
    CONTRASTS[prefix] = joint
    for j, name in enumerate(ARMS[-3:], 3):
        CONTRASTS[prefix + "_" + name] = joint * FLIP[:, j]
    for suffix in ("000", "001", "010", "011", "100", "101", "110", "111"):
        CONTRASTS[prefix + "_" + suffix] = (CODE == int(prefix + suffix, 2)).astype(int)

TRACK = ("AE", "AE-AEsort", "AE-AEpool", "AE-AEamp", "AE-AEsym", "AE-AEskew",
         "111", "100", "111_AEamp", "111_AEsym", "111_AEskew", "111_010",
         "100_AEamp", "100_AEsym", "100_AEskew")
BRIDGE = ("AE", "111", "AE-AEsym", "AE-AEskew")
META = dict(
    arms=list(ARMS), types=TYPES, groups={k: list(v) for k, v in GROUPS.items()},
    hist2="Axes positive type, negative type, AC-relative flip bits (arms after AC, MSB first), "
          "AC wrong/right. Each pair contributes two layers, positive score <= and < negative score.",
    ties="As hist2, last two axes replaced by arm. Ordinary pair counts.",
    changes="Positive = repair. A-B compares A to B. Other codes start from AC. "
            "111 or 100 selects the three timing bits, optional suffix selects a further flip "
            "or the exact remaining three bits. All endpoint arrays are positive then negative.",
    endpoints="Records touched, mixed directions, net positive, net negative, fixed x2, added x2, "
              "min and max net x2 including untouched records.",
    shared="For 111 vs 100, or STTC_MI negatives vs HYP_no_STTC positives then negatives: "
           "records touched in both, both positive, first positive second negative, "
           "first negative second positive, both negative, first and second net x2 on shared records. "
           "Mixed zero-net records count in shared support.")


def _select(pattern):
    if len(pattern) != 3 or set(pattern) - set("01*"):
        raise ValueError("Expected three companion bits or wildcards")
    return np.array([all(b == "*" or b == v for b, v in zip(pattern, f"{i:03b}", strict=True))
                     for i in range(8)])


def _panel(labels, scores, target):
    """Keep only changes in memory for endpoint work. The histogram includes stable pairs."""
    if (labels.shape != (len(labels), 5) or labels.dtype != bool or scores.shape != (len(labels), 7)
            or not np.isfinite(scores).all()):
        raise ValueError("Expected aligned binary labels and finite raw scores")
    truth = labels[:, CLASSES.index(target)]
    kind = labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ np.array([4, 2, 1])
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking support")
    hist = np.zeros((64, 128), np.int64)
    ties = np.zeros((64, len(ARMS)), np.int64)
    events = []
    for start in range(0, len(p), 128):
        pos = p[start:start+128]
        cells = 8*kind[pos, None] + kind[n]
        a, b = scores[pos, None], scores[n]
        i, j, k = np.nonzero(a == b)
        np.add.at(ties, (cells[i, j], k), 1)
        for test in (np.less_equal, np.less):
            wrong = test(a, b)
            ac = wrong[:, :, 0]
            flip = (wrong[:, :, 1:] != ac[:, :, None]) @ BITS
            slot = 128*cells + 2*flip + ~ac
            hist += np.bincount(slot.ravel(), minlength=hist.size).reshape(hist.shape)
            i, j = np.nonzero(flip)
            events.append(np.array([pos[i], n[j], flip[i, j], 2*ac[i, j]-1]))
    panel = dict(positive=np.bincount(kind[p], minlength=8).tolist(),
                 negative=np.bincount(kind[n], minlength=8).tolist(),
                 hist2=hist.reshape(8, 8, 64, 2).tolist(), ties=ties.reshape(8, 8, 7).tolist())
    return panel, np.concatenate(events, axis=1), kind


def _shared(a, b):
    both = (a.sum(1) > 0) & (b.sum(1) > 0)
    x, y = (v[both, 0] - v[both, 1] for v in (a, b))
    return [int(k) for k in (both.sum(), ((x > 0) & (y > 0)).sum(), ((x > 0) & (y < 0)).sum(),
                             ((x < 0) & (y > 0)).sum(), ((x < 0) & (y < 0)).sum(), x.sum(), y.sum())]


def _describe(a):
    net = a[:, 0] - a[:, 1]
    return [int(k) for k in ((a.sum(1) > 0).sum(), (a.min(1) > 0).sum(), (net > 0).sum(),
                             (net < 0).sum(), *a.sum(0), net.min(), net.max())]


def _endpoints(events, kind, pattern):
    member = _select(pattern)[kind]
    p, n, code, sign = events[:, member[events[0]] & member[events[1]]]
    # Aggregate by the original fold-local record before summarizing across strata.
    impact = {}
    for name in TRACK:
        value = CONTRASTS[name][code] * sign
        impact[name] = [np.stack([np.bincount(side[value == direction], minlength=len(kind))
                                  for direction in (1, -1)], axis=1) for side in (p, n)]
    counts = {k: [_describe(x) for x in sides] for k, sides in impact.items()}
    counts["shared"] = [_shared(a, b) for a, b in zip(impact["111"], impact["100"], strict=True)]
    return counts, impact


def _fold(labels, raw, outer):
    row = dict(outer=outer, endpoints={})
    focus = {}
    for target in TYPES:
        row[target], events, kind = _panel(labels, raw[:, :, CLASSES.index(target)].T, target)
        for group, (t, pattern) in GROUPS.items():
            if t == target:
                row["endpoints"][group], impact = _endpoints(events, kind, pattern)
                if group in ("STTC_MI", "HYP_no_STTC"):
                    focus[group] = impact
    row["cross_output"] = {k: [_shared(focus["STTC_MI"][k][1], side)
                               for side in focus["HYP_no_STTC"][k]] for k in BRIDGE}
    return row


def _mass(hist, contrast):
    coeff = CONTRASTS[contrast]
    return (hist[coeff > 0].sum(0) + hist[coeff < 0].sum(0)[::-1]).tolist()


def summary(report, group, contrast="AE", positive="***", negative="***"):
    """Use the selected cell's own denominator and its enclosing group's, separately."""
    target, pattern = GROUPS[group]
    mask = _select(pattern)
    sub = np.ix_(mask & _select(positive), mask & _select(negative))
    fixed, added, net, pairs, full = [], [], [], [], []
    for row in report["folds"]:
        h = np.asarray(row[target]["hist2"])
        hist = h[sub].sum((0, 1))
        a, b = _mass(hist, contrast)
        fixed.append(a/2)
        added.append(b/2)
        net.append((a-b)/2)
        pairs.append(int(hist.sum())//2)
        full.append(int(h[np.ix_(mask, mask)].sum())//2)

    def mean(denom):
        if not all(denom):
            return None
        return float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(FOLDS))

    return dict(fixed=sum(fixed), added=sum(added), net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(full))


def _public_hist(part):
    hist = np.zeros((64, 2), np.int64)
    for bits, count in part["rank2"].items():
        ac, *others = [bits[MODELS.index(k)] for k in ARMS]
        code = int("".join("1" if x != ac else "0" for x in others), 2)
        hist[code, int(ac == "0")] += count
    return hist


def _check_shared(row, a, b):
    touched, *signs, x, y = row
    if (min(signs) < 0 or not sum(signs) <= touched <= min(a[0], b[0])
            or signs[0]+signs[1] > a[2] or signs[2]+signs[3] > a[3]
            or signs[0]+signs[2] > b[2] or signs[1]+signs[3] > b[3]
            or not -a[5] <= x <= a[4] or not -b[5] <= y <= b[4]):
        raise ValueError("Invalid shared endpoint support")


def _joint_support(row):
    """Both marginals describe one population with axes STTC, MI, HYP, CD."""
    def records(target):
        return np.array([row[target][side] for side in ("negative", "positive")]).reshape(2, 2, 2, 2)

    sttc, hyp = records("STTC"), records("HYP")
    if not np.array_equal(sttc, hyp.transpose(1, 2, 0, 3)):
        raise ValueError("Different endpoint populations across outputs")


def check_public(report):
    """Rebuild the original half-pair and timing panels without private predictions."""
    prior, old = _read("orientation_cases"), _read("orientation_overlap")
    if (report["definitions"] != META or prior["models"] != list(MODELS)
            or old["flip_order"] != list(TIMING) or old["base"] != "AC"):
        raise ValueError("AE order or definitions changed")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        ends = row["endpoints"]
        if row["outer"] != i or set(ends) != set(GROUPS) or set(row["cross_output"]) != set(BRIDGE):
            raise ValueError("Changed fold or group")
        for target in TYPES:
            panel = row[target]
            p, n, h, ties = [np.asarray(panel[k]) for k in ("positive", "negative", "hist2", "ties")]
            if (any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, h, ties))
                    or p.shape != (8,) or n.shape != (8,) or h.shape != (8, 8, 64, 2)
                    or ties.shape != (8, 8, 7) or np.any(ties > (p[:, None]*n)[..., None])
                    or not np.array_equal(h.sum((2, 3)), 2*p[:, None]*n)):
                raise ValueError("Invalid cross-cell support or ties")
            for group, (t, pattern) in GROUPS.items():
                if t != target:
                    continue
                mask = _select(pattern)
                sub = np.ix_(mask, mask)
                hist = h[sub].sum((0, 1))
                part = prior["groups"][group]["patterns"][i]
                timing = {f"{j:03b}": x.tolist() for j, x in enumerate(hist.reshape(8, 8, 2).sum(1))}
                if (p[mask].sum() != part["positive"] or n[mask].sum() != part["negative"]
                        or not np.array_equal(hist, _public_hist(part))
                        or timing != old["groups"][group]["by_fold_half_counts"][i]
                        or ties[sub].sum((0, 1)).tolist() != [part["ties"][MODELS.index(k)] for k in ARMS]):
                    raise ValueError("Different AE paired outcomes or timing overlaps")
                counts = ends[group]
                sizes = [part["positive"], part["negative"]]
                if set(counts) != {*TRACK, "shared"} or any(len(v) != 2 for v in counts.values()):
                    raise ValueError("Changed endpoint contrasts")
                for key in TRACK:
                    for side, x in enumerate(counts[key]):
                        touched, mixed, win, lose, fixed, added, lo, hi = x
                        if (not 0 <= mixed <= touched <= sizes[side] or min(win, lose) < 0
                                or not touched-mixed <= win+lose <= touched
                                or not -2*sizes[1-side] <= lo <= 0 <= hi <= 2*sizes[1-side]
                                or (lo < 0) != (lose > 0) or (hi > 0) != (win > 0)
                                or [fixed, added] != _mass(hist, key)):
                            raise ValueError("Invalid endpoint counts")
                for args in zip(counts["shared"], counts["111"], counts["100"], strict=True):
                    _check_shared(*args)
        _joint_support(row)
        for k in BRIDGE:
            for v, b in zip(row["cross_output"][k], ends["HYP_no_STTC"][k], strict=True):
                _check_shared(v, ends["STTC_MI"][k][1], b)
            if sum(v[0] for v in row["cross_output"][k]) > ends["STTC_MI"][k][1][0]:
                raise ValueError("Double-counted STTC negative endpoints")


def analyze():
    folds = orientation.locked()
    y, fold = index()
    rows = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        if not labels.any(1).all():
            raise ValueError("Unlabeled ECG in grouped fit")
        raw, _ = _load(ARMS, i, labels.shape, folds)
        if any(folds[k][i]["chosen"] != [10, 10] for k in ARMS):
            raise ValueError("Different selected grid")
        rows.append(_fold(labels, raw, i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    publish("ae_pairs", analyze())
