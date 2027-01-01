"""AC to AD on the same fit pairs, with matched controls and shared endpoints."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import conditional, conditional_cases as cases, conditional_overlap as overlap
from .aa_endpoints import NEAR, _labels
from .aa_matched import _bins
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS

ARMS = ("AC", "AD", *overlap.ORDER)
TYPES = {format(i, "03b"): "+".join(k for b, k in ((2, "STTC"), (1, "CD"), (4, "HYP")) if i & b)
         for i in range(1, 8)}
HYP = tuple(k for k in TYPES if k[0] == "1")
PANELS = {"MI_only": tuple(TYPES), cases.HYP_NEG: HYP, "MI_norm": ("NORM",)}
ENDPOINTS = {**PANELS, "110": ("110",), "111": ("111",)}
CONTROLS = {"hyp": HYP, "rest": tuple(TYPES)[:3], "norm": ("NORM",)}
SWAPS = (("010", "110"), ("011", "111"))
META = dict(arms=list(ARMS), types=TYPES, near=NEAR,
            hist2="Index by five AC-relative change bits, MSB first in arms[1:] order. "
                  "Columns AC wrong/right. Each pair contributes two layers, <= and <.",
            incident2="AD then AD+mean+cov joint changes. Each has positive then negative sides. "
                      "Columns endpoints touched, both directions, positive net, negative net, "
                      "gross wins x2, gross losses x2, worst net x2, best net x2.",
            matching="Same fold, positive, signed AC band of width .005 (upper absolute bound inclusive). "
                     "Average within cell then over common strata then positives. Control rows match "
                     "AD+mean+cov joint change vs all three stable within exact negative type. "
                     "Swap rows compare without/with HYP at fixed STTC and CD.",
            means="Rows in comparison order. AC margin, AD margin change, AC loss, net gains "
                  "AD, ADshift and ADnoD. Half loss for ties. Unweighted net2 is AD vs AC.")


def _sides(labels):
    pos, neg = _labels(labels)
    types = labels[:, [4, 2, 3]] @ np.array([4, 2, 1])
    cells = {k: (pos["only"], (neg["hyp"] | neg["rest"]) & (types == int(k, 2))) for k in TYPES}
    return {**cells, "NORM": (labels[:, 1], neg["norm"])}


def _cell(scores, p, n):
    """Each half layer follows its own AC sign, even for ties between tied arms."""
    if not len(p) or not len(n):
        raise ValueError("Empty pair support")
    gaps = scores[p, None] - scores[n]
    hist = np.zeros((32, 2), np.int64)
    # Side x record x (AD, AD+mean+cov) x (repair, regression).
    ends = [np.zeros((len(ids), 2, 2), np.int64) for ids in (p, n)]
    for wrong in (gaps <= 0, gaps < 0):
        ac = wrong[:, :, 0]
        flips = (wrong[:, :, 1:] != ac[:, :, None]) @ np.array([16, 8, 4, 2, 1], np.int8)
        hist += np.bincount((2*flips + ~ac).ravel(), minlength=64).reshape(32, 2)
        for j, mask in enumerate((flips >= 16, flips >= 28)):
            for side, state in enumerate((ac, ~ac)):
                hits = mask & state
                ends[0][:, j, side] += hits.sum(1)
                ends[1][:, j, side] += hits.sum(0)
    a, b = np.nonzero(abs(gaps[:, :, 0]) <= NEAR)
    cell = dict(positive=len(p), negative=len(n), hist2=hist.tolist(),
                ties=(gaps == 0).sum((0, 1)).tolist())
    return cell, ends, (p[a], n[b], gaps[a, b])


def _incident(parts):
    # Positives are repeated in the disjoint abnormal-negative cells, negatives are not.
    positive = sum(a for a, _ in parts)
    negative = np.vstack([b for _, b in parts])

    def describe(x):
        delta = x[:, 0] - x[:, 1]
        return [int(v) for v in ((x.sum(1) > 0).sum(), (x.min(1) > 0).sum(),
                                 (delta > 0).sum(), (delta < 0).sum(),
                                 *x.sum(0), delta.min(), delta.max())]

    return [[describe(x[:, j]) for x in (positive, negative)] for j in range(2)]


def _match(p, n, gaps, kind, role):
    """Keep both sides in each stratum. Never choose one neighbor or reuse a pair."""
    if not len(p):
        raise ValueError("No matching support")
    key = np.column_stack((p, kind, _bins(gaps[:, 0])))
    strata, idx = np.unique(key, axis=0, return_inverse=True)
    slot = 2*idx + role
    count = np.bincount(slot, minlength=2*len(strata)).reshape(-1, 2)
    common = count.min(1) > 0
    if not common.any():
        raise ValueError("No common strata")
    ids, inverse, freq = np.unique(strata[common, 0], return_inverse=True, return_counts=True)
    loss = (gaps < 0) + .5*(gaps == 0)
    gains = loss[:, :1] - loss[:, [1, 4, 5]]
    values = np.column_stack((gaps[:, 0], gaps[:, 1]-gaps[:, 0], loss[:, 0], gains))
    sums = np.zeros((*count.shape, values.shape[1]))
    np.add.at(sums.reshape(-1, values.shape[1]), slot, values)
    averaged = sums[common] / count[common, :, None]
    means = (averaged / freq[inverse, None, None]).sum(0) / len(ids)
    return dict(positives=len(ids), negatives=len(np.unique(n[common[idx]])), strata=int(common.sum()),
                eligible=count.sum(0).tolist(), pairs=count[common].sum(0).tolist(),
                net2=(2*sums[common, :, 3].sum(0)).astype(int).tolist(), means=means.round(10).tolist())


def _matches(near):
    def pool(keys, direction=None):
        p, n, d = (np.concatenate(x) for x in zip(*(near[k] for k in keys), strict=True))
        kind = np.repeat(np.arange(len(keys)), [len(near[k][0]) for k in keys])
        if direction is None:
            return _match(p, n, d, np.zeros_like(kind), kind)
        # A signed AC band cannot contain both correct and incorrect strict AC orders.
        # Compare repairs with common errors and regressions with common successes.
        start = d[:, 0] < 0 if direction == "repair" else d[:, 0] > 0
        changed = np.sign(d[:, 1:4]) != np.sign(d[:, :1])
        use = start & (d[:, 1:4] != 0).all(1) & (changed.all(1) | ~changed.any(1))
        return _match(p[use], n[use], d[use], kind[use], (~changed[use, 0]).astype(int))

    out = {name: {d: pool(keys, d) for d in ("repair", "regression")} for name, keys in CONTROLS.items()}
    return out, {b: pool((a, b)) for a, b in SWAPS}


def _fold(labels, scores, i):
    if scores.shape != (len(labels), len(ARMS)) or not np.isfinite(scores).all():
        raise ValueError("Expected aligned finite scores")
    cells, ends, near = {}, {}, {}
    for k, (p, n) in _sides(labels).items():
        cells[k], ends[k], near[k] = _cell(scores, np.flatnonzero(p), np.flatnonzero(n))
    incident = {k: _incident([ends[v] for v in keys]) for k, keys in ENDPOINTS.items()}
    controls, swaps = _matches(near)
    return dict(outer=i, cells=cells, incident2=incident, controls=controls, swaps=swaps)


def _public_hist(part):
    """Independent projection from the original error bitmap in its published arm order."""
    hist = np.zeros((32, 2), np.int64)
    for bits, mass in part["rank2"].items():
        ac, *arms = [bits[cases.MODELS.index(k)] for k in ARMS]
        index = int("".join("1" if b != ac else "0" for b in arms), 2)
        hist[index, int(ac == "0")] += mass
    return hist


def _check_match(row, direction=None):
    p, n, s = (row[k] for k in ("positives", "negatives", "strata"))
    counts, before, net = (np.asarray(row[k]) for k in ("pairs", "eligible", "net2"))
    means = np.asarray(row["means"])
    if (any(v.shape != (2,) or v.dtype.kind != "i" for v in (counts, before, net))
            or not 0 < p <= s <= min(counts) or not 0 < n <= sum(counts) <= n*p
            or np.any(before < counts) or np.any(abs(net) > 2*counts)
            or means.shape != (2, 6) or not np.isfinite(means).all()
            or np.max(abs(means[:, 0])) > NEAR or np.ptp(means[:, 0]) > .0050000001
            or np.ptp(means[:, 2]) or not 0 <= means[0, 2] <= 1
            or np.any(abs(means[:, 2:3] - means[:, 3:] - .5) > .50000000011)):
        raise ValueError("Invalid matched support or means")
    if direction:
        loss = int(direction == "repair")
        gain = 2*loss - 1
        if (means[0, 2] != loss or means[:, 3].tolist() != [gain, 0]
                or net.tolist() != [2*counts[0]*gain, 0]):
            raise ValueError("Incorrect matched changes or controls")


def check_public(report):
    """Reconcile all six-arm outcomes, exposures and ties without private OOF scores."""
    if report["definitions"] != META:
        raise ValueError("Changed AD pair definitions")
    prior = _read("conditional_cases")
    original = _read("conditional_overlap")["groups"]
    if prior["models"] != list(cases.MODELS) or _read("conditional_overlap")["order"] != list(overlap.ORDER):
        raise ValueError("Different reference order")
    for i, row, old in zip(FOLDS, report["folds"], _read("v_cells")["partitions"], strict=True):
        cells = row["cells"]
        if (row["outer"] != i or set(cells) != {*TYPES, "NORM"} or set(row["controls"]) != set(CONTROLS)
                or set(row["incident2"]) != set(ENDPOINTS) or set(row["swaps"]) != {b for _, b in SWAPS}):
            raise ValueError("Changed AC to AD panel")
        for k, cell in cells.items():
            a, b = cell["positive"], cell["negative"]
            hist, ties = np.asarray(cell["hist2"]), np.asarray(cell["ties"])
            if (min(a, b) <= 0 or hist.shape != (32, 2) or hist.dtype.kind != "i" or hist.min() < 0
                    or hist.sum() != 2*a*b or ties.shape != (6,) or ties.dtype.kind != "i"
                    or ties.min() < 0 or ties.max() > a*b or k in TYPES and old[TYPES[k]]["negative"] != b):
                raise ValueError("Invalid negative type support, ties or histogram")
        for group, keys in ENDPOINTS.items():
            hist = np.sum([cells[k]["hist2"] for k in keys], axis=0)
            n = sum(cells[k]["negative"] for k in keys)
            p = cells[keys[0]]["positive"]
            if group in PANELS:
                part = prior["groups"][group]["patterns"][i]
                match = original[group]["folds"][i]
                changed = {format(j-16, "04b"): hist[j].tolist() for j in range(16, 32) if hist[j].sum()}
                if (any(cells[k]["positive"] != part["positive"] for k in keys)
                        or n != part["negative"] or not np.array_equal(hist, _public_hist(part))
                        or match != dict(outer=i, pairs=p*n, cells2=changed)
                        or np.sum([cells[k]["ties"] for k in keys], axis=0).tolist()
                        != [part["ties"][cases.MODELS.index(k)] for k in ARMS]):
                    raise ValueError("Pairs disagree with released cases or overlap")
            for start, sides in zip((16, 28), row["incident2"][group], strict=True):
                for size, values in zip((p, n), sides, strict=True):
                    touched, mixed, win, lose, fixed, added, low, high = values
                    if (not 0 <= mixed <= touched <= size or not touched-mixed <= win+lose <= touched
                            or min(win, lose) < 0 or not -2*p*n/size <= low <= high <= 2*p*n/size
                            or (low < 0) != (lose > 0) or (high > 0) != (win > 0)
                            or hist[start:].sum(0).tolist() != [fixed, added]):
                        raise ValueError("Shared endpoint counts disagree")
        for name in CONTROLS:
            for direction in ("repair", "regression"):
                _check_match(row["controls"][name][direction], direction)
        for _, key in SWAPS:
            _check_match(row["swaps"][key])


def summary(report, keys, slots=slice(16, 32)):
    """Pooled repair counts and mean within-fold rate change use different denominators."""
    fixed, added, denominators = [], [], []
    for row in report["folds"]:
        hist = np.sum([row["cells"][key]["hist2"] for key in keys], axis=0)
        a, b = hist[slots].reshape(-1, 2).sum(0)
        fixed.append(int(a))
        added.append(int(b))
        denominators.append(int(hist.sum()) // 2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]
    rates = [Fraction(x, 2*d) for x, d in zip(net, denominators, strict=True)]
    return dict(fixed=sum(fixed)/2, added=sum(added)/2, pairs=denominators,
                net=[x/2 for x in net], delta=float(sum(rates)/len(FOLDS)))


def analyze():
    folds = conditional.locked()
    y, fold = index()
    rows = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(ARMS, i, labels.shape, folds)
        if any(folds[k][i]["chosen"] != [10., 10.] for k in ARMS):
            raise ValueError("Different selected grid")
        rows.append(_fold(labels, raw[:, :, 1].T, i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ad_pairs", analyze())
