"""Grouped fit only. Reconcile AA half-pairs, endpoint trade-offs and fixed-head deletions."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from . import subspace, subspace_tie
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .observe import index
from .occupancy_sensitivity import _endpoint
from .order_ledger import _read
from .split import FOLDS
from .subspace_tie import ARMS, GROUPS, HYP_NEG, KEYS
from .trajectory_pairs import _sum_counts

POS = ("only", "other")
NEG = ("norm", "hyp", "rest", "mixed")
CELLS = {p + "/" + n: ((p,), (n,)) for p, n in product(POS, NEG)}
VIEWS = {**CELLS, "MI": (POS, NEG), "MI_only": (POS[:1], ("hyp", "rest")),
         "MI_norm": (POS, ("norm",))}
SIDES = ("positive", "negative")
VERSUS = ("AA-AAmi0", "AAperm-AAmi0", "AA-AAperm")
NEAR = .02
SIGNS = {"+": 1, "0": 0, "-": -1}


def _key(name):
    return "only/hyp" if name == HYP_NEG else name


def _comparisons(name):
    return VERSUS if name in {_key(g) for g in GROUPS} else VERSUS[-1:]


def _labels(y):
    if y.ndim != 2 or y.shape[1] != 5 or y.dtype != bool or not y.any(axis=1).all():
        raise ValueError("Expected complete binary labels")
    norm, mi, sttc, cd, hyp = y.T
    other = sttc | cd | hyp
    pos = dict(only=mi & ~norm & ~other, other=mi & (norm | other))
    neg = dict(norm=~mi & norm & ~other, hyp=~mi & ~norm & hyp,
               rest=~mi & ~norm & ~hyp, mixed=~mi & norm & other)
    return pos, neg


def _cell(a, b):
    """Positive and negative raw MI scores in AAmi0, AA, AAperm order."""
    left, right = a[:, :, None], b[:, None, :]
    cost = (left < right).astype(np.int8)
    cost += left <= right
    near = np.abs(left[0] - right[0]) <= NEAR

    def layers(c):
        return (_histogram(c > 0) + _histogram(c > 1)).tolist()

    return dict(full=layers(cost), near=layers(cost[:, near]), ties=(cost == 1).sum((1, 2)).tolist())


def _joint(norm, hyp):
    """Intersect signed endpoint changes on the same positive before pooling."""
    result = {}
    for x, z in product(SIGNS, repeat=2):
        mask = (np.sign(norm) == SIGNS[x]) & (np.sign(hyp) == SIGNS[z])
        result[x + z] = dict(n=int(mask.sum()), norm=int(norm[mask].sum()) / 2,
                             hyp=int(hyp[mask].sum()) / 2)
    return result


def _partition(y, scores):
    pos, neg = _labels(y)
    if scores.shape != (len(ARMS), len(y)) or not np.isfinite(scores).all():
        raise ValueError("Expected aligned finite scores")
    cells = {p + "/" + n: _cell(scores[:, a], scores[:, b])
             for p, a in pos.items() for n, b in neg.items()}
    # Independent order statistics for the two endpoints. Never count a row
    # twice within a view, even when it occurs in several component cells.
    hist, paired = {}, {}
    for name, (pp, nn) in VIEWS.items():
        a, b = np.logical_or.reduce([pos[p] for p in pp]), np.logical_or.reduce([neg[n] for n in nn])
        keep = a | b
        truth = a[keep]
        base, aa, perm = (_endpoint(truth, r[keep]) for r in scores)
        changes = (base - aa, base - perm, perm - aa)
        if name in CELLS and nn[0] in ("norm", "hyp"):
            paired[name] = changes[-1][truth]
        hist[name] = {}
        for k, delta in zip(VERSUS, changes, strict=True):
            if k in _comparisons(name):
                hist[name][k] = {s: {str(v): count for v, count in sorted(Counter(delta[m].tolist()).items())}
                                 for s, m in zip(SIDES, (truth, ~truth), strict=True)}
    return dict(positive={k: int(v.sum()) for k, v in pos.items()},
                negative={k: int(v.sum()) for k, v in neg.items()},
                mi_with_norm=int((y[:, 0] & y[:, 1]).sum()), cells=cells, hist2=hist,
                joint={p: _joint(paired[p + "/norm"], paired[p + "/hyp"]) for p in POS})


def _row(part, name):
    pp, nn = VIEWS[name]
    positive = sum(part["positive"][p] for p in pp)
    negative = sum(part["negative"][n] for n in nn)
    cells = [part["cells"][p + "/" + n] for p, n in product(pp, nn)]
    groups = {}
    for key, size in (("full", 8), ("near", 8), ("ties", 3)):
        a = np.array([c[key] for c in cells])
        if a.shape != (len(cells), size) or a.dtype.kind not in "iu" or np.any(a < 0):
            raise ValueError("Invalid half-pair histogram")
        groups[key] = a.sum(axis=0)
    full, near, ties = groups["full"], groups["near"], groups["ties"]
    pairs = positive * negative
    if full.sum() != 2 * pairs or near.sum() % 2 or np.any(near > full):
        raise ValueError("Invalid support or near subset")
    for bit, count in zip((4, 2, 1), ties, strict=True):
        err = full[np.arange(8) & bit != 0].sum()
        if count > min(err, 2 * pairs - err) or (err - count) % 2:
            raise ValueError("Inconsistent ties")

    def decode(hist):
        return dict(zip(KEYS, (hist / 2).tolist(), strict=True))

    return dict(positive=positive, negative=negative, pairs=pairs,
                full=decode(full), near=decode(near), ties=dict(zip(ARMS, ties.tolist(), strict=True)))


def _nets(counts):
    common = counts["both_fixed"] - counts["both_added"]
    aa = common + counts["aa_fixed"] - counts["aa_added"]
    perm = common + counts["perm_fixed"] - counts["perm_added"]
    return dict(zip(VERSUS, (aa, perm, aa - perm), strict=True))


def _hist(part, name, comparison, side, row):
    bins = part["hist2"][name][comparison][side]
    h = Counter({int(k): n for k, n in bins.items()})
    mass = _nets(row["full"])[comparison]
    if (not h or len(h) != len(bins) or any(type(n) is not int or n < 1 for n in h.values())
            or h.total() != row[side] or max(map(abs, h)) > 2 * row["pairs"] // row[side]
            or sum(k * n for k, n in h.items()) != 2 * mass):
        raise ValueError("Endpoint histogram disagrees with pair counts")
    return h


def _profile(h):
    return dict(better=sum(n for k, n in h.items() if k > 0), same=h[0],
                worse=sum(n for k, n in h.items() if k < 0),
                gains=sum(k * n for k, n in h.items() if k > 0) / 2,
                losses=-sum(k * n for k, n in h.items() if k < 0) / 2)


def _delete(rows, hist):
    """Remove one incident net and all its pairs. Only its own fold changes."""
    net2 = [int(2 * _nets(row["full"])[VERSUS[-1]]) for row in rows]
    rates = [Fraction(n, 2 * row["pairs"]) for n, row in zip(net2, rows, strict=True)]
    original = sum(rates) / len(rows)
    result = dict(delta=float(original))
    for side in SIDES:
        counts = Counter()
        for row, h, n, rate in zip(rows, hist[side], net2, rates, strict=True):
            if row[side] < 2:
                raise ValueError("Deletion would empty a class")
            remaining = row["pairs"] - row["pairs"] // row[side]
            for value, frequency in h.items():
                delta = original + (Fraction(n - value, 2 * remaining) - rate) / len(rows)
                counts[delta] += frequency
        result[side] = dict(n=counts.total(), minimum=float(min(counts)), maximum=float(max(counts)),
                            reversed=sum(n for d, n in counts.items() if d * original < 0), tied=counts[0])
    return result


def _check_joint(part):
    for p in POS:
        for i, key in enumerate(("norm", "hyp")):
            name = p + "/" + key
            ref = _profile(_hist(part, name, VERSUS[-1], "positive", _row(part, name)))
            panel = part["joint"][p]
            if set(panel) != {a + b for a, b in product(SIGNS, repeat=2)}:
                raise ValueError("Invalid joint signs")
            for sign, field in zip(("+", "0", "-"), ("better", "same", "worse"), strict=True):
                cells = [r for k, r in panel.items() if k[i] == sign]
                if (sum(r["n"] for r in cells) != ref[field]
                        or sum(r[key] for r in cells) != {"+": ref["gains"], "-": -ref["losses"], "0": 0}[sign]
                        or any(type(r["n"]) is not int or r["n"] < 0
                               or np.sign(r[key]) != (SIGNS[sign] if r["n"] else 0)
                               for r in cells)):
                    raise ValueError("Joint endpoint margins differ")


def _summarize(parts):
    for part in parts:
        _check_joint(part)
    all_pairs = [_row(part, "MI")["pairs"] for part in parts]
    views = {}
    for name in VIEWS:
        rows = [_row(part, name) for part in parts]
        row = _sum_counts(rows)
        row["net"] = _nets(row["full"])
        row["near_net"] = _nets(row["near"])
        row["mi_contribution"] = float(sum(Fraction(_nets(r["full"])[VERSUS[-1]]) / d
                                           for r, d in zip(rows, all_pairs, strict=True)) / len(parts))
        row["endpoints"] = {}
        for comparison in _comparisons(name):
            hist = {side: [_hist(p, name, comparison, side, r) for p, r in zip(parts, rows, strict=True)]
                    for side in SIDES}
            row["endpoints"][comparison] = {k: _profile(sum(v, Counter())) for k, v in hist.items()}
            if comparison == VERSUS[-1]:
                row["delete"] = _delete(rows, hist)
        views[name] = row
    joint = _sum_counts([p["joint"] for p in parts])
    return dict(views=views, joint=joint)


def check_public(report):
    """Reconstruct every deletion from signed frequency tables, without private rows."""
    cases = _read("subspace_cases")
    locked = subspace_tie.analyze(cases, _read("grouped_subspace"))
    supports = _read("p_cells")["partitions"]
    parts = report["partitions"]
    if report["models"] != list(ARMS) or report["near_limit"] != NEAR:
        raise ValueError("Different model order or near-score band")
    for i, p, old in zip(FOLDS, parts, supports, strict=True):
        pos, neg = p["positive"], p["negative"]
        if (p["outer"] != i or p["mi_with_norm"] != old["mi_with_norm"]
                or pos != dict(only=old["positive"]["only"], other=old["positive"]["other"])
                or (neg["norm"], neg["mixed"], neg["hyp"] + neg["rest"]) !=
                tuple(old["negative"][k] for k in ("norm_only", "norm_mixed", "non_norm"))):
            raise ValueError("MI label supports differ")
        for group in GROUPS:
            row = _row(p, _key(group))
            ref = locked["groups"][group]["folds"][i]
            pattern = cases["groups"][group]["patterns"][i]
            if (any(row[k] != pattern[k] for k in SIDES) or row["pairs"] != ref["pairs"]
                    or any(row["full"][k] != ref[k] for k in KEYS)
                    or any(row["ties"][k] != pattern["ties"][cases["models"].index(k)] for k in ARMS)):
                raise ValueError("Public half-pairs or denominators changed")
    if report["summary"] != _summarize(parts):
        raise ValueError("Changed endpoint or deletion summary")


def analyze():
    rows = subspace.locked()
    y, fold = index()
    parts = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(ARMS, i, labels.shape, rows)
        parts.append(dict(outer=i, **_partition(labels, raw[:, :, 1])))
    report = dict(models=list(ARMS), near_limit=NEAR, partitions=parts, summary=_summarize(parts),
                  definitions=dict(
                      scope="仅分组 fit。五折内比较 MI 原分，同分半错。每项差值按前者减后者，正为改善。",
                      cells="阳性按仅 MI 和其余 MI 分。阴性按单标 NORM、无 NORM 带 HYP、无 NORM 无 HYP、混标 NORM 分。",
                      masks="full 和 near 为三臂错误位 000 至 111 的半对数，首位为 AAmi0。near 取其绝对分差不超过 0.02 的对。",
                      hist2="键是每条记录关联的净修复对数乘二，值是该折同侧记录数。两端各计一次，不能相加。",
                      joint="逐阳性净修复符号，首位对单标 NORM，次位对无 NORM 且带 HYP。比较 AA 减 AAperm。",
                      delete="固定头删一条留出记录，重算该折分母后五折等权。reversed 仅计严格反向。"))
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        result = analyze()
        publish("aa_endpoints", result)
    print(result["summary"]["views"]["MI"]["delete"])
