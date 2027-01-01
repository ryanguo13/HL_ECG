"""Grouped-fit P misses with common K-matched controls for local and background distances."""

from itertools import product

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, nested, observe, occupancy, p_shards
from .c_cube import publish
from .constraint_pairs import _load
from .energy_mass import normalize
from .energy_neighbors import _matching
from .fisher_neighbors import _minimum
from .metrics import _groups
from .order_ledger import _read
from .split import FOLDS

ARMS = ("K", "P", "Pwhole")
ORIGINAL = ("MI_only", "STTC_MI", "HYP_no_STTC")
NORM = ("MI_vs_NORM", "MI_single_vs_NORM", "MI_other_vs_NORM")
REGIONS = ("local", "background", "full", "shift", "shift_background")
PAIRS = {k + suffix: (k + a, k + b) for k in ("Q", "S")
         for suffix, a, b in (("", "_local", "_background"), ("_shift", "_shift", "_shift_background"))}
OUTCOMES = ("tn", "tie", "tp")


def _masks(y):
    norm, mi = y.T[:2]
    other = y[:, 2:].any(1)
    pure = norm & ~mi & ~other
    masks = _groups(y)
    return {**{k: masks[k] for k in ORIGINAL},
            **{k: ("MI", p | pure) for k, p in zip(NORM, (mi, mi & ~other, mi & other), strict=True)}}


def _views(r):
    q, s = p_shards.background(r)
    u, v = p_shards.background(r, grid=2)
    views = {}
    for key, x, bg, shifted in (("Q", r.Q, q, u), ("S", r.S, s, v)):
        blocks = (x[:, 0], bg, x[:, 1], x[:, 2], shifted)
        for region, block in zip(REGIONS, blocks, strict=True):
            views[key + "_" + region] = normalize(block, r.prior).reshape(len(r.ids), -1)
    return views


def _balanced(match, views, query, positives, negatives):
    """Integrate joint preferences over one shared draw, before averaging over queries."""
    q, p, n = map(np.flatnonzero, (query, positives, negatives))
    if (not len(p) or not len(n) or (positives & negatives).any()
            or ((positives | negatives) & query).any()):
        raise ValueError("Require nonempty disjoint pools and separate queries")
    # Only the nearest sampled rank in the larger pool varies. The smaller
    # pool is intact. Resolve exact matching ties by position within this fold.
    flip = len(p) > len(n)
    fixed, sampled = (n, p) if flip else (p, n)
    w = _minimum(len(sampled), len(fixed))
    ranks = np.flatnonzero(w > 0)
    weights = w[ranks]
    d = cdist(match[q], match)
    nearest = fixed[d[:, fixed].argmin(1)]
    ordered = sampled[np.argsort(d[:, sampled], axis=1, kind="stable")[:, ranks]]

    def sign(dist):
        a = dist[np.arange(len(q)), nearest, None]
        b = np.take_along_axis(dist, ordered, axis=1)
        tp, tn = (b, a) if flip else (a, b)
        return (tp < tn).astype(np.int8) - (tp > tn)

    outcomes = {"K_match": sign(d)}
    for key, x in views.items():
        outcomes[key] = sign(cdist(x[q], x))
    if not len(q):
        return dict(n=0, tp_closer=None, joint=None)

    def mean(a):
        return float((a @ weights).mean())

    marginal = {key: mean((a + 1) / 2) for key, a in outcomes.items()}
    joint = {}
    for key, (left, right) in PAIRS.items():
        a, b = outcomes[left], outcomes[right]
        joint[key] = {OUTCOMES[i + 1] + "_" + OUTCOMES[j + 1]: mean((a == i) & (b == j))
                      for i, j in product((-1, 0, 1), repeat=2)}
    return dict(n=len(q), tp_closer=marginal, joint=joint)


def _fold(i, y, fold, z, rows):
    held = fold == i
    labels = y[held].astype(bool)
    strips = p_shards.read((i,), fold, outer_only=True)
    if not np.array_equal(strips.ids, np.flatnonzero(held)):
        raise ValueError("Unaligned P shard")
    valid = (strips.ticks > 0) & (strips.ticks < strips.mask.shape[1])
    views = _views(strips)
    match = _matching(nested.t_matrix((i,), fold), z, ~held, held)
    _, prob = _load(ARMS, i, labels.shape, rows)
    result = {}
    for key, (target, mask) in _masks(labels).items():
        col = CLASSES.index(target)
        truth, hits = labels[:, col], prob[:, :, col] > .5
        fn = mask & truth & ~hits[1]
        pos = mask & valid & truth & hits.all(0)
        neg = mask & valid & ~truth & ~hits.any(0)
        distance = match[639 if target in constraint.SH else 351]
        result[key] = dict(outer=i, tp=int(pos.sum()), tn=int(neg.sum()), omitted=int((fn & ~valid).sum()),
                           **_balanced(distance, views, fn & valid, pos, neg))
    return result


def _pool(rows):
    valid = [r for r in rows if r["n"]]
    n = sum(r["n"] for r in valid)
    counts = dict(n=n, omitted=sum(r["omitted"] for r in rows))
    if not n:
        return dict(**counts, tp_closer=None, joint=None)
    return dict(**counts, tp_closer={k: sum(r["n"] * r["tp_closer"][k] for r in valid) / n
                                     for k in valid[0]["tp_closer"]},
                joint={k: {x: sum(r["n"] * r["joint"][k][x] for r in valid) / n for x in v}
                       for k, v in valid[0]["joint"].items()})


def _check_rates(row):
    marginal, joint = row["tp_closer"], row["joint"]
    if not row["n"]:
        if marginal is not None or joint is not None:
            raise ValueError("Empty P query summary")
        return
    expected = {"K_match", *(k + "_" + g for k in ("Q", "S") for g in REGIONS)}
    if (set(marginal) != expected or any(not 0 <= v <= 1 + 1e-12 for v in marginal.values())
            or set(joint) != set(PAIRS)):
        raise ValueError("Invalid neighbor comparison")
    for key, (left, right) in PAIRS.items():
        cells = joint[key]
        values = np.array([[cells[a + "_" + b] for b in OUTCOMES] for a in OUTCOMES])
        if (len(cells) != 9 or not np.isfinite(values).all() or np.any(values < 0)
                or abs(values.sum() - 1) > 1e-12
                or abs(values.sum(1) @ [0, .5, 1] - marginal[left]) > 1e-12
                or abs(values.sum(0) @ [0, .5, 1] - marginal[right]) > 1e-12):
            raise ValueError("Local/background joint preferences disagree")


def check_public(report):
    groups = report["groups"]
    if report["arms"] != list(ARMS) or set(groups) != set(ORIGINAL + NORM):
        raise ValueError("Incomplete P neighbor study")
    source = _read("grouped_occupancy")["folds"]["P"]
    for key, panel in groups.items():
        for i, r in zip(FOLDS, panel["folds"], strict=True):
            if r["outer"] != i or min(r["tp"], r["tn"]) <= 0 or min(r["n"], r["omitted"]) < 0:
                raise ValueError("Invalid pool support")
            if key in ORIGINAL or key == NORM[0]:
                lock = source[i]["groups"][key] if key in ORIGINAL else source[i]["classes"]["MI"]
                if (r["n"] + r["omitted"] != lock["fn"] or r["tp"] > lock["positive"] - lock["fn"]
                        or r["tn"] > lock["negative"] - lock["fp"]):
                    raise ValueError("Changed P misses or stable control count")
            _check_rates(r)
        if panel["total"] != _pool(panel["folds"]):
            raise ValueError("P neighbor totals differ")
    for a, b, c in zip(*(groups[k]["folds"] for k in NORM), strict=True):
        if a["tn"] != b["tn"] or b["tn"] != c["tn"] or any(
                a[k] != b[k] + c[k] for k in ("tp", "n", "omitted")):
            raise ValueError("MI vs pure NORM supports disagree")


def analyze():
    z = constraint.audited_inputs(False)
    locks = {**occupancy.locked(), **occupancy._references()}
    y, fold = observe.index()
    rows = []
    for i in FOLDS:
        rows.append(_fold(i, y, fold, z, locks))
        print("Verified held-out controls", i, flush=True)
    groups = {}
    for key in ORIGINAL + NORM:
        selected = [r[key] for r in rows]
        groups[key] = dict(folds=selected, total=_pool(selected))
    report = dict(arms=list(ARMS), groups=groups, definitions=dict(
        queries="P false negatives, strict p > 0.5. Require both window and complement on all "
                "endpoints. Omitted counts unsupported queries. Each eligible query has equal weight.",
        masks="Original MI_only, STTC_MI and HYP_no_STTC. NORM here means pure NORM negatives. "
              "MI positives are all, without, or with STTC/CD/HYP. Positive controls use the same group.",
        matching="Grouped fit only. Stable TP and TN correct in all arms, same fold and group. "
                 "Training-standardized K blocks as in energy_neighbors. Integrate nearest ranks "
                 "over uniform equal-size pools without replacement. Match ties use first row.",
        tp_closer="Probability that the same TP is closer than the same TN in each view, half for ties. "
                  "Q and S separately normalized. Shift moves the local mask by 40 cyclic ticks.",
        joint="Joint preference on each common draw, local first, background second. Shift uses "
              "the shifted mask and its own complement. tp_tn and tn_tp count strict reversals."))
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        result = analyze()
    publish("p_neighbors", result)
    for name, panel in result["groups"].items():
        print(name, panel["total"]["n"], panel["total"]["tp_closer"])
