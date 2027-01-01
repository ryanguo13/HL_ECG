"""Joint AC block and control reversals on the five grouped-fit MI panels."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import cross, cross_cases
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS

MODELS = cross_cases.MODELS
BLOCKS = ("ACdiag", "ACcross", "AC")
CONTROLS = ("ACshift", "ACabs", "ACrms")
GROUPS = ("MI", "MI_only", "MI_norm", cross_cases.HYP_NEG, cross_cases.OTHER_REST)
OFF = "ACoff"


def _sides(labels):
    """Rebuild positive and negative sets independently of the original group masks."""
    if labels.ndim != 2 or labels.shape[1] != 5 or labels.dtype != bool or not labels.any(1).all():
        raise ValueError("Expected five complete binary labels per record")
    norm, mi, sttc, cd, hyp = labels.T
    other = sttc | cd | hyp
    only = mi & ~norm & ~other
    abnormal = ~mi & ~norm
    return {
        "MI": (mi, ~mi),
        "MI_only": (only, abnormal),
        "MI_norm": (mi, ~mi & norm & ~other),
        cross_cases.HYP_NEG: (only, abnormal & hyp),
        cross_cases.OTHER_REST: (mi & other, abnormal & ~hyp),
    }


def _raw_pattern(pos, neg):
    """Compare in small blocks with a distinct bit for every published model."""
    if any(x.ndim != 2 or x.shape[0] != len(MODELS) or not x.shape[1]
           or not np.isfinite(x).all() for x in (pos, neg)):
        raise ValueError("Expected finite raw MI scores and both sides of the comparison")
    counts = np.zeros(1 << len(MODELS), np.int64)
    ties = []
    for a, b in zip(pos, neg, strict=True):
        ordered = np.sort(b)
        ties.append(int((np.searchsorted(ordered, a, "right") - np.searchsorted(ordered, a)).sum()))
    # Count each pair at both loss thresholds. The two layers must use the
    # same threshold across all arms, including when the starting arm ties.
    for start in range(0, pos.shape[1], 64):
        block = pos[:, start:start + 64]
        for compare in (np.less_equal, np.less):
            mask = np.zeros((block.shape[1], neg.shape[1]), np.uint16)
            for a, b in zip(block, neg, strict=True):
                mask <<= 1
                mask |= compare(a[:, None], b)
            counts += np.bincount(mask.ravel(), minlength=len(counts))
    rank = {format(int(j), f"0{len(MODELS)}b"): int(counts[j]) for j in np.flatnonzero(counts)}
    return dict(positive=pos.shape[1], negative=neg.shape[1], ties=ties, rank2=rank)


def _project(pattern):
    """Axes are ACoff error, exact block flip mask, exact control flip mask."""
    cube = np.zeros((2, 8, 8), np.int64)
    start = MODELS.index(OFF)
    blocks, controls = ([MODELS.index(k) for k in keys] for keys in (BLOCKS, CONTROLS))
    for bits, n in pattern["rank2"].items():
        off = int(bits[start])
        invert = 7 if off else 0
        row = int("".join(bits[j] for j in blocks), 2) ^ invert
        col = int("".join(bits[j] for j in controls), 2) ^ invert
        cube[off, row, col] += n
    return cube


def _gain(fixed2, added2, pairs):
    """Input counts are half-pairs. The denominator stays the full group in each fold."""
    net2 = (fixed2 - added2).tolist()
    mean = sum(Fraction(n, 2*d) for n, d in zip(net2, pairs, strict=True)) / len(pairs)
    return dict(fixed=int(fixed2.sum()) / 2, introduced=int(added2.sum()) / 2,
                net=sum(net2) / 2, net_by_fold=[n / 2 for n in net2], delta=float(mean))


def _panel(panel):
    rows = panel["folds"]
    support = [[r["positive"], r["negative"]] for r in rows]
    pairs = [p*n for p, n in support]
    if len(pairs) != len(FOLDS) or min(pairs) <= 0:
        raise ValueError("Expected five supported outer folds")
    cubes = np.stack([_project(p) for p in panel["patterns"]])
    if cubes.sum((1, 2, 3)).tolist() != [2*d for d in pairs]:
        raise ValueError("Half-pair count disagrees with fold support")
    block, control = np.indices((8, 8))
    flip = {key: (axis & bit) != 0 for axis, names in ((block, BLOCKS), (control, CONTROLS))
            for key, bit in zip(names, (4, 2, 1), strict=True)}
    flip[OFF] = np.zeros_like(block, dtype=bool)
    ac = flip["AC"]

    def tally(mask):
        # ACoff was wrong on repairs and correct on newly introduced errors.
        return _gain(cubes[:, 1, mask].sum(1), cubes[:, 0, mask].sum(1), pairs)

    def overlap(mask):
        return {**{key: tally(mask & flip[key]) for key in CONTROLS},
                "all": tally(mask & (control == 7)), "none": tally(mask & (control == 0))}

    cells = {}
    for code in range(1, 8):
        mask = block == code
        cell = tally(mask)
        if code & 1:
            cell["overlap"] = overlap(mask)
        cells[format(code, "03b")] = cell
    control_cells = {format(code, "03b"): tally(control == code) for code in range(1, 8)}
    vs_off, from_ac = {}, {}
    for key, mask in flip.items():
        if key != OFF:
            vs_off[key] = tally(mask)
        if key == "AC":
            continue
        # If AC flipped, switching away undoes an AC change. Otherwise it
        # introduces a new change relative to the unchanged starting order.
        undo, new = ac & ~mask, ~ac & mask
        fixed2 = cubes[:, 0, undo].sum(1) + cubes[:, 1, new].sum(1)
        added2 = cubes[:, 1, undo].sum(1) + cubes[:, 0, new].sum(1)
        for row, fixed, added in zip(rows, fixed2.tolist(), added2.tolist(), strict=True):
            ref = row["arms"][key]["vs"]["AC"]
            if (fixed, added) != (2*ref["fixed"], 2*ref["introduced"]):
                raise ValueError("AC deletion or control disagrees with the public ledger")
        from_ac[key] = _gain(fixed2, added2, pairs)
    return dict(support=support, pairs=pairs,
                ties=[sum(t) for t in zip(*(p["ties"] for p in panel["patterns"]), strict=True)],
                unchanged=dict(correct=int(cubes[:, 0, 0].sum()) / 2, wrong=int(cubes[:, 1, 0].sum()) / 2),
                cells=cells, control_cells=control_cells, vs_off=vs_off, from_ac=from_ac,
                ac_overlap=overlap(ac))


def _report(cases):
    return dict(models=list(MODELS), blocks=list(BLOCKS), controls=list(CONTROLS),
                groups={name: _panel(cases["groups"][name]) for name in GROUPS},
                definitions=dict(
                    scope="Grouped fit only. MI raw score, within outer fold. Ties cost half.",
                    support="Positive and negative counts by fold. Ties are totals in models order.",
                    cells="Exact flips vs ACoff in blocks order. 000 appears under unchanged.",
                    control_cells="Exact nonempty flips vs ACoff in controls order, regardless of AC.",
                    overlap="Same flips as the AC cell, intersected with each, all or no control flips.",
                    ac_overlap="Same as overlap, over all AC flips vs ACoff.",
                    from_ac="Switch from AC to the named earlier fitted head. Positive net means fewer errors.",
                    delta="Mean of net_by_fold divided by the respective full group pairs per fold."))


def check_public(report):
    """Rebuild the full report using aggregate ledgers alone."""
    cases = _read("cross_cases")
    cross_cases.check_public(cases, _read("grouped_cross")["folds"])
    if report != _report(cases):
        raise ValueError("Changed AC intersections, denominators or fold rates")


def analyze():
    folds = cross.locked()
    cases = _read("cross_cases")
    y, fold = index()
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(MODELS, i, labels.shape, folds)
        mi = raw[:, :, cross_cases.CLASSES.index("MI")]
        for name, (pos, neg) in _sides(labels).items():
            rebuilt = _raw_pattern(mi[:, pos], mi[:, neg])
            prior = cases["groups"][name]["patterns"][i]
            if any(prior[k] != v for k, v in rebuilt.items()):
                raise ValueError(f"Different MI error bits, ties or support in {name}, fold {i}")
    return _report(cases)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        result = analyze()
    publish("ac_pairs", result)
    for group, row in result["groups"].items():
        print(group, {key: cell["net"] for key, cell in row["cells"].items()})
