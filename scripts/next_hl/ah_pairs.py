"""Paired forward and reverse AH changes on locked grouped-fit predictions only."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ag_pairs, lag, lag_cases, transfer
from .ae_matched import _triples
from .ae_pairs import GROUPS, TYPES, _select
from .alignment_overlap import _project
from .c_cube import publish
from .constraint_pairs import _load
from .lag_cases import CLASSES, _masks
from .observe import index
from .order_ledger import _read
from .split import FOLDS


# Reuse the nine-position AG histogram codec. Slot zero is now AHsame (= AG).
ARMS = ("AHsame", "AH", "AHrev", "AHjump", "AHq", "AHr", "AC", "AGq", "AGr")
CURRENT = ARMS[:7]
ALL = ARMS + ("AGiso", "AGturn", "AGrank")
HISTORY = ("AC", "AHsame", "AGq", "AGr", *ALL[9:])
TASKS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC")
DIRECTIONS = ("11", "10", "01")
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, groups=list(TASKS),
    rank2=ag_pairs.META["rank2"],
    selectors="Flip bits relative to AHsame, remaining arms in order. * permits either.",
    matched=dict(current=list(CURRENT), history=list(HISTORY),
                 rule="Same fold, fixed positive, same five negative labels. Strict in the "
                      "selection heads. First side reverses the reference on the requested "
                      "directions, second side unanimous. Minimize same-side reference gap "
                      "difference. Bracket minimizes maximum absolute unanimous gap then sum. "
                      "One selection per positive, then limit gap ratio to two. History reuses "
                      "AG selections from AC. Sums and flips2 use current columns, flips vs "
                      "AHsame in half units on both selections."))


def summary(report, group, pattern, positive="***", negative="***"):
    """Each selected flip is credited once, even when both directions change."""
    if group not in TASKS or "1" not in pattern:
        raise ValueError("Expected a target and at least one specified reversal")
    return ag_pairs.summary(report, group, pattern, positive, negative)


def _choices(gap, exact, historical):
    """Restrict cases by direction, controls by unanimity, distances by baseline only."""
    if historical:
        # The AG helper requires two agreeing starting slots. Duplicate AC as in ag_pairs.
        for key, pair in zip(("repair", "loss"), af_pairs._controls(
                gap[:, [0, 0, *range(1, gap.shape[1])]], exact), strict=True):
            yield key, pair
        return
    strict = (gap != 0).all(1)
    flips = (gap[:, 1:3] > 0) != (gap[:, :1] > 0)
    direction = flips @ np.array([2, 1])
    for key, sign in (("repair", -1), ("loss", 1)):
        same = strict & (sign * gap[:, 0] > 0)
        stable = (sign * gap > 0).all(1)
        for bits in DIRECTIONS:
            candidates = []
            for a in np.flatnonzero(same & (direction == int(bits, 2))):
                pool = np.flatnonzero(stable & (exact == exact[a]))
                if pool.size:
                    distances = np.abs(gap[pool, 0] - gap[a, 0])
                    j = distances.argmin()
                    candidates.append((distances[j], a, pool[j]))
            yield bits + "_" + key, min(candidates)[1:] if candidates else None


def _matched(labels, raw, group, historical=False):
    """Use the original negative pair throughout, including when an unselected head ties."""
    target, selection = _masks(labels)[group]
    use = np.zeros(len(labels), bool)
    use[selection] = True  # Overall targets use slice(None), subgroups use boolean masks.
    c = CLASSES.index(target)
    ref = raw[[ALL.index(name) for name in (HISTORY if historical else CURRENT)]]
    neg = np.flatnonzero(use & ~labels[:, c])
    exact = labels[neg] @ (1 << np.arange(5))
    items = {}
    for p in np.flatnonzero(use & labels[:, c]):
        gap = (ref[:, p, None] - ref[:, neg]).T
        for key, pair in _choices(gap, exact, historical):
            rows = items.setdefault(key, [])
            if pair is not None:
                rows.append((p, neg[pair[0]], neg[pair[1]]))
    items["bracket"] = _triples(labels, c, ref, use)
    out = {}
    for key, rows in items.items():
        p, a, b = np.asarray(rows, int).reshape(-1, 3).T
        gaps = np.stack([raw[:7, p] - raw[:7, n] for n in (a, b)])
        distance = np.abs(gaps[:, 6 if historical else 0])
        keep = distance.max(0) <= 2*distance.min(0)
        retained = gaps[:, :, keep]
        cost = (retained < 0).astype(int) + (retained <= 0)
        m = af_pairs._match(rows, ref)
        if m["n"] != keep.sum():
            raise ValueError("Different reference margins")
        m["sums"] = retained.sum(2).round(12).tolist()
        m["flips2"] = np.abs(cost-cost[:, :1]).sum(2).tolist()
        out[key] = m
    return out


def _projection(h, columns):
    """Reduce the nine error bits without pooling either endpoint's companion labels."""
    out = np.zeros((64, 1 << len(columns)), dtype=np.int64)
    bits = (np.arange(512)[:, None] & ag_pairs.BITS[list(columns)]) != 0
    slot = bits @ (1 << np.arange(len(columns)-1, -1, -1))
    np.add.at(out.T, slot, h.reshape(64, 512).T)
    return out.reshape(8, 8, -1)


def _check_panel(panel, old, source, target, i):
    h = ag_pairs._dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != old[k] for k in ("positive", "negative"))
            or any(a.dtype.kind != "i" or a.min() < 0 for a in (p, n, ties))
            or ties.shape != (8, 8, 9) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Different label counts, ties or pair denominators")
    old_cols = [ag_pairs.ARMS.index(k) for k in ("AC", "AG", "AGq", "AGr")]
    if (not np.array_equal(_projection(h, [6, 0, 7, 8]),
                           _projection(ag_pairs._dense(old), old_cols))
            or not np.array_equal(ties[:, :, [6, 0, 7, 8]], np.asarray(old["ties"])[:, :, old_cols])):
        raise ValueError("Different joint AG ranks by companion labels")
    for group, (name, pattern) in GROUPS.items():
        if name != target:
            continue
        use = _select(pattern)
        sub = np.ix_(use, use)
        part = source["groups"][group]["patterns"][i]
        hist = h[sub].sum((0, 1))
        joint = {f"{j:09b}": int(hist[j]) for j in np.flatnonzero(hist)}
        if (_project(joint, ARMS, CURRENT) != _project(part["rank2"], source["models"], CURRENT)
                or p[use].sum() != part["positive"] or n[use].sum() != part["negative"]
                or ties[sub].sum((0, 1))[:7].tolist() !=
                [part["ties"][source["models"].index(k)] for k in CURRENT]):
            raise ValueError("Different AH joint ranks, support or ties")
    if target == "HYP":
        small = _projection(h, [6, 0, 1])
        for k in range(4):
            row = source["hyp_no_sttc_by_positive"][f"{k:02b}"]["folds"][i]
            if small[k, :4].sum(0).tolist() != row["rank2"]:
                raise ValueError("Different HYP positive strata")
    return h


def _check_matched(matches, sizes, hist, prior=None):
    keys = ("repair", "loss") if prior is not None else tuple(
        d+"_"+k for d in DIRECTIONS for k in ("repair", "loss"))
    if set(matches) != {*keys, "bracket"}:
        raise ValueError("Missing matched direction or bracket")
    for key, m in matches.items():
        a, b, union = m["negatives"]
        eligible, n = m["eligible"], m["n"]
        sums, flips = (np.asarray(m[k]) for k in ("sums", "flips2"))
        if (any(type(x) != int for x in (a, b, union, eligible, n))
                or not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                or sums.shape != (2, 7) or flips.shape != sums.shape or not np.isfinite(sums).all()
                or not n and sums.any() or flips.dtype.kind != "i" or flips.min() < 0
                or flips.max() > 2*n or flips[:, 0].any()):
            raise ValueError("Invalid match support, margins or flips")
        bracket, repair = key == "bracket", key.endswith("repair")
        sign = np.array([1, -1] if bracket else [-1, -1] if repair else [1, 1])
        if prior is not None:
            old = prior[key]
            columns = [ag_pairs.ALL.index(k) for k in ("AC", "AG")]
            if (any(m[k] != old[k] for k in ("n", "eligible", "negatives"))
                    or not np.array_equal(sums[:, [6, 0]], np.asarray(old["sums"])[:, columns])
                    or flips[:, 6].tolist() != [0 if bracket else 2*n, 0]):
                raise ValueError("Changed historical AG matching")
            base = sums[:, 6]
        else:
            base = sums[:, 0]
            required = [0, 0] if bracket else [int(v)*2*n for v in key[:2]]
            if (flips[1].any() or flips[0, 1:3].tolist() != required or bracket and flips[0].any()
                    or (sums[1]*sign[1] < 0).any() or bracket and (sums[0] < 0).any()
                    or not bracket and any(sums[0, j+1]*sign[0]*(1-2*int(bit)) < 0
                                            for j, bit in enumerate(key[:2]))):
                raise ValueError("Wrong matched direction or control")
            if not bracket and 2*eligible > ag_pairs._mass(hist, key[:2]+"******")[int(not repair)]:
                raise ValueError("More matched positives than reversals")
        distance = base*sign
        if distance.min() < 0 or distance.max() > 2*distance.min()+2e-12:
            raise ValueError("Wrong sign or unbalanced reference margins")


def check_public(report):
    """Check public foldwise half-pairs, old typed ranks and matched control margins."""
    old, source = _read("ag_pairs"), _read("lag_cases")
    if (report["definitions"] != META or old["definitions"] != ag_pairs.META
            or source["models"] != list(lag_cases.MODELS)):
        raise ValueError("Different AH or AG arm order")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        before = old["folds"][i]
        if (row["outer"] != i or before["outer"] != i or set(row["matched"]) != set(TASKS)
                or set(row["history"]) != set(af_pairs.TYPES)):
            raise ValueError("Changed outer fold or matched groups")
        for target in TYPES:
            panel = row[target]
            h = _check_panel(panel, before[target], source, target, i)
            for group in TASKS:
                name, pattern = GROUPS[group]
                if target != name:
                    continue
                mask = _select(pattern)
                hist = h[np.ix_(mask, mask)].sum((0, 1))
                sizes = [np.asarray(panel[k])[mask].sum() for k in ("positive", "negative")]
                _check_matched(row["matched"][group], sizes, hist)
                if group in af_pairs.TYPES:
                    _check_matched(row["history"][group], sizes, hist, before["matched"][group]["AG"])


def analyze():
    locks = {**transfer.locked(), **lag.locked()}
    y, fold = index()
    rows = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in (*ALL, "AG")):
            raise ValueError("Changed inner selection")
        raw = _load((*ALL, "AG"), i, labels.shape, locks)[0]
        if not np.array_equal(raw[0], raw[-1]):
            raise ValueError("AG and AHsame must agree exactly")
        row = dict(outer=i, matched={}, history={})
        for target in TYPES:
            scores = raw[:-1, :, CLASSES.index(target)]
            row[target] = ag_pairs._panel(labels, scores[:len(ARMS)], target)[0]
            for group in TASKS:
                if GROUPS[group][0] == target:
                    row["matched"][group] = _matched(labels, scores, group)
                    if group in af_pairs.TYPES:
                        row["history"][group] = _matched(labels, scores, group, True)
        rows.append(row)
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ah_pairs", analyze())
