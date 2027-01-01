"""Audit AC/AE agreement and AF reversals in two grouped-fit ranking tasks."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import alignment, alignment_overlap, orientation
from .ae_matched import _triples
from .ae_pairs import _check_shared, _describe, _shared
from .alignment_cases import CLASSES, _masks
from .alignment_overlap import ARMS
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS


TYPES = {"STTC_MI": ["HYP", "CD"], "HYP_no_STTC": ["MI", "CD"]}
TRACK = ("*****", "*0***", "*1***", "*0*0*", "*0*1*", "*10**",
         "*0*00", "*0*01", "*0*10", "*0*11", "00010")
BITS = 1 << np.arange(7, -1, -1)
META = dict(
    split="fit", arms=list(ARMS), types=TYPES,
    rank2="Positive type, negative type, eight error bits in arm order (MSB first). "
          "Each pair contributes <= and < layers shared across arms.",
    patterns="AC and AE agree, AF reverses. Five bits for turn, qrank, rrank, dot, wedge "
             "reversing AC. * permits either value.",
    endpoints="Positive then negative. Records touched, mixed, net up, net down, repaired x2, "
              "introduced x2, min and max net x2 including zero. Positive_types uses these "
              "same fields by positive type for all AC/AE agreement reversals.",
    shared="Records in both, signs ++, +-, -+, --, first net x2, second net x2. "
           "Within task: qrank stays vs reverses. Cross: STTC_MI negatives vs HYP_no_STTC "
           "positives then negatives. Zero-net records count in support.",
    matched="Only strict ranks. Fixed positive, same five negative labels. Bracket: unanimous "
            "right vs unanimous wrong. Repair or loss: AF reversal vs an unchanged unanimous "
            "pair on the same AC side. At most one comparison per positive per analysis. "
            "Both absolute AC margins within factor two. Counts before and after restriction, "
            "distinct negatives per side and union, sums of signed positive-minus-negative "
            "margins by side and arm.")


def _mask(pattern, width):
    if len(pattern) != width or set(pattern) - set("01*"):
        raise ValueError("Invalid bit selector")
    code = np.arange(1 << width)
    return (code & int(pattern.replace("0", "1").replace("*", "0"), 2)
            == int(pattern.replace("*", "0"), 2))


def _mass(hist, pattern):
    # 110xxxxx marks a repair, the last five error bits are complemented.
    # 001xxxxx marks an introduced error, the last bits are already flip bits.
    select = _mask(pattern, 5)
    return [int(hist[192:224][::-1][select].sum()), int(hist[32:64][select].sum())]


def summary(report, group, pattern="*****", positive="**", negative="**"):
    """Keep the cell's own denominator separate from its contribution to the whole task."""
    sub = np.ix_(_mask(positive, 2), _mask(negative, 2))
    repair, loss, pairs, whole = [], [], [], []
    for row in report["folds"]:
        h = np.asarray(row[group]["rank2"])
        cell = h[sub].sum((0, 1))
        a, b = _mass(cell, pattern)
        repair.append(a/2)
        loss.append(b/2)
        pairs.append(int(cell.sum())//2)
        whole.append(int(h.sum())//2)
    net = [a-b for a, b in zip(repair, loss, strict=True)]

    def mean(d):
        return (float(sum(Fraction(v)/n for v, n in zip(net, d, strict=True))/len(d))
                if all(d) else None)

    return dict(repair=repair, loss=loss, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(whole))


def _controls(gap, kind):
    """One closest same-side match per positive and direction, without using non-AC distances."""
    strict = (gap != 0).all(1)
    for sign in (-1, 1):
        oriented = gap * sign
        case = strict & (oriented[:, 0] > 0) & (oriented[:, 1] > 0) & (oriented[:, 2] < 0)
        control = (oriented > 0).all(1)
        best = []
        for a in np.flatnonzero(case):
            pool = np.flatnonzero(control & (kind == kind[a]))
            if pool.size:
                diff = np.abs(oriented[pool, 0] - oriented[a, 0])
                j = diff.argmin()
                best.append((diff[j], a, pool[j]))
        yield min(best)[1:] if best else None


def _match(triples, raw):
    p, a, b = np.asarray(triples, int).reshape(-1, 3).T
    if len(np.unique(p)) != len(p):
        raise ValueError("Duplicate positive in a matched comparison")
    gaps = np.stack([raw[:, p]-raw[:, n] for n in (a, b)])
    distance = np.abs(gaps[:, 0])
    keep = distance.max(0) <= 2*distance.min(0)
    return dict(eligible=len(p), n=int(keep.sum()),
                negatives=[int(np.unique(n[keep]).size) for n in (a, b)] +
                          [int(np.union1d(a[keep], b[keep]).size)],
                sums=gaps[:, :, keep].sum(2).round(12).tolist())


def _panel(labels, raw, group):
    """Always store the full half-pair denominator. Retain only changed endpoints in memory."""
    target, use = _masks(labels)[group]
    c = CLASSES.index(target)
    if raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all():
        raise ValueError("Expected finite aligned arm scores")
    p, n = (np.flatnonzero(use & (labels[:, c] == flag)) for flag in (True, False))
    if not len(p) or not len(n):
        raise ValueError("Empty ranking group")
    kind = labels[:, [CLASSES.index(k) for k in TYPES[group]]] @ np.array([2, 1])
    exact = labels[n] @ BITS[-5:]
    hist = np.zeros((4, 4, 256), np.int64)
    ties = np.zeros(len(ARMS), np.int64)
    comparisons = dict(repair=[], loss=[])
    events = []
    for pos in p:
        gap = (raw[:, pos, None]-raw[:, n]).T
        ties += (gap == 0).sum(0)
        for wrong in (gap <= 0, gap < 0):
            code = wrong @ BITS
            hist[kind[pos]] += np.bincount(kind[n]*256 + code, minlength=1024).reshape(4, 256)
            chosen = (wrong[:, 0] == wrong[:, 1]) & (wrong[:, 0] != wrong[:, 2])
            if chosen.any():
                ac = wrong[chosen, 0]
                flips = (wrong[chosen, 3:] != ac[:, None]) @ BITS[3:]
                events.append(np.array([np.full(len(ac), pos), n[chosen], flips, 2*ac-1]))
        for dest, pair in zip(comparisons.values(), _controls(gap, exact), strict=True):
            if pair is not None:
                dest.append((pos, n[pair[0]], n[pair[1]]))
    comparisons["bracket"] = _triples(labels, c, raw, use)
    out = dict(positive=np.bincount(kind[p], minlength=4).tolist(),
               negative=np.bincount(kind[n], minlength=4).tolist(),
               rank2=hist.tolist(), ties=ties.tolist(),
               matched={k: _match(v, raw) for k, v in comparisons.items()})
    events = np.concatenate(events, axis=1) if events else np.empty((4, 0), int)
    pos, neg, flips, sign = events
    ends = {}
    for k in TRACK:
        selected = _mask(k, 5)[flips]
        ends[k] = [np.column_stack([np.bincount(side[selected & (sign == d)], minlength=len(labels))
                                    for d in (1, -1)]) for side in (pos, neg)]
    out["endpoints"] = {k: [_describe(x) for x in v] for k, v in ends.items()}
    out["positive_types"] = [_describe(ends["*****"][0]*(kind == j)[:, None]) for j in range(4)]
    out["shared"] = [_shared(a, b) for a, b in zip(ends["*0***"], ends["*1***"], strict=True)]
    return out, ends


def _fold(labels, scores, outer):
    row = dict(outer=outer)
    ends = {}
    for group in TYPES:
        target = _masks(labels)[group][0]
        row[group], ends[group] = _panel(labels, scores[:, :, CLASSES.index(target)], group)
    row["cross"] = {k: [_shared(ends["STTC_MI"][k][1], side)
                        for side in ends["HYP_no_STTC"][k]] for k in TRACK}
    return row


def _check_matched(m, key, sizes, counts):
    eligible, n = m["eligible"], m["n"]
    a, b, both = m["negatives"]
    sums = np.asarray(m["sums"])
    if (not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
            or not max(a, b) <= both <= min(a+b, sizes[1]) or (n and min(a, b, both-1) < 1)
            or sums.shape != (2, len(ARMS)) or not np.isfinite(sums).all()
            or (not n and sums.any()) or abs(sums[:, 0]).max() > 2*abs(sums[:, 0]).min()+2e-12):
        raise ValueError("Invalid match support or distances")
    if key == "bracket":
        valid = (sums[0] >= 0).all() and (sums[1] <= 0).all()
    else:
        signed = sums * (-1 if key == "repair" else 1)
        valid = (eligible <= counts[int(key == "loss")]/2 and (signed[1] >= 0).all()
                 and (signed[0, :2] >= 0).all() and signed[0, 2] <= 0)
    if not valid:
        raise ValueError("Matched pair status changed")


def _check_cells(h, panel, old, offset):
    # The independent AE audit used the same companion classes after conditioning
    # on MI (STTC task) or on absence of STTC (HYP task).
    previous = np.asarray(old["hist2"])[offset:offset+4, offset:offset+4]
    ae_flip = previous.reshape(4, 4, 2, 32, 2).sum(3)
    ac_ae = h.reshape(4, 4, 2, 2, 64).sum(4)
    expected = np.stack((ae_flip[:, :, :, 1], ae_flip[:, :, ::-1, 0]), axis=2)
    if not np.array_equal(ac_ae, expected):
        raise ValueError("Changed AC and AE outcomes within label cells")
    typed = np.asarray(panel["positive_types"])
    total = panel["endpoints"]["*****"][0]
    if (typed.shape != (4, 8) or typed.dtype.kind != "i"
            or typed[:, :6].sum(0).tolist() != total[:6]
            or typed[:, 6].min() != total[6] or typed[:, 7].max() != total[7]
            or np.any(typed[:, 0] > np.asarray(panel["positive"]))
            or any(x[4:6].tolist() != _mass(hist, "*****")
                   for x, hist in zip(typed, h.sum(1), strict=True))):
        raise ValueError("Changed positive type totals")


def check_public(report):
    released = _read("alignment_overlap")
    alignment_overlap.check_public(released)
    reference = _read("ae_pairs")
    if report["definitions"] != META:
        raise ValueError("Different AF audit definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        if row["outer"] != i or set(row["cross"]) != set(TRACK):
            raise ValueError("Different fold order or cross-output cells")
        for group in TYPES:
            panel = row[group]
            p, n, h, ties = [np.asarray(panel[k]) for k in ("positive", "negative", "rank2", "ties")]
            target, offset = ("STTC", 4) if group == "STTC_MI" else ("HYP", 0)
            old = reference["folds"][i][target]
            if (any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, h, ties))
                    or h.shape != (4, 4, 256) or ties.shape != (8,)
                    or not np.array_equal(p, old["positive"][offset:offset+4])
                    or not np.array_equal(n, old["negative"][offset:offset+4])
                    or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
                raise ValueError("Different label cells or denominators")
            hist = h.sum((0, 1))
            if ({f"{j:08b}": int(hist[j]) for j in np.flatnonzero(hist)}
                    != released["groups"][group]["rank2"][i]):
                raise ValueError("Different public eight-arm half-pair histogram")
            _check_cells(h, panel, old, offset)
            sizes = [int(p.sum()), int(n.sum())]
            if (set(panel["endpoints"]) != set(TRACK) or set(panel["matched"]) != {"repair", "loss", "bracket"}
                    or len(panel["shared"]) != 2):
                raise ValueError("Incomplete endpoint or matched comparisons")
            for key, m in panel["matched"].items():
                _check_matched(m, key, sizes, _mass(hist, "*****"))
            for k in TRACK:
                if len(panel["endpoints"][k]) != 2:
                    raise ValueError("Expected both ranking endpoints")
                for side, (num, mixed, win, lose, fixed, added, lo, hi) in enumerate(panel["endpoints"][k]):
                    if (not 0 <= mixed <= num <= min(sizes[side], fixed+added)
                            or min(win, lose) < 0 or not num-mixed <= win+lose <= num
                            or not -2*sizes[1-side] <= lo <= 0 <= hi <= 2*sizes[1-side]
                            or (lo < 0) != bool(lose) or (hi > 0) != bool(win)
                            or [fixed, added] != _mass(hist, k)):
                        raise ValueError("Invalid endpoint totals")
            for side, shared in enumerate(panel["shared"]):
                a, b, total = (panel["endpoints"][k][side] for k in ("*0***", "*1***", "*****"))
                _check_shared(shared, a, b)
                if a[0] + b[0] - shared[0] != total[0]:
                    raise ValueError("Inconsistent qrank endpoint union")
        for k in TRACK:
            a = row["STTC_MI"]["endpoints"][k][1]
            for shared, b in zip(row["cross"][k], row["HYP_no_STTC"]["endpoints"][k], strict=True):
                _check_shared(shared, a, b)
            if sum(x[0] for x in row["cross"][k]) > a[0]:
                raise ValueError("Overlapping HYP positive and negative endpoints")
    for tag in ("orientation", "alignment"):
        source = _read(tag + "_cases")
        for group in TYPES:
            for row, part in zip(report["folds"], source["groups"][group]["patterns"], strict=True):
                for j, arm in enumerate(ARMS):
                    if arm in source["models"] and row[group]["ties"][j] != part["ties"][source["models"].index(arm)]:
                        raise ValueError("Changed tied-pair counts")


def analyze():
    locks = {**orientation.locked(), **alignment.locked()}
    y, fold = index()
    rows = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in ARMS):
            raise ValueError("Changed grid selection")
        raw = _load(ARMS, i, labels.shape, locks)[0]
        rows.append(_fold(labels, raw, i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("af_pairs", analyze())
