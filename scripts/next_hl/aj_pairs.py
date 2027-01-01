"""Same-pair AJ audit using only the locked outer grouped-fit predictions."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ag_pairs, ah_pairs, steady
from .ae_matched import _triples
from .ae_pairs import GROUPS, TYPES, _check_shared, _describe, _joint_support, _select, _shared
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS
from .steady_cases import CLASSES, MODELS, STRATA


BASES = ("AC", "AJsame")
CONTROLS = ("AJturn", "AJflat", "AJq", "AJr")
WIDTH = 1 << len(MODELS)
WEIGHTS = 1 << np.arange(len(MODELS)-1, -1, -1)
WRONG = dict(zip(MODELS, (np.arange(WIDTH) & WEIGHTS[:, None]) != 0, strict=True))
CELLS = {target + bits: (target, bits[0]+"**", bits[1]+"**")
         for target in TYPES for bits in STRATA}
CELLS.update({"HYP_" + positive + "_" + n: ("HYP", positive, n+"**")
              for positive in ("001", "011") for n in "01"})
CELLS.update(STTC_norm=("STTC", "0**", "000"), HYP_norm=("HYP", "0**", "000"),
             HYP_001_norm=("HYP", "001", "000"))
# A shared endpoint is a fold-local record, even when it changes classification role.
BRIDGES = [(t+i+"0", 0, t+i+"1", 0) for t in TYPES for i in "01"]
BRIDGES += [(t+"0"+i, 1, t+"1"+i, 1) for t in TYPES for i in "01"]
BRIDGES += [("HYP_"+k+"_0", 0, "HYP_"+k+"_1", 0) for k in ("001", "011")]
BRIDGES += [("STTC11", 1, "HYP00", 0), ("STTC11", 1, "HYP_011_0", 0)]
BRIDGES += [("STTC_norm", 1, k, 1) for k in ("HYP_norm", "HYP_001_norm")]
ROUTES = {"AC": ("AC", "*"), "AJsame": ("AJsame", "*"),
          "kept": ("AC", "1"), "back": ("AJsame", "1"), "new": ("AJsame", "0")}
META = dict(
    split="fit", arms=list(MODELS), types=TYPES, cells={k: list(v) for k, v in CELLS.items()},
    rank2="Sparse flat slots and counts in 8 x 8 x 2048. Positive and negative companion bits, "
          "then the steady_cases error bits MSB first. Shared <= and < half-pairs.",
    routes="AJ changes from AC or AJsame. Kept: AC differs, AJsame agrees with AJ. "
           "Back: AJsame differs, AC agrees with AJ. New: both agree against AJ.",
    endpoints="Positive then negative. Touched, both directions, net up, net down, fixed x2, "
              "introduced x2, minimum and maximum net x2 including zero.",
    shared=dict(bridges=[list(b) for b in BRIDGES], sides=["positive", "negative"],
                fields="Touched in both, ++,+-,-+,-- net signs, first and second net x2 on "
                       "shared records. Zero nets count in touched."),
    matched=dict(columns=["base", "AJ", "other", *CONTROLS],
                 rule="Strict ranks in base and AJ only. One fixed positive and two negatives "
                      "with identical five labels in the same fold. Closest baseline margin "
                      "for repair vs both wrong and loss vs both right. Both right vs both "
                      "wrong minimizes max absolute margin then sum. Limit ratio to two "
                      "after selection. Counts before/after, distinct negatives by side and "
                      "union, signed margin sums and half-unit flips relative to base."))


def _other(base):
    if base not in BASES:
        raise ValueError("Unknown starting head")
    return BASES[1-BASES.index(base)]


def _selected(base, other="*", controls="****"):
    """Condition only on AJ reversals. Each extra bit says whether that head follows AJ."""
    if (other not in ("*", "0", "1") or len(controls) != 4 or set(controls)-set("01*")):
        raise ValueError("Invalid comparison selector")
    alternative = _other(base)
    use = WRONG[base] != WRONG["AJ"]
    for key, bit in zip((alternative, *CONTROLS), other+controls, strict=True):
        if bit != "*":
            use &= (WRONG[key] == WRONG["AJ"]) == (bit == "1")
    return use


def _panel(labels, raw, target):
    """Keep the original eleven-bit order, including references and the off arm."""
    if (labels.shape != (len(labels), 5) or labels.dtype != bool
            or raw.shape != (len(MODELS), len(labels)) or not np.isfinite(raw).all()):
        raise ValueError("Expected aligned binary labels and finite scores")
    truth = labels[:, CLASSES.index(target)]
    kind = labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ np.array([4, 2, 1])
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not p.size or not n.size:
        raise ValueError("Empty ranking support")
    hist = np.zeros(64*WIDTH, np.int64)
    ties = np.zeros((64, len(MODELS)), np.int64)
    changed = _selected("AC") | _selected("AJsame")
    events = []
    for start in range(0, len(p), 64):
        pos = p[start:start+64]
        cell = 8*kind[pos, None] + kind[n]
        a, b = raw.T[pos, None], raw.T[n]
        i, j, k = np.nonzero(a == b)
        np.add.at(ties, (cell[i, j], k), 1)
        for compare in (np.less_equal, np.less):
            code = compare(a, b) @ WEIGHTS
            hist += np.bincount((cell*WIDTH+code).ravel(), minlength=hist.size)
            i, j = np.nonzero(changed[code])
            events.append(np.array([pos[i], n[j], code[i, j]]))
    slots = np.flatnonzero(hist)
    panel = dict(positive=np.bincount(kind[p], minlength=8).tolist(),
                 negative=np.bincount(kind[n], minlength=8).tolist(),
                 ties=ties.reshape(8, 8, -1).tolist(), rank2=[slots.tolist(), hist[slots].tolist()])
    return panel, np.concatenate(events, axis=1), kind


def _dense(panel):
    slot, mass = map(np.asarray, panel["rank2"])
    if (slot.ndim != 1 or not slot.size or slot.shape != mass.shape
            or slot.dtype.kind != "i" or mass.dtype.kind != "i" or np.any(mass <= 0)
            or slot[0] < 0 or slot[-1] >= 64*WIDTH or np.any(np.diff(slot) <= 0)):
        raise ValueError("Invalid sparse half-pair histogram")
    h = np.zeros(64*WIDTH, np.int64)
    h[slot] = mass
    return h.reshape(8, 8, WIDTH)


def _mass(hist, base, other="*", controls="****"):
    use = _selected(base, other, controls)
    return [int(hist[use & wrong].sum()) for wrong in (WRONG[base], ~WRONG[base])]


def summary(report, group, base, positive="***", negative="***", other="*", controls="****"):
    """Fold-specific denominators remain fixed when filtering which reversals are credited."""
    _other(base)
    target, pattern = GROUPS[group]
    mask = _select(pattern)
    sub = np.ix_(mask & _select(positive), mask & _select(negative))
    fixed, added, pairs, full = [], [], [], []
    for row in report["folds"]:
        h = _dense(row[target])
        hist = h[sub].sum((0, 1))
        a, b = _mass(hist, base, other, controls)
        fixed.append(a/2)
        added.append(b/2)
        pairs.append(int(hist.sum())//2)
        full.append(int(h[np.ix_(mask, mask)].sum())//2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]

    def mean(denom):
        if not all(denom):
            return None
        return float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(denom))

    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(full))


def _endpoints(events, kind, positive, negative):
    p, n, _ = events
    p, n, code = events[:, _select(positive)[kind[p]] & _select(negative)[kind[n]]]
    out = {}
    for name, (base, other) in ROUTES.items():
        use = _selected(base, other)[code]
        out[name] = [np.column_stack([np.bincount(side[use & wrong[code]], minlength=len(kind))
                                      for wrong in (WRONG[base], ~WRONG[base])]) for side in (p, n)]
    return out


def _matched(labels, raw, target, kind, positive, negative, base):
    c = CLASSES.index(target)
    use = np.where(labels[:, c], _select(positive)[kind], _select(negative)[kind])
    columns = (base, "AJ", _other(base), *CONTROLS)
    scores = raw[[MODELS.index(k) for k in columns]]
    neg = np.flatnonzero(use & ~labels[:, c])
    exact = labels[neg] @ (1 << np.arange(5))
    triples = dict(repair=[], loss=[])
    for p in np.flatnonzero(use & labels[:, c]):
        # The AF helper expects two agreeing initial heads followed by the tested one.
        gap = scores[:2, p, None] - scores[:2, neg]
        for rows, pair in zip(triples.values(), af_pairs._controls(gap[[0, 0, 1]].T, exact), strict=True):
            if pair is not None:
                rows.append((p, neg[pair[0]], neg[pair[1]]))
    triples["bracket"] = _triples(labels, c, scores[:2], use)
    out = {}
    for key, rows in triples.items():
        record = af_pairs._match(rows, scores)
        p, a, b = np.asarray(rows, int).reshape(-1, 3).T
        gap = np.stack([scores[:, p]-scores[:, n] for n in (a, b)])
        dist = np.abs(gap[:, 0])
        keep = dist.max(0) <= 2*dist.min(0)
        cost = (gap < 0).astype(int) + (gap <= 0)
        record["flips2"] = np.abs(cost-cost[:, :1])[:, :, keep].sum(2).tolist()
        out[key] = record
    return out


def _fold(labels, raw, outer):
    row = dict(outer=outer, endpoints={}, matched={})
    counts = {}
    for target in TYPES:
        scores = raw[:, :, CLASSES.index(target)]
        row[target], events, kind = _panel(labels, scores, target)
        for name, (task, positive, negative) in CELLS.items():
            if task != target:
                continue
            counts[name] = _endpoints(events, kind, positive, negative)
            row["endpoints"][name] = {k: [_describe(x) for x in sides]
                                      for k, sides in counts[name].items()}
            row["matched"][name] = {base: _matched(labels, scores, task, kind, positive, negative, base)
                                    for base in BASES}
    row["shared"] = {k: [_shared(counts[a][k][i], counts[b][k][j]) for a, i, b, j in BRIDGES]
                     for k in ROUTES}
    return row


def _project(h, names):
    """Retain both endpoint label axes when reducing the arm order."""
    slot = np.stack([WRONG[k] for k in names], 1) @ (1 << np.arange(len(names)-1, -1, -1))
    out = np.zeros((64, 1 << len(names)), np.int64)
    np.add.at(out.T, slot, h.reshape(64, WIDTH).T)
    return out.reshape(8, 8, -1)


def _check_panel(panel, old, source, target, i):
    h = _dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != old[k] for k in ("positive", "negative"))
            or any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, ties))
            or ties.shape != (8, 8, len(MODELS)) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Changed companion labels, ties or denominators")
    # AIsame and AJsame both reproduce AG. Check all 64 cells against the prior release.
    if (not np.array_equal(_project(h, BASES), ah_pairs._projection(ag_pairs._dense(old), [6, 0]))
            or not np.array_equal(ties[:, :, [MODELS.index(k) for k in BASES]],
                                  np.asarray(old["ties"])[:, :, [6, 0]])):
        raise ValueError("Changed AC and same-phase ranks")
    for group, (name, mask) in GROUPS.items():
        if name != target:
            continue
        use = _select(mask)
        sub = np.ix_(use, use)
        expected = source["groups"][group]["patterns"][i]
        hist = h[sub].sum((0, 1))
        joint = {f"{j:011b}": int(hist[j]) for j in np.flatnonzero(hist)}
        if (joint != expected["rank2"] or p[use].sum() != expected["positive"]
                or n[use].sum() != expected["negative"]
                or ties[sub].sum((0, 1)).tolist() != expected["ties"]):
            raise ValueError("Different eleven-arm bitmap or support")
    if target == "HYP":
        reduced = _project(h, (*BASES, "AJ"))
        for j, key in enumerate(STRATA):
            expected = source["hyp_no_sttc_by_positive"][key]["folds"][i]
            if reduced[j, :4].sum(0).tolist() != expected["rank2"]:
                raise ValueError("Changed fixed-pool HYP stratum")
    return h, p, n


def _check_matches(matches, base, hist, sizes):
    if set(matches) != {"repair", "loss", "bracket"}:
        raise ValueError("Missing matched contrast")
    for key, m in matches.items():
        a, b, union = m["negatives"]
        eligible, n = m["eligible"], m["n"]
        gaps, flips = (np.asarray(m[k]) for k in ("sums", "flips2"))
        if (any(type(v) != int for v in (a, b, union, eligible, n))
                or not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                or gaps.shape != (2, 7) or flips.shape != gaps.shape or not np.isfinite(gaps).all()
                or not n and gaps.any() or flips.dtype.kind != "i" or flips.min() < 0
                or flips.max() > 2*n or flips[:, 0].any() or flips[1, 1]):
            raise ValueError("Impossible matched support or margin")
        bracket = key == "bracket"
        sign = {"repair": [-1, -1], "loss": [1, 1], "bracket": [1, -1]}[key]
        oriented = gaps[:, :2]*np.array(sign)[:, None]
        if not bracket:
            direction = int(key == "loss")
            if 2*eligible > _mass(hist, base)[direction]:
                raise ValueError("More matches than reversals")
            for j, field in enumerate((_other(base), *CONTROLS), 2):
                follows = WRONG[field] == WRONG["AJ"]
                if flips[0, j] > _mass(hist*follows, base)[direction]:
                    raise ValueError(f"Impossible matched reversals for {field}")
            oriented[0, 1] *= -1
        if (flips[0, 1] != (0 if bracket else 2*n) or oriented.min() < 0
                or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
            raise ValueError("Changed selection signs or margin ratio")


def _check_cell(endpoints, matches, hist, sizes):
    if set(endpoints) != set(ROUTES) or set(matches) != set(BASES):
        raise ValueError("Missing starting point or reversal type")
    for base in BASES:
        _check_matches(matches[base], base, hist, sizes)
    for key, (base, other) in ROUTES.items():
        mass = _mass(hist, base, other)
        for j, side in zip(range(2), endpoints[key], strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = side
            bound = 2*sizes[1-j]
            if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(sizes[j], fixed+added)
                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num or [fixed, added] != mass
                    or not -min(added, bound) <= lo <= 0 <= hi <= min(fixed, bound)
                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                raise ValueError("Changed endpoint support or mass")


def check_public(report):
    """All public pair checks run without private input."""
    old, source = _read("ai_pairs"), _read("steady_cases")
    if (report["definitions"] != META or source["models"] != list(MODELS)
            or [old["definitions"]["arms"][k] for k in (6, 0)] != ["AC", "AIsame"]):
        raise ValueError("Changed model order")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        previous = old["folds"][i]
        if (row["outer"] != i or previous["outer"] != i or set(row["matched"]) != set(CELLS)
                or set(row["endpoints"]) != set(CELLS) or set(row["shared"]) != set(ROUTES)):
            raise ValueError("Changed folds or label cells")
        for target in TYPES:
            h, p, n = _check_panel(row[target], previous[target], source, target, i)
            for name, (task, positive, negative) in CELLS.items():
                if task == target:
                    a, b = _select(positive), _select(negative)
                    hist = h[np.ix_(a, b)].sum((0, 1))
                    _check_cell(row["endpoints"][name], row["matched"][name], hist, (p[a].sum(), n[b].sum()))
        _joint_support(row)
        for key in ROUTES:
            for (a, j, b, k), shared in zip(BRIDGES, row["shared"][key], strict=True):
                if len(shared) != 7 or any(type(v) != int for v in shared):
                    raise ValueError("Invalid shared record counts")
                _check_shared(shared, row["endpoints"][a][key][j], row["endpoints"][b][key][k])


def analyze():
    locks = steady.locked()
    labels, fold = index()
    if not labels.any(1).all():
        raise ValueError("A negative without any companion label must have NORM")
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in (*BASES, "AJ", *CONTROLS, "AJoff")):
            raise ValueError("Changed AJ grid")
        rows.append(_fold(y, _load(MODELS, i, y.shape, locks)[0], i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aj_pairs", analyze())
