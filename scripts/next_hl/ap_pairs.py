"""AO and AP on identical grouped-fit pairs, anchored to the locked AL scores."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import ak_pairs, allocation, allocation_design, allocation_history, ao_pairs
from . import innovation, scatter, steady, transport, warp
from .ae_pairs import GROUPS, TYPES, _describe, _shared
from .allocation_cases import CLASSES, MODELS, STRATA
from .ao_pairs import CELLS, CD, FOCUS, HY, OTHER, ST
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS


# Append five bits to AO's published 12. The extra upper bits retain AJ's
# fixed low-probability pool on each side without changing any rank.
ADDED = ("AP", "APabs", "APsort", "APq", "APr")
ARMS = (*ao_pairs.ARMS, *ADDED)
WIDTH = 1 << len(ARMS)
WEIGHTS = 1 << np.arange(len(ARMS)-1, -1, -1)
ERROR = {k: ((np.arange(WIDTH) & w) != 0).astype(np.int8)
         for k, w in zip(ARMS, WEIGHTS, strict=True)}
AL, AO, AP = (ERROR[k] for k in ("AL", "AO", "AP"))
FLIP = {k: v != AL for k, v in ERROR.items()}
PREVIOUS = ("AO", "AN", "AC", "ALsame")
NEW = ~np.logical_or.reduce([FLIP[k] for k in PREVIOUS])
UNSEEN = ~np.logical_or.reduce([FLIP[k] for k in ao_pairs.ARMS])
DROP, OLD_DROP = AP-ERROR["APq"], AO-ERROR["AOq"]
GAIN = {k: AL-v for k, v in ERROR.items()}
GAIN.update(both=(AL-AP)*(AO == AP), ao_only=(AL-AO)*(AP == AL), ap_only=(AL-AP)*(AO == AL),
            direct=AO-AP, undo=(AO-AP)*(AP == AL), new=(AL-AP)*NEW, unseen=(AL-AP)*UNSEEN,
            exclusive=(AL-AP)*UNSEEN*~(FLIP["APabs"] | FLIP["APsort"] | FLIP["APq"] | FLIP["APr"]),
            drop_r=DROP, drop_q=AP-ERROR["APr"], ao_drop_r=OLD_DROP, ao_drop_q=AO-ERROR["AOr"],
            restore=DROP*(AP != AL), extra=DROP*(AP == AL), same_drop=DROP*(OLD_DROP == DROP),
            opposite_drop=DROP*(OLD_DROP == -DROP), only_drop=DROP*(OLD_DROP == 0))
TRACK = ("AO", "AP", "both", "ao_only", "ap_only", "direct", "new", "unseen", "drop_r", "drop_q")
WITHIN = (("AO", "AP"), ("ao_only", "ap_only"), ("both", "ap_only"))
MATCHES = {"AP": ("AL", "AP", ()), "ao_only": ("AL", "AO", ("AP",)),
           "ap_only": ("AL", "AP", ("AO",)), "new": ("AL", "AP", PREVIOUS),
           "drop_r": ("AP", "APq", ())}
COLUMNS = {k: (a, b, *(h for h in ARMS if h not in (a, b))) for k, (a, b, _) in MATCHES.items()}
START = {k: (0, *(COLUMNS[k].index(h) for h in others)) for k, (_, _, others) in MATCHES.items()}
ALIAS = {"APbase": "AL", "APoff": "AC"}
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells={k: list(v) for k, v in CELLS.items()},
    focus=list(FOCUS), tracked=list(TRACK),
    rank2="Sparse slots and half-counts in 32 x 32 x 131072. Positive then negative endpoint "
          "bits: fixed AJ low pool, >=5 usable beats, three companion labels. Then raw-score "
          "error bits in arm order MSB first, using shared < and <= layers. Ties in ordinary "
          "pairs by companion bits and arm. except001 = 0** except 001. rest = 0** except 000.",
    tiny="Fixed AJ pool: each endpoint AC, ALsame and AJ probabilities <=.5, positive ALsame <=.05.",
    changes="Each arm starts at AL. both, ao_only and ap_only split coincident and exclusive "
            "changes by AO and AP. direct AO to AP equals undo (-ao_only) plus ap_only. new "
            "requires AO, AN, AC and ALsame unchanged from AL. unseen requires all 12 AO panel "
            "arms unchanged. exclusive additionally requires APabs, APsort, APq and APr unchanged. "
            "drop_r/drop_q compare AP to refitted APq/APr. Prefix ao_ uses AO to AOq/AOr. "
            "restore and extra partition drop_r at AP != AL and AP = AL. same_drop, opposite_drop, "
            "only_drop split drop_r by sign of ao_drop_r. All conditions apply per half-layer.",
    endpoints=ao_pairs.META["endpoints"], within=[list(v) for v in WITHIN],
    shared="Per contrast in within, positive then negative: touched in both, ++, +-, -+, --, "
           "two nets x2 on shared records. Both includes zero-net endpoints.",
    support="Matching and endpoint tables use both sides >=5 beats. Every matched triple "
            "requires all three records supported. Counts share endpoints, including controls.",
    matched=dict(columns={k: list(v) for k, v in COLUMNS.items()},
                 starting_columns={k: list(v) for k, v in START.items()},
                 rule=ao_pairs.META["matched"]["rule"]))


def _select(pattern, support, tiny):
    return np.tile(ao_pairs._select(pattern, support), 2) & np.repeat(
        np.array([not tiny, True]), 16)


def _panel(labels, raw, target, beats, old_prob):
    """Stream pairs in batches. Do not allocate a dense 32 x 32 x 2**17 array."""
    if (labels.dtype != bool or labels.shape != (len(labels), 5) or not labels.any(1).all()
            or raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all()
            or beats.shape != (len(labels),) or not np.isfinite(beats).all()
            or (beats < 0).any() or (beats % 1).any() or old_prob.shape != (3, len(labels))
            or not np.isfinite(old_prob).all() or (old_prob < 0).any() or (old_prob > 1).any()):
        raise ValueError("Invalid labels, scores, beat counts or AJ reference probabilities")
    truth = labels[:, CLASSES.index(target)]
    tiny = (old_prob <= .5).all(0) & (~truth | (old_prob[1] <= .05))
    kind = 16*tiny + 8*(beats >= 5) + labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ [4, 2, 1]
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking support")
    ties = np.zeros((8, 8, len(ARMS)), np.int64)
    changed = np.logical_or.reduce([GAIN[k] != 0 for k in TRACK])
    chunks, events = [], []
    for start in range(0, len(p), 48):
        pos = p[start:start+48]
        cell = (32*kind[pos, None]+kind[n])*WIDTH
        a, b = raw.T[pos, None], raw.T[n]
        i, j, k = np.nonzero(a == b)
        np.add.at(ties, (kind[pos[i]] % 8, kind[n[j]] % 8, k), 1)
        for compare in (np.less, np.less_equal):
            code = compare(a, b) @ WEIGHTS
            chunks.append(np.unique(cell + code, return_counts=True))
            i, j = np.nonzero(changed[code])
            events.append(np.array([pos[i], n[j], code[i, j]]))
    slot, count = (np.concatenate(v) for v in zip(*chunks, strict=True))
    slots, inv = np.unique(slot, return_inverse=True)
    mass = np.zeros(len(slots), np.int64)
    np.add.at(mass, inv, count)
    panel = dict(positive=np.bincount(kind[p], minlength=32).tolist(),
                 negative=np.bincount(kind[n], minlength=32).tolist(),
                 ties=ties.tolist(), rank2=[slots.tolist(), mass.tolist()])
    return panel, np.concatenate(events, axis=1), kind


def _hist(panel, pos, neg):
    slot, mass = map(np.asarray, panel["rank2"])
    cell, code = np.divmod(slot, WIDTH)
    use = pos[cell//32] & neg[cell % 32]
    return code[use], mass[use]


def _mass(hist, gain):
    code, mass = hist
    return [int(mass[gain[code] == sign].sum()) for sign in (1, -1)]


def summary(report, cell, route="AP", *, support="**", tiny=False, flips=None):
    """Support and AJ restrictions change denominators. AL-relative flip filters do not."""
    task, positive, negative = CELLS[cell]
    a, b = support
    pos, neg = _select(positive, a, tiny), _select(negative, b, tiny)
    gain = GAIN[route].copy()
    for name, value in (flips or {}).items():
        if value not in (0, 1):
            raise ValueError("Expected binary flip")
        gain *= FLIP[name] == value
    fixed, added, pairs, whole = [], [], [], []
    for row in report["folds"]:
        panel = row[task]
        h = _hist(panel, pos, neg)
        x, y = _mass(h, gain)
        fixed.append(x/2)
        added.append(y/2)
        pairs.append(int(h[1].sum())//2)
        whole.append(sum(panel["positive"])*sum(panel["negative"]))
    net = [x-y for x, y in zip(fixed, added, strict=True)]

    def mean(denom):
        if denom and all(denom):
            return float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(denom))

    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(whole))


def _endpoints(events, use):
    p, n, code = events[:, use[events[0]] & use[events[1]]]
    counts = {}
    for name in TRACK:
        gain = GAIN[name][code]
        counts[name] = [np.column_stack([np.bincount(side[gain == sign], minlength=len(use))
                                         for sign in (1, -1)]) for side in (p, n)]
    ends = {k: [_describe(s) for s in sides] for k, sides in counts.items()}
    shared = [[_shared(a, b) for a, b in zip(counts[x], counts[y], strict=True)] for x, y in WITHIN]
    return ends, shared


def _fold(labels, raw, outer, beats, prob):
    row = dict(outer=outer, endpoints={}, shared={}, matched={})
    for target in TYPES:
        c = CLASSES.index(target)
        row[target], events, kind = _panel(labels, raw[:, :, c], target, beats, prob[:, :, c])
        for name in FOCUS:
            task, positive, negative = CELLS[name]
            if task != target:
                continue
            use = np.where(labels[:, c], _select(positive, "1", False)[kind],
                           _select(negative, "1", False)[kind])
            row["endpoints"][name], row["shared"][name] = _endpoints(events, use)
            row["matched"][name] = {
                route: ak_pairs._matched(labels, raw[[ARMS.index(k) for k in columns], :, c],
                                         c, use, START[route]) for route, columns in COLUMNS.items()}
    return row


def _counts(panel, pos, neg):
    return [int(np.asarray(panel[k])[sel].sum()) for k, sel in zip(
        ("positive", "negative"), (pos, neg), strict=True)]


def _project(hist, names):
    code, mass = hist
    bits = np.zeros(len(code), np.int64)
    for name in names:
        bits = 2*bits + ERROR[ALIAS.get(name, name)][code]
    out = np.zeros(1 << len(names), np.int64)
    np.add.at(out, bits, mass)
    return out


def _check_panel(panel, old, source, threshold, target, i):
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    slot, mass = map(np.asarray, panel["rank2"])
    if (any(x.dtype.kind != "i" for x in (p, n, ties, slot, mass)) or p.shape != (32,)
            or n.shape != (32,) or ties.shape != (8, 8, len(ARMS)) or min(p.min(), n.min(), ties.min()) < 0
            or slot.ndim != 1 or not slot.size or slot.shape != mass.shape or slot[0] < 0
            or slot[-1] >= 1024*WIDTH or (np.diff(slot) <= 0).any() or mass.min() <= 0):
        raise ValueError("Invalid AP pair histogram")
    cell, code = np.divmod(slot, WIDTH)
    totals = np.zeros(1024, np.int64)
    np.add.at(totals, cell, mass)
    if not np.array_equal(totals.reshape(32, 32), 2*p[:, None]*n):
        raise ValueError("Changed AP support or low-pool denominator")
    # Collapse only the AJ pool flag and five AP bits to reconstruct all 12 AO bits.
    old_slot = ((cell//32 % 16)*16 + cell % 16)*ak_pairs.WIDTH + (code >> len(ADDED))
    slots, index = np.unique(old_slot, return_inverse=True)
    counts = np.zeros(len(slots), np.int64)
    np.add.at(counts, index, mass)
    if ([slots.tolist(), counts.tolist()] != old["rank2"]
            or ties[:, :, :len(ao_pairs.ARMS)].tolist() != old["ties"]
            or p.reshape(2, 16).sum(0).tolist() != old["positive"]
            or n.reshape(2, 16).sum(0).tolist() != old["negative"]):
        raise ValueError("Changed AO support-specific joint ranks")
    for key, (task, pattern) in GROUPS.items():
        if task != target:
            continue
        use = _select(pattern, "*", False)
        ref = source["groups"][key]["patterns"][i]
        out = _project(_hist(panel, use, use), MODELS[3:])
        joint = np.zeros_like(out)
        for bits, count in ref["rank2"].items():
            joint[int(bits[3:], 2)] += count
        idx = [ARMS.index(ALIAS.get(k, k)) for k in MODELS[3:]]
        if (not np.array_equal(out, joint)
                or _counts(panel, use, use) != [ref["positive"], ref["negative"]]
                or ties[np.ix_(use[:8], use[:8])].sum((0, 1))[idx].tolist() != ref["ties"][3:]):
            raise ValueError("Changed registered AP pair outcomes")
    for label, group in zip(("STTC_MI", "HYP_no_STTC", *STRATA), FOCUS[:-1], strict=True):
        task, positive, negative = CELLS[group]
        if task != target:
            continue
        for pool, ref in threshold["groups"][label].items():
            if pool == "corners":
                continue
            tiny = pool.startswith("tiny")
            pos, neg = _select(positive, "*", tiny), _select("000" if pool.endswith("norm")
                                                           else negative, "*", tiny)
            h = _hist(panel, pos, neg)
            if (_counts(panel, pos, neg) != [ref["positive"], ref["negative"]]
                    or any(_mass(h, GAIN[k]) != [2*a, 2*b] for k, (a, b) in ref["arms"].items())):
                raise ValueError("Changed AJ pool or historical raw-score ranks")


def _check_history(panel, history, source, i):
    for k in STRATA:
        hist = _hist(panel, _select("0"+k, "*", False), _select("0**", "*", False))
        if _project(hist, ("AC", "AL", "AP")).tolist() != source[
                "hyp_no_sttc_by_positive"][k]["folds"][i]["rank2"]:
            raise ValueError("Changed HYP strata")
    for pool, name in zip(allocation_history.POOLS, (CD, OTHER, HY), strict=True):
        for key in STRATA:
            pos, neg = (_select(v, b, False) for v, b in zip(CELLS[name][1:], key, strict=True))
            counts = _project(_hist(panel, pos, neg), allocation_history.SCORES)
            part = allocation_history._support_row(*_counts(panel, pos, neg), counts.tolist())
            if part != history[pool][key]["folds"][i]:
                raise ValueError("Changed AP history by support")
    old = FLIP["AC"] & FLIP["ALsame"] & FLIP["AK"]
    for key, pool in (("all", "0**"), ("norm", "000")):
        hist = _hist(panel, _select("001", "*", False), _select(pool, "*", False))
        a, b = _mass(hist, (1-2*AL)*old)
        for name, prior in history["folds"][i][key]["arms"].items():
            now = ERROR[ALIAS.get(name, name)]
            fixed, added = _mass(hist, AL-now)
            recovered, lost = _mass(hist, (AL-now)*old)
            shared = _mass(hist, AL*now)[0]
            if prior != dict(old_fixed=a/2, old_added=b/2, fixed=fixed/2, added=added/2,
                             recovered=recovered/2, lost=lost/2, shared=shared/2):
                raise ValueError("Changed AL history")


def _check_matches(rows, hist, sizes):
    signs = {"repair": (-1, -1), "loss": (1, 1), "bracket": (1, -1)}
    if set(rows) != set(MATCHES):
        raise ValueError("Missing AP matching contrast")
    for route, columns in COLUMNS.items():
        starting = START[route]
        if set(rows[route]) != set(signs):
            raise ValueError("Missing AP comparison")
        for key, m in rows[route].items():
            a, b, union = m["negatives"]
            eligible, n = m["eligible"], m["n"]
            gaps, flips = (np.asarray(m[k]) for k in ("sums", "flips2"))
            if (any(type(v) != int for v in (a, b, union, eligible, n))
                    or not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                    or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                    or gaps.shape != (2, len(columns)) or flips.shape != gaps.shape
                    or not np.isfinite(gaps).all() or not n and gaps.any()
                    or flips.dtype.kind != "i" or flips.min() < 0 or flips.max() > 2*n
                    or flips[:, starting].any() or flips[1, 1]):
                raise ValueError("Impossible AP matched support or margin")
            bracket = key == "bracket"
            oriented = gaps*np.array(signs[key])[:, None]
            if not bracket:
                if 2*eligible > _mass(hist, GAIN[route])[int(key == "loss")]:
                    raise ValueError("More matches than reversals")
                oriented[0, 1] *= -1
            if (flips[0, 1] != (0 if bracket else 2*n) or oriented[:, [*starting, 1]].min() < 0
                    or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
                raise ValueError("Changed AP matched signs or margin ratio")


def _check_cell(row, name):
    task, positive, negative = CELLS[name]
    pos, neg = _select(positive, "1", False), _select(negative, "1", False)
    sizes = _counts(row[task], pos, neg)
    hist = _hist(row[task], pos, neg)
    ends = row["endpoints"][name]
    if set(ends) != set(TRACK):
        raise ValueError("Missing AP endpoint route")
    for key, sides in ends.items():
        mass = _mass(hist, GAIN[key])
        for side, size, bound in zip(sides, sizes, sizes[::-1], strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = side
            if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(size, sum(mass))
                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num or [fixed, added] != mass
                    or not -min(added, 2*bound) <= lo <= 0 <= hi <= min(fixed, 2*bound)
                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                raise ValueError("Changed AP endpoint support or mass")
    for (x, y), shared in zip(WITHIN, row["shared"][name], strict=True):
        for a, b, item in zip(ends[x], ends[y], shared, strict=True):
            count, pp, pm, mp, mm, u, v = item
            if (any(type(z) != int for z in item) or min(pp, pm, mp, mm) < 0
                    or not pp+pm+mp+mm <= count <= min(a[0], b[0])
                    or pp+pm > a[2] or pp+mp > b[2] or mp+mm > a[3] or pm+mm > b[3]
                    or not -a[5] <= u <= a[4] or not -b[5] <= v <= b[4]):
                raise ValueError("Changed AP shared endpoint counts")
    _check_matches(row["matched"][name], hist, sizes)


def check_public(report):
    """Validate the public ledger without reading any private predictions."""
    old, source, history, threshold = map(_read, ("ao_pairs", "allocation_cases",
                                                "allocation_history", "ao_threshold"))
    allocation_history.check_public(history, source)
    if (report["definitions"] != META or old["definitions"] != ao_pairs.META
            or source["models"] != list(MODELS)):
        raise ValueError("Changed AP arm order or definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        if row["outer"] != i or any(set(row[k]) != set(FOCUS) for k in ("endpoints", "shared", "matched")):
            raise ValueError("Changed AP fold or focus group")
        for target in TYPES:
            _check_panel(row[target], old["folds"][i][target], source, threshold["folds"][i], target, i)
        _check_history(row["HYP"], history, source, i)
        for name in FOCUS:
            _check_cell(row, name)


def analyze():
    locks = {**steady.locked(), **scatter.locked(), **warp.locked(), **transport.locked(),
             **innovation.locked(), **allocation.locked()}
    labels, fold = index()
    beats = allocation_design.diagnostics(fold)[:, 0, 0, 0]
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in ARMS):
            raise ValueError("Changed historical grid")
        raw, prob = _load((*ARMS, "AJ", "AJsame"), i, y.shape, locks)
        if not np.array_equal(prob[-1], prob[ARMS.index("ALsame")]):
            raise ValueError("Changed AJ reference")
        old_prob = prob[[ARMS.index("AC"), ARMS.index("ALsame"), -2]]
        rows.append(_fold(y, raw[:len(ARMS)], i, beats[fold == i], old_prob))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ap_pairs", analyze())
