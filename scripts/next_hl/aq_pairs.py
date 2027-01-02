"""Which grouped-fit AO reversals survive AP and AQ on the same endpoints?"""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ap_pairs, passage, passage_design, passage_history
from .ae_matched import _triples
from .ae_pairs import GROUPS, TYPES, _describe, _shared
from .ao_pairs import CELLS, CD, FOCUS, HY, OTHER, ST
from .ap_pairs import _counts, _select
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .passage_cases import CLASSES, MODELS, STRATA
from .split import FOLDS


ADDED = ("AQ", "AQflat", "AQshift", "AQq", "AQr")
ARMS = (*ap_pairs.ARMS, *ADDED)
WIDTH = 1 << len(ARMS)
WEIGHTS = 1 << np.arange(len(ARMS)-1, -1, -1, dtype=np.int64)
BIT = dict(zip(ARMS, WEIGHTS, strict=True))
BIT.update(AQbase=BIT["AL"], AQoff=BIT["AC"])
HEADS = ("AL", "AO", "AP", "AQ")
PATTERNS = tuple(f"{i:03b}" for i in range(1, 8))
DIRECT = {"ao_ap": ("AO", "AP"), "ao_aq": ("AO", "AQ"), "ap_aq": ("AP", "AQ")}
DELETIONS = {f"{k.lower()}_drop_{s}": (k, k+t)
             for k in HEADS[1:] for s, t in (("q", "r"), ("r", "q"))}
TRACK = (*HEADS[1:], *PATTERNS, *DIRECT, *DELETIONS)
SHARED = (("100", "011"), ("010", "001"), ("ao_ap", "ao_aq"), ("AQ", "aq_drop_q"))
MATCH = ("100", "011", "010", "001")
COLUMNS = (*HEADS, *(k for k in ARMS if k not in HEADS))
POOLS = {name: (name, "11", False) for name in FOCUS}
for key, cell in (("cd", CD), ("norm", "HYP_001_norm"), ("rest", "HYP_001_rest")):
    POOLS[key+"_tiny"] = (cell, "11", True)
    if cell != CD:
        POOLS[key] = (cell, "11", False)
for support in STRATA[:-1]:
    POOLS["cd_"+support] = (CD, support, False)

META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells={k: list(v) for k, v in CELLS.items()},
    rank2="Sparse slots and half counts in 32 x 32 x 2^22. Positive then negative type, each "
          "with AJ low and >=5 beats flags then three companion labels. Raw error bits MSB first "
          "in arm order, shared < and <= layers. Ties in whole pairs by label bits and arm.",
    tiny=ap_pairs.META["tiny"], pools={k: list(v) for k, v in POOLS.items()},
    changes="Arm names compare AL to arm. Three-bit patterns flag AO, AP, AQ changes from AL "
            "in this order. Sign is AL repair (+) or new error (-). Directed steps use the "
            "specified starting and ending scores, including actual refitted deletions.",
    steps={k: list(v) for k, v in {**DIRECT, **DELETIONS}.items()}, tracked=list(TRACK),
    endpoints=ap_pairs.META["endpoints"], within=[list(v) for v in SHARED],
    shared=ap_pairs.META["shared"],
    matched=dict(columns=list(COLUMNS), patterns=list(MATCH), focus=list(FOCUS),
                 rule="Same fold, positive, exact five negative labels, all >=5 beats. Strict "
                      "four-head ranks. Match each flip pattern to a four-head unchanged pair "
                      "with minimum signed AL margin distance, repair to common wrong and loss "
                      "to common correct. Bracket: common correct vs common wrong minimizing "
                      "max then sum of absolute AL margins. Input order breaks ties. One triple "
                      "per positive per comparison, then keep absolute ratio <=2. Signed sums "
                      "and flips x2 vs AL on each side. Negatives may repeat."))


def _errors(code, name):
    return ((code & BIT[name]) != 0).astype(np.int8)


def _gain(code, route):
    if route in PATTERNS:
        al = _errors(code, "AL")
        use = np.ones(code.shape, bool)
        for k, flag in zip(HEADS[1:], route, strict=True):
            use &= (_errors(code, k) != al) == int(flag)
        return (2*al-1)*use
    a, b = DIRECT.get(route, DELETIONS.get(route, ("AL", route)))
    return _errors(code, a)-_errors(code, b)


def _panel(labels, raw, target, beats, old_prob):
    """Encode only occupied slots. Never allocate a dense 2**32 table."""
    if (labels.dtype != bool or labels.shape != (len(labels), 5) or not labels.any(1).all()
            or raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all()
            or beats.shape != (len(labels),) or not np.isfinite(beats).all()
            or (beats < 0).any() or (beats % 1).any() or old_prob.shape != (3, len(labels))
            or not np.isfinite(old_prob).all() or (old_prob < 0).any() or (old_prob > 1).any()):
        raise ValueError("Invalid labels, scores, beat counts or AJ probabilities")
    truth = labels[:, CLASSES.index(target)]
    tiny = (old_prob <= .5).all(0) & (~truth | (old_prob[1] <= .05))
    kind = 16*tiny + 8*(beats >= 5) + labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ [4, 2, 1]
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking pool")
    ties = np.zeros((8, 8, len(ARMS)), np.int64)
    relevant = sum(BIT[k] for k in (*HEADS, *(b for _, b in DELETIONS.values())))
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
            # Only pairs where the tracked rankings disagree can affect endpoints.
            mask = code & relevant
            i, j = np.nonzero((mask != 0) & (mask != relevant))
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


def _mass(hist, route, flips=None):
    code, mass = hist
    gain = _gain(code, route)
    for name, value in (flips or {}).items():
        if value not in (0, 1):
            raise ValueError("Expected a binary AL-relative flip")
        gain *= (_gain(code, name) != 0) == value
    return [int(mass[gain == sign].sum()) for sign in (1, -1)]


def _selectors(cell, support, tiny):
    target, positive, negative = CELLS[cell]
    a, b = support
    return target, _select(positive, a, tiny), _select(negative, b, tiny)


def summary(report, cell, route="AQ", *, support="11", tiny=False, flips=None):
    """Restrict the denominator by endpoint type, never by rank changes."""
    target, pos, neg = _selectors(cell, support, tiny)
    fixed, added, pairs = [], [], []
    for row in report["folds"]:
        hist = _hist(row[target], pos, neg)
        a, b = _mass(hist, route, flips)
        fixed.append(a/2)
        added.append(b/2)
        pairs.append(int(hist[1].sum())//2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]
    delta = None
    if pairs and all(pairs):
        delta = float(sum(Fraction(x)/d for x, d in zip(net, pairs, strict=True))/len(pairs))
    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=delta)


def _endpoints(events, use):
    p, n, code = events[:, use[events[0]] & use[events[1]]]
    counts = {}
    for route in TRACK:
        gain = _gain(code, route)
        counts[route] = [np.column_stack([np.bincount(side[gain == sign], minlength=len(use))
                                          for sign in (1, -1)]) for side in (p, n)]
    ends = {k: [_describe(s) for s in sides] for k, sides in counts.items()}
    shared = [[_shared(a, b) for a, b in zip(counts[x], counts[y], strict=True)] for x, y in SHARED]
    return ends, shared


def _matched(labels, scores, c, use):
    """Restrict the changed side to an exact pattern, controls to all-four agreement."""
    neg = np.flatnonzero(use & ~labels[:, c])
    exact = labels[neg] @ (1 << np.arange(5))
    rows = {k+"_"+s: [] for k in MATCH for s in ("repair", "loss")}
    for p in np.flatnonzero(use & labels[:, c]):
        gap = (scores[:4, p, None]-scores[:4, neg]).T
        code = ((gap[:, 1:] > 0) != (gap[:, :1] > 0)) @ [4, 2, 1]
        strict = (gap != 0).all(1)
        # _controls uses signs to select cases and the first margin for distance.
        for key in MATCH:
            case = code == int(key, 2)
            if not (strict & case).any():
                continue
            side = np.where(strict & (case | (code == 0)), gap[:, 0], 0)
            test = np.column_stack((side, side, np.where(case, -side, side)))
            for suffix, pair in zip(("repair", "loss"), af_pairs._controls(test, exact), strict=True):
                if pair is not None:
                    rows[key+"_"+suffix].append((p, neg[pair[0]], neg[pair[1]]))
    rows["bracket"] = _triples(labels, c, scores[:4], use)
    out = {}
    for key, triples in rows.items():
        record = af_pairs._match(triples, scores)
        p, a, b = np.asarray(triples, int).reshape(-1, 3).T
        gap = np.stack([scores[:, p]-scores[:, n] for n in (a, b)])
        dist = np.abs(gap[:, 0])
        keep = dist.max(0) <= 2*dist.min(0)
        cost = (gap < 0).astype(int) + (gap <= 0)
        record["flips2"] = np.abs(cost-cost[:, :1])[:, :, keep].sum(2).tolist()
        out[key] = record
    return out


def _fold(labels, raw, outer, beats, prob):
    row = dict(outer=outer, endpoints={}, shared={}, matched={})
    for target in TYPES:
        c = CLASSES.index(target)
        row[target], events, kind = _panel(labels, raw[:, :, c], target, beats, prob[:, :, c])
        scores = raw[[ARMS.index(k) for k in COLUMNS], :, c]
        for name, spec in POOLS.items():
            task, pos, neg = _selectors(*spec)
            if task != target:
                continue
            use = np.where(labels[:, c], pos[kind], neg[kind])
            row["endpoints"][name], row["shared"][name] = _endpoints(events, use)
            if name in FOCUS:
                row["matched"][name] = _matched(labels, scores, c, use)
    return row


def _project(hist, names):
    code, mass = hist
    bits = np.zeros(len(code), np.int64)
    for name in names:
        bits = 2*bits + _errors(code, name)
    result = np.zeros(1 << len(names), np.int64)
    np.add.at(result, bits, mass)
    return result.tolist()


def _check_panel(panel, old, cases, target, i):
    slot, mass = map(np.asarray, panel["rank2"])
    ties = np.asarray(panel["ties"])
    if (slot.dtype.kind != "i" or mass.dtype.kind != "i" or slot.ndim != 1 or not slot.size
            or slot.shape != mass.shape or slot[0] < 0 or slot[-1] >= 1024*WIDTH
            or (np.diff(slot) <= 0).any() or mass.min() <= 0 or ties.dtype.kind != "i"
            or ties.shape != (8, 8, len(ARMS)) or ties.min() < 0):
        raise ValueError("Invalid AQ joint histogram")
    # The previous 17 bits include both beat flags and both fixed AJ flags.
    slots, inv = np.unique(slot >> len(ADDED), return_inverse=True)
    counts = np.zeros(len(slots), np.int64)
    np.add.at(counts, inv, mass)
    if ([slots.tolist(), counts.tolist()] != old["rank2"]
            or ties[:, :, :-len(ADDED)].tolist() != old["ties"]
            or any(panel[k] != old[k] for k in ("positive", "negative"))):
        raise ValueError("Changed AP joint ranks, support or AJ pool")
    for key, (task, pattern) in GROUPS.items():
        if task != target:
            continue
        use = _select(pattern, "*", False)
        ref = cases["groups"][key]["patterns"][i]
        joint = np.zeros(1 << len(MODELS[3:]), np.int64)
        for bits, count in ref["rank2"].items():
            joint[int(bits[3:], 2)] += count
        idx = [ARMS.index({"AQbase": "AL", "AQoff": "AC"}.get(k, k)) for k in MODELS[3:]]
        if (_project(_hist(panel, use, use), MODELS[3:]) != joint.tolist()
                or _counts(panel, use, use) != [ref["positive"], ref["negative"]]
                or ties[np.ix_(use[:8], use[:8])].sum((0, 1))[idx].tolist() != ref["ties"][3:]):
            raise ValueError("Changed registered AQ joint outcomes")


def _check_history(panel, history, cases, i):
    for key in STRATA:
        _, p, n = _selectors("HYP_0"+key+"_0", "**", False)
        if _project(_hist(panel, p, n), ("AC", "AL", "AQ")) != cases[
                "hyp_no_sttc_by_positive"][key]["folds"][i]["rank2"]:
            raise ValueError("Changed AQ HYP stratum")
    for pool, cell in zip(passage_history.POOLS, (CD, OTHER, HY), strict=True):
        for key in STRATA:
            _, p, n = _selectors(cell, key, False)
            counts = _project(_hist(panel, p, n), passage_history.SCORES)
            part = passage_history._support_row(*_counts(panel, p, n), counts)
            if part != history[pool][key]["folds"][i]:
                raise ValueError("Changed AQ history by support")
    for key, cell in (("all", CD), ("norm", "HYP_001_norm")):
        _, p, n = _selectors(cell, "**", False)
        hist = _hist(panel, p, n)
        old = dict(AC=1, ALsame=1, AK=1)
        for name, prior in history["folds"][i][key]["arms"].items():
            fixed, added = _mass(hist, name)
            recovered, lost = _mass(hist, name, old)
            shared = _project(hist, ("AL", name))[3]
            if [fixed, added, recovered, lost, shared] != [
                    2*prior[k] for k in ("fixed", "added", "recovered", "lost", "shared")]:
                raise ValueError("Changed AQ outcomes on previous AL reversals")


def _check_matches(rows, hist, sizes):
    expected = {k+"_"+s for k in MATCH for s in ("repair", "loss")} | {"bracket"}
    if set(rows) != expected:
        raise ValueError("Missing AQ comparison")
    for key, row in rows.items():
        bracket = key == "bracket"
        loss = key.endswith("loss")
        a, b, union = row["negatives"]
        eligible, n = row["eligible"], row["n"]
        gaps, flips = (np.asarray(row[k]) for k in ("sums", "flips2"))
        if (any(type(v) != int for v in (a, b, union, eligible, n))
                or not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                or gaps.shape != (2, len(COLUMNS)) or flips.shape != gaps.shape
                or not np.isfinite(gaps).all() or not n and gaps.any()
                or flips.dtype.kind != "i" or flips.min() < 0 or flips.max() > 2*n):
            raise ValueError("Impossible AQ matched support or margins")
        bits = np.array([0, *(int(x) for x in ("000" if bracket else key[:3]))])
        signs = np.array([1 if loss or bracket else -1, 1 if loss else -1])
        oriented = gaps[:, :4]*signs[:, None]
        oriented[0] *= 1-2*bits
        if (not bracket and 2*eligible > _mass(hist, key[:3])[int(loss)]
                or not np.array_equal(flips[0, :4], 2*n*bits) or flips[1, :4].any()
                or oriented.min() < 0 or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
            raise ValueError("Changed AQ matched flips, signs or ratio")


def _check_cell(row, name):
    target, p, n = _selectors(*POOLS[name])
    panel = row[target]
    sizes, hist = _counts(panel, p, n), _hist(panel, p, n)
    ends = row["endpoints"][name]
    if set(ends) != set(TRACK):
        raise ValueError("Missing AQ endpoint contrast")
    for key, sides in ends.items():
        mass = _mass(hist, key)
        for side, size, bound in zip(sides, sizes, sizes[::-1], strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = side
            if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(size, sum(mass))
                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num or [fixed, added] != mass
                    or not -min(added, 2*bound) <= lo <= 0 <= hi <= min(fixed, 2*bound)
                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                raise ValueError("Changed AQ endpoint support or mass")
    for (x, y), shared in zip(SHARED, row["shared"][name], strict=True):
        for a, b, item in zip(ends[x], ends[y], shared, strict=True):
            count, pp, pm, mp, mm, u, v = item
            if (any(type(z) != int for z in item) or min(pp, pm, mp, mm) < 0
                    or not pp+pm+mp+mm <= count <= min(a[0], b[0])
                    or pp+pm > a[2] or pp+mp > b[2] or mp+mm > a[3] or pm+mm > b[3]
                    or not -a[5] <= u <= a[4] or not -b[5] <= v <= b[4]):
                raise ValueError("Changed AQ shared endpoints")
    if name in FOCUS:
        _check_matches(row["matched"][name], hist, sizes)


def check_public(report):
    """Reconcile sparse ranks, endpoints and matches using only public grouped-fit tables."""
    old, cases, history = map(_read, ("ap_pairs", "passage_cases", "passage_history"))
    passage_history.check_public(history, cases)
    if (report["definitions"] != META or old["definitions"] != ap_pairs.META
            or cases["models"] != list(MODELS)):
        raise ValueError("Changed AQ arm order or definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        if (row["outer"] != i or any(set(row[k]) != set(POOLS) for k in ("endpoints", "shared"))
                or set(row["matched"]) != set(FOCUS)):
            raise ValueError("Changed AQ fold or focus group")
        for target in TYPES:
            _check_panel(row[target], old["folds"][i][target], cases, target, i)
        _check_history(row["HYP"], history, cases, i)
        for name in POOLS:
            _check_cell(row, name)


def analyze():
    locks = {}
    for module in (ap_pairs.steady, ap_pairs.scatter, ap_pairs.warp, ap_pairs.transport,
                   ap_pairs.innovation, ap_pairs.allocation, passage):
        locks.update(module.locked())
    labels, fold = index()
    beats = passage_design.diagnostics(fold)[:, 0, 0, 0]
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
    result = dict(definitions=META, folds=rows)
    check_public(result)
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aq_pairs", analyze())
