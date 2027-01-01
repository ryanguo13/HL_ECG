"""Cross AJ and AK on the identical grouped-fit pairs and fold-local records."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, aj_pairs, scatter, steady
from .ae_matched import _triples
from .ae_pairs import GROUPS, TYPES, _check_shared, _describe, _joint_support, _select, _shared
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .scatter_cases import CLASSES, MODELS, STRATA
from .split import FOLDS


ARMS = (*MODELS, "AJ")
WIDTH = 1 << len(ARMS)
WEIGHTS = 1 << np.arange(len(ARMS)-1, -1, -1)
ERROR = dict(zip(ARMS, ((np.arange(WIDTH) & WEIGHTS[:, None]) > 0).astype(np.int8), strict=True))
S, J, K, C = (ERROR[k] for k in ("AKsame", "AJ", "AK", "AC"))
# On each shared half-layer undo and extra partition the direct AJ -> AK change.
GAIN = dict(aj=S-J, ak=S-K, ac=C-K, direct=J-K, common=(S-K)*(J == K),
            undo=(J-K)*(K == S), extra=(S-K)*(J == S), back=(S-K)*(K == C),
            new=(S-K)*(C == S), fresh=(S-K)*(C == S)*(J == S))
CONTROLS = ("AKshift", "AKdiag")
CONTROL_BITS = 2*(ERROR["AKshift"] != S) + (ERROR["AKdiag"] != S)
GAIN.update(unique=(S-K)*(CONTROL_BITS == 0), triple=(S-K)*(CONTROL_BITS == 3),
            fresh_unique=GAIN["fresh"]*(CONTROL_BITS == 0))
CELLS = {**aj_pairs.CELLS, "HYP_000_0": ("HYP", "000", "0**"),
         "HYP_010_0": ("HYP", "010", "0**"), "HYP_001_rest": ("HYP", "001", "rest")}
BRIDGES = [*aj_pairs.BRIDGES, ("HYP_001_norm", 0, "HYP_001_rest", 0)]
BRIDGE_ROUTES = ("ak", "direct", "fresh_unique")
WITHIN = (("aj", "ak"), ("undo", "extra"), ("unique", "triple"))
MATCH_ARMS = ("AKsame", "AK", "AJ", "AC", *CONTROLS)
MATCHES = {"ak": (0,), "extra": (0, 2), "fresh_unique": (0, 2, 3, 4, 5)}
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells={k: list(v) for k, v in CELLS.items()},
    rank2="Sparse flat slots and counts in 8 x 8 x 4096. Positive and negative companion "
          "bits, then error bits in arm order, MSB first. Shared <= and < half-layers. "
          "rest denotes 0** excluding 000. A negative in 000 has NORM only.",
    changes="S=AKsame=AJsame. aj and ak start at S, ac starts at AC, direct at AJ. All end "
            "at AK except aj. Common flips from S occur for AJ and AK. Undo restores S, "
            "extra flips where S=AJ. Back restores AC from S, new flips from S=AC, fresh "
            "from S=AC=AJ. Unique and triple have zero and two control flips from S. "
            "Fresh_unique is the intersection of fresh and unique.",
    endpoints=aj_pairs.META["endpoints"],
    shared={**aj_pairs.META["shared"], "bridges": [list(b) for b in BRIDGES],
            "within": [list(b) for b in WITHIN], "routes": list(BRIDGE_ROUTES)},
    matched=dict(columns=list(MATCH_ARMS), starting_columns={k: list(v) for k, v in MATCHES.items()},
                 rule="Strict agreement among starting heads. Same positive, identical five "
                      "negative labels, same fold. Closest signed S margins for AK repair "
                      "vs common error and AK loss vs common correct. Bracket common right "
                      "vs common wrong by minimum max absolute S margin then minimum sum. "
                      "Retain absolute S margin ratios <= 2 after selection. One per positive "
                      "per analysis. Signed margin sums and half-unit flips vs S."))


def _mask(pattern):
    return _select("0**") & ~_select("000") if pattern == "rest" else _select(pattern)


def _panel(labels, raw, target):
    if (labels.dtype != bool or labels.shape != (len(labels), 5) or not labels.any(1).all()
            or raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all()):
        raise ValueError("Expected labeled records and aligned finite raw scores")
    kind = labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ np.array([4, 2, 1])
    truth = labels[:, CLASSES.index(target)]
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking support")
    hist = np.zeros(64*WIDTH, np.int64)
    ties = np.zeros((64, len(ARMS)), np.int64)
    changed = (S != J) | (S != K) | (C != K)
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


def _mass(hist, gain):
    return [int(hist[gain == sign].sum()) for sign in (1, -1)]


def summary(report, cell, route="ak", controls="**"):
    """Condition on control flips, keeping the original cell and output denominators."""
    task, positive, negative = CELLS[cell]
    gain = GAIN[route] * af_pairs._mask(controls, 2)[CONTROL_BITS]
    sub = np.ix_(_mask(positive), _mask(negative))
    fixed, added, pairs, full = [], [], [], []
    for row in report["folds"]:
        h = _dense(row[task])
        hist = h[sub].sum((0, 1))
        a, b = _mass(hist, gain)
        fixed.append(a/2)
        added.append(b/2)
        pairs.append(int(hist.sum())//2)
        full.append(int(h.sum())//2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]

    def mean(denom):
        return (float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(denom))
                if all(denom) else None)

    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(full))


def _endpoints(events, kind, positive, negative):
    p, n, code = events
    use = _mask(positive)[kind[p]] & _mask(negative)[kind[n]]
    p, n, code = events[:, use]
    out = {}
    for name, gain in GAIN.items():
        delta = gain[code]
        out[name] = [np.column_stack([np.bincount(side[delta == sign], minlength=len(kind))
                                     for sign in (1, -1)]) for side in (p, n)]
    return out


def _matched(labels, scores, c, use, starting):
    """Use only the named starting heads and AK to select strict-rank triples."""
    neg = np.flatnonzero(use & ~labels[:, c])
    exact = labels[neg] @ (1 << np.arange(5))
    triples = dict(repair=[], loss=[])
    for p in np.flatnonzero(use & labels[:, c]):
        gap = (scores[:, p, None]-scores[:, neg]).T
        agree = (np.sign(gap[:, starting]) == np.sign(gap[:, :1])).all(1)
        # The two starting slots of _controls must agree strictly on the original side.
        initial = gap[:, [0, 0, 1]]
        initial[~agree, 1] = 0
        for rows, pair in zip(triples.values(), af_pairs._controls(initial, exact), strict=True):
            if pair is not None:
                rows.append((p, neg[pair[0]], neg[pair[1]]))
    triples["bracket"] = _triples(labels, c, scores[[*starting, 1]], use)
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
    row = dict(outer=outer, endpoints={}, within={}, matched={})
    counts = {}
    for target in TYPES:
        c = CLASSES.index(target)
        row[target], events, kind = _panel(labels, raw[:, :, c], target)
        scores = raw[[ARMS.index(k) for k in MATCH_ARMS], :, c]
        for name, (task, positive, negative) in CELLS.items():
            if task != target:
                continue
            ep = counts[name] = _endpoints(events, kind, positive, negative)
            row["endpoints"][name] = {k: [_describe(x) for x in sides] for k, sides in ep.items()}
            row["within"][name] = [[_shared(a, b) for a, b in zip(ep[x], ep[y], strict=True)]
                                   for x, y in WITHIN]
            use = np.where(labels[:, c], _mask(positive)[kind], _mask(negative)[kind])
            row["matched"][name] = {k: _matched(labels, scores, c, use, v) for k, v in MATCHES.items()}
    row["shared"] = {k: [_shared(counts[a][k][i], counts[b][k][j]) for a, i, b, j in BRIDGES]
                     for k in BRIDGE_ROUTES}
    return row


def _project(h, names):
    """Project all 64 label cells onto the named error bits, in the requested order."""
    width = len(names)
    slot = np.stack([ERROR[k] for k in names], 1) @ (1 << np.arange(width-1, -1, -1))
    hist = np.zeros((64, 1 << width), np.int64)
    np.add.at(hist.T, slot, h.reshape(64, WIDTH).T)
    return hist.reshape(8, 8, -1)


def _check_panel(panel, previous, source, target, i):
    h = _dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != previous[k] for k in ("positive", "negative"))
            or any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, ties))
            or ties.shape != (8, 8, len(ARMS)) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Changed companion labels, ties or denominators")
    # Drop the AJ low bit to recover AK. Separately project onto six shared AJ slots.
    ak = h.reshape(8, 8, -1, 2).sum(3)
    shared = ("T", "K", "P", "AJ", "AJsame", "AC")
    common = tuple("AKsame" if k == "AJsame" else k for k in shared)
    here = [ARMS.index(k) for k in common]
    there = [aj_pairs.MODELS.index(k) for k in shared]
    old = aj_pairs._project(aj_pairs._dense(previous), shared)
    if (not np.array_equal(_project(h, common), old)
            or not np.array_equal(ties[:, :, here], np.asarray(previous["ties"])[:, :, there])):
        raise ValueError("Changed AJ joint ranks or ties")
    for group, (name, pattern) in GROUPS.items():
        if name != target:
            continue
        use = _select(pattern)
        sub = np.ix_(use, use)
        expected = source["groups"][group]["patterns"][i]
        counts = ak[sub].sum((0, 1))
        joint = {f"{j:011b}": int(counts[j]) for j in np.flatnonzero(counts)}
        if (joint != expected["rank2"] or p[use].sum() != expected["positive"]
                or n[use].sum() != expected["negative"]
                or ties[sub].sum((0, 1))[:-1].tolist() != expected["ties"]):
            raise ValueError("Different AK bitmap, ties or support")
    if target == "HYP":
        reduced = _project(h, ("AC", "AKsame", "AK"))
        for j, key in enumerate(STRATA):
            if reduced[j, :4].sum(0).tolist() != source["hyp_no_sttc_by_positive"][key]["folds"][i]["rank2"]:
                raise ValueError("Changed fixed-pool HYP stratum")
    return h, p, n


def _check_matches(rows, hist, sizes):
    if set(rows) != set(MATCHES):
        raise ValueError("Missing matched contrast")
    for route, starting in MATCHES.items():
        if set(rows[route]) != {"repair", "loss", "bracket"}:
            raise ValueError("Missing matched side")
        for key, m in rows[route].items():
            a, b, union = m["negatives"]
            eligible, n = m["eligible"], m["n"]
            gaps, flips = (np.asarray(m[k]) for k in ("sums", "flips2"))
            if (any(type(v) != int for v in (a, b, union, eligible, n))
                    or not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                    or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                    or gaps.shape != (2, len(MATCH_ARMS)) or flips.shape != gaps.shape
                    or not np.isfinite(gaps).all() or not n and gaps.any()
                    or flips.dtype.kind != "i" or flips.min() < 0 or flips.max() > 2*n
                    or flips[:, starting].any() or flips[1, 1]):
                raise ValueError("Impossible matched support or margin")
            bracket = key == "bracket"
            sign = {"repair": [-1, -1], "loss": [1, 1], "bracket": [1, -1]}[key]
            oriented = gaps*np.array(sign)[:, None]
            if not bracket:
                direction = int(key == "loss")
                if 2*eligible > _mass(hist, GAIN[route])[direction]:
                    raise ValueError("More matches than reversals")
                for j, arm in enumerate(MATCH_ARMS):
                    if flips[0, j] > _mass(hist*(ERROR[arm] != S), GAIN[route])[direction]:
                        raise ValueError("More co-flips than observed")
                oriented[0, 1] *= -1
            if (flips[0, 1] != (0 if bracket else 2*n) or oriented[:, [*starting, 1]].min() < 0
                    or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
                raise ValueError("Changed selection signs or margin ratio")


def _check_cell(row, cell, hist, sizes):
    endpoints = row["endpoints"][cell]
    if set(endpoints) != set(GAIN):
        raise ValueError("Missing endpoint contrast")
    for key, gain in GAIN.items():
        for j, side in zip(range(2), endpoints[key], strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = side
            bound = 2*sizes[1-j]
            if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(sizes[j], fixed+added)
                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num
                    or [fixed, added] != _mass(hist, gain)
                    or not -min(added, bound) <= lo <= 0 <= hi <= min(fixed, bound)
                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                raise ValueError("Changed endpoint support or mass")
    for (x, y), sides in zip(WITHIN, row["within"][cell], strict=True):
        for args in zip(sides, endpoints[x], endpoints[y], strict=True):
            _check_shared(*args)
    _check_matches(row["matched"][cell], hist, sizes)


def check_public(report):
    old, source = _read("aj_pairs"), _read("scatter_cases")
    if (report["definitions"] != META or source["models"] != list(MODELS)
            or old["definitions"]["arms"] != list(aj_pairs.MODELS)):
        raise ValueError("Changed arm order or definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        previous = old["folds"][i]
        if (row["outer"] != i or previous["outer"] != i or set(row["shared"]) != set(BRIDGE_ROUTES)
                or any(set(row[k]) != set(CELLS) for k in ("endpoints", "within", "matched"))):
            raise ValueError("Changed folds or label cells")
        for target in TYPES:
            h, p, n = _check_panel(row[target], previous[target], source, target, i)
            for name, (task, positive, negative) in CELLS.items():
                if task == target:
                    a, b = _mask(positive), _mask(negative)
                    _check_cell(row, name, h[np.ix_(a, b)].sum((0, 1)), (p[a].sum(), n[b].sum()))
        _joint_support(row)
        for key in BRIDGE_ROUTES:
            for (a, j, b, k), shared in zip(BRIDGES, row["shared"][key], strict=True):
                _check_shared(shared, row["endpoints"][a][key][j], row["endpoints"][b][key][k])


def analyze():
    ak, aj = scatter.locked(), steady.locked()
    locks = {**ak, "AJ": aj["AJ"], "AJsame": aj["AJsame"]}
    labels, fold = index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in (*MATCH_ARMS, "AJsame")):
            raise ValueError("Changed AJ or AK grid")
        raw = _load((*ARMS, "AJsame"), i, y.shape, locks)[0]
        if not np.array_equal(raw[-1], raw[ARMS.index("AKsame")]):
            raise ValueError("The two same-phase scores differ")
        rows.append(_fold(y, raw[:-1], i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ak_pairs", analyze())
