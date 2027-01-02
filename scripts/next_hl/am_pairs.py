"""Same-pair audit of the signed and unsigned clocks. Locked grouped fit only."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ak_pairs as codec, al_pairs, clock, scatter, warp
from .ae_pairs import GROUPS, TYPES, _check_shared, _describe, _joint_support, _shared
from .c_cube import publish
from .clock_cases import CLASSES, MODELS, STRATA
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS


# AMbase and AMoff are separately verified reruns of AL and AC. Give the two
# redundant slots to ALsame and AK, preserving the twelve-bit sparse format.
ARMS = ("T", "K", "P", "AM", "AMturn", "AMabs", "AL", "AMq", "AMr", "AC", "ALsame", "AK")
SLOTS = dict(zip(ARMS, codec.ARMS, strict=True))
ERROR = {k: codec.ERROR[v] for k, v in SLOTS.items()}
CURRENT = ("AM", "AMturn", "AMabs", "AMq", "AMr")
BASE = ERROR["AL"]
FLIP = {k: v != BASE for k, v in ERROR.items()}
TRIO = 4*FLIP["AM"] + 2*FLIP["AMturn"] + FLIP["AMabs"]
QR = 2*FLIP["AMq"] + FLIP["AMr"]
HISTORY = 2*FLIP["AC"] + FLIP["ALsame"]
AL_NEW = (HISTORY == 3) & FLIP["AK"]
GAIN = {k: BASE - ERROR[k] for k in CURRENT}
GAIN.update(am_only=GAIN["AM"]*(TRIO == 4), abs_only=GAIN["AMabs"]*(TRIO == 1),
            al_new=GAIN["AM"]*AL_NEW, other=GAIN["AM"]*~AL_NEW)
GAIN.update(abs_back=GAIN["abs_only"]*(HISTORY != 0), abs_new=GAIN["abs_only"]*(HISTORY == 0),
            am_new=GAIN["am_only"]*(HISTORY == 0))
CELLS, FOCUS, BRIDGES = al_pairs.CELLS, al_pairs.FOCUS, al_pairs.BRIDGES
BRIDGE_ROUTES = ("AM", "AMabs", "am_only", "abs_only", "abs_new", "other")
WITHIN = (("AM", "AMabs"), ("am_only", "abs_only"), ("am_new", "abs_new"),
          ("abs_back", "abs_new"), ("al_new", "other"), ("AMq", "AMr"))
# The first two columns must be the starting and tested heads, respectively.
MATCHES = {"AM": ("AM", (0,)), "AMabs": ("AMabs", (0,)),
           "am_only": ("AM", (0, 2, 3)), "abs_only": ("AMabs", (0, 2, 3)),
           "abs_new": ("AMabs", (0, 2, 3, 4, 5))}


def _columns(head):
    other = {"AM": "AMabs", "AMabs": "AM"}[head]
    return ("AL", head, other, "AMturn", "AC", "ALsame", "AMq", "AMr", "AK")


META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells=al_pairs.META["cells"],
    rank2=al_pairs.META["rank2"], endpoints=al_pairs.META["endpoints"],
    changes="All changes from AL. Trio bits AM, AMturn, AMabs. QR bits AMq, AMr. "
            "History bits AC, ALsame. All are flips from AL, MSB first. Only = only "
            "that head flips in the trio. Back / new = one or more / neither historical "
            "head flipped, restricted to only. AL_new = AC, ALsame and AK all disagree "
            "with AL. al_new and other partition AM changes by that mask.",
    shared={**al_pairs.META["shared"], "within": [list(b) for b in WITHIN],
            "routes": list(BRIDGE_ROUTES)},
    matched=dict(columns={k: list(_columns(h)) for k, (h, _) in MATCHES.items()},
                 starting_columns={k: list(v) for k, (_, v) in MATCHES.items()},
                 rule="Strict agreement of starting heads. Same outer fold, fixed positive, "
                      "two negatives with identical five labels. Closest signed AL margin "
                      "for repair vs common wrong, loss vs common correct. Common correct vs "
                      "wrong minimizes maximum then sum of absolute AL margins. Original "
                      "order breaks ties. Keep ratio <=2 after selection, one triple per "
                      "positive per contrast. Signed margin sums and flips x2 from AL."))


def _panel(labels, raw, target):
    """Count stable and changed pairs alike. Keep only current flips for endpoint work."""
    if (labels.dtype != bool or labels.shape != (len(labels), 5) or not labels.any(1).all()
            or raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all()):
        raise ValueError("Expected aligned labels and finite scores")
    kind = labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ np.array([4, 2, 1])
    truth = labels[:, CLASSES.index(target)]
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking support")
    hist = np.zeros(64*codec.WIDTH, np.int64)
    ties = np.zeros((64, len(ARMS)), np.int64)
    changed = (TRIO != 0) | (QR != 0)
    events = []
    for start in range(0, len(p), 64):
        pos = p[start:start+64]
        cell = 8*kind[pos, None] + kind[n]
        a, b = raw.T[pos, None], raw.T[n]
        i, j, k = np.nonzero(a == b)
        np.add.at(ties, (cell[i, j], k), 1)
        for compare in (np.less_equal, np.less):
            code = compare(a, b) @ codec.WEIGHTS
            hist += np.bincount((cell*codec.WIDTH+code).ravel(), minlength=hist.size)
            i, j = np.nonzero(changed[code])
            events.append(np.array([pos[i], n[j], code[i, j]]))
    slots = np.flatnonzero(hist)
    panel = dict(positive=np.bincount(kind[p], minlength=8).tolist(),
                 negative=np.bincount(kind[n], minlength=8).tolist(),
                 ties=ties.reshape(8, 8, -1).tolist(), rank2=[slots.tolist(), hist[slots].tolist()])
    return panel, np.concatenate(events, axis=1), kind


def summary(report, cell, route="AM", *, trio="***", qr="**", history="**", ak="*"):
    """Filters apply only to reversals. Rate denominators include all pairs in the cell."""
    target, pos, neg = CELLS[cell]
    gain = GAIN[route].copy()
    for pattern, width, code in ((trio, 3, TRIO), (qr, 2, QR), (history, 2, HISTORY),
                                 (ak, 1, FLIP["AK"].astype(int))):
        gain *= af_pairs._mask(pattern, width)[code]
    fixed, added, pairs, whole = [], [], [], []
    for row in report["folds"]:
        h = codec._dense(row[target])
        hist = al_pairs._cell_hist(h, pos, neg)
        a, b = codec._mass(hist, gain)
        fixed.append(a/2)
        added.append(b/2)
        pairs.append(int(hist.sum())//2)
        whole.append(int(h.sum())//2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]

    def mean(d):
        if all(d):
            return float(sum(Fraction(v)/n for v, n in zip(net, d, strict=True))/len(d))

    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(whole))


def _endpoints(events, kind, positive, negative):
    p, n, code = events
    use = codec._mask(positive)[kind[p]] & codec._mask(negative)[kind[n]]
    p, n, code = events[:, use]
    out = {}
    for name, gain in GAIN.items():
        delta = gain[code]
        out[name] = [np.column_stack([np.bincount(side[delta == sign], minlength=len(kind))
                                     for sign in (1, -1)]) for side in (p, n)]
    return out


def _fold(labels, raw, outer):
    row = dict(outer=outer, endpoints={}, within={}, matched={})
    counts = {}
    for target in TYPES:
        c = CLASSES.index(target)
        row[target], events, kind = _panel(labels, raw[:, :, c], target)
        for name, (task, positive, negative) in CELLS.items():
            if task != target:
                continue
            ep = counts[name] = _endpoints(events, kind, positive, negative)
            row["endpoints"][name] = {k: [_describe(x) for x in sides] for k, sides in ep.items()}
            row["within"][name] = [[_shared(a, b) for a, b in zip(ep[x], ep[y], strict=True)]
                                   for x, y in WITHIN]
            if name in FOCUS:
                use = np.where(labels[:, c], codec._mask(positive)[kind], codec._mask(negative)[kind])
                row["matched"][name] = {}
                for route, (head, starting) in MATCHES.items():
                    scores = raw[[ARMS.index(k) for k in _columns(head)], :, c]
                    row["matched"][name][route] = codec._matched(labels, scores, c, use, starting)
    row["shared"] = {k: [_shared(counts[a][k][i], counts[b][k][j]) for a, i, b, j in BRIDGES]
                     for k in BRIDGE_ROUTES}
    return row


def _project(h, names):
    return codec._project(h, tuple(SLOTS[k] for k in names))


def _check_panel(panel, old, source, target, i):
    h = codec._dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != old[k] for k in ("positive", "negative"))
            or any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, ties))
            or ties.shape != (8, 8, len(ARMS)) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Changed labels, ties or denominators")
    common = ("T", "K", "P", "AC", "ALsame", "AK", "AL")
    here, there = ([names.index(k) for k in common] for names in (ARMS, al_pairs.ARMS))
    if (not np.array_equal(_project(h, common), al_pairs._project(codec._dense(old), common))
            or not np.array_equal(ties[:, :, here], np.asarray(old["ties"])[:, :, there])):
        raise ValueError("Changed historical AL pairs or ties")
    # Expand the two equivalent references into the original clock frame.
    current = tuple({"AMbase": "AL", "AMoff": "AC"}.get(k, k) for k in MODELS)
    projected = _project(h, current)
    for key, (task, pattern) in GROUPS.items():
        if target != task:
            continue
        use = codec._mask(pattern)
        ref = source["groups"][key]["patterns"][i]
        counts = projected[np.ix_(use, use)].sum((0, 1))
        joint = {f"{j:011b}": int(counts[j]) for j in np.flatnonzero(counts)}
        if (joint != ref["rank2"] or p[use].sum() != ref["positive"] or n[use].sum() != ref["negative"]
                or ties[np.ix_(use, use)].sum((0, 1))[[ARMS.index(k) for k in current]].tolist() != ref["ties"]):
            raise ValueError("AM paired outcomes or ties changed")
    if target == "HYP":
        strata = _project(h, ("AC", "AL", "AM"))
        for j, key in enumerate(STRATA):
            if strata[j, :4].sum(0).tolist() != source["hyp_no_sttc_by_positive"][key]["folds"][i]["rank2"]:
                raise ValueError("HYP fixed-pool ranks changed")
    return h, p, n


def _check_history(hist, sizes, ref):
    if sizes != (ref["positive"], ref["negative"]):
        raise ValueError("Historical cohort changed")
    for name, prior in ref["arms"].items():
        now = ERROR[{"AMbase": "AL", "AMoff": "AC"}.get(name, name)]
        gain = BASE-now
        fixed, added = codec._mass(hist, gain)
        recovered, lost = codec._mass(hist, gain*AL_NEW)
        old_added, old_fixed = codec._mass(hist, (2*BASE-1)*AL_NEW)
        shared = int(hist[(BASE == 1) & (now == 1)].sum())
        if prior != dict(old_fixed=old_fixed/2, old_added=old_added/2, fixed=fixed/2, added=added/2,
                         recovered=recovered/2, lost=lost/2, shared=shared/2):
            raise ValueError("Historical AL reversals changed")


def _check_matches(rows, hist, sizes):
    if set(rows) != set(MATCHES):
        raise ValueError("Missing matched contrast")
    directions = {"repair": (-1, -1), "loss": (1, 1), "bracket": (1, -1)}
    for route, (head, starting) in MATCHES.items():
        columns = _columns(head)
        if set(rows[route]) != set(directions):
            raise ValueError("Missing matched side")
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
                raise ValueError("Impossible matched support or margin")
            bracket = key == "bracket"
            oriented = gaps*np.array(directions[key])[:, None]
            if not bracket:
                direction = int(key == "loss")
                if 2*eligible > codec._mass(hist, GAIN[route])[direction]:
                    raise ValueError("More matches than reversals")
                for j, arm in enumerate(columns):
                    if flips[0, j] > codec._mass(hist*FLIP[arm], GAIN[route])[direction]:
                        raise ValueError("More co-flips than observed")
                oriented[0, 1] *= -1
            if (flips[0, 1] != (0 if bracket else 2*n) or oriented[:, [*starting, 1]].min() < 0
                    or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
                raise ValueError("Changed matched signs or margin ratio")


def _check_cell(row, cell, hist, sizes):
    endpoints = row["endpoints"][cell]
    if set(endpoints) != set(GAIN):
        raise ValueError("Missing endpoint route")
    for key, gain in GAIN.items():
        mass = codec._mass(hist, gain)
        for side, size, bound in zip(endpoints[key], sizes, sizes[::-1], strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = side
            if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(size, sum(mass))
                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num
                    or [fixed, added] != mass or not -min(added, 2*bound) <= lo <= 0 <= hi <= min(fixed, 2*bound)
                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                raise ValueError("Changed endpoint support or mass")
    for (x, y), shared in zip(WITHIN, row["within"][cell], strict=True):
        for args in zip(shared, endpoints[x], endpoints[y], strict=True):
            _check_shared(*args)
    if cell in FOCUS:
        _check_matches(row["matched"][cell], hist, sizes)


def check_public(report):
    """Check both earlier joint tables, all history cohorts, and endpoint accounting."""
    old, source, history = map(_read, ("al_pairs", "clock_cases", "clock_history"))
    if (report["definitions"] != META or source["models"] != list(MODELS)
            or old["definitions"] != al_pairs.META):
        raise ValueError("Changed arms or definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        previous = old["folds"][i]
        if (row["outer"] != i or previous["outer"] != i or set(row["shared"]) != set(BRIDGE_ROUTES)
                or set(row["matched"]) != set(FOCUS)
                or any(set(row[k]) != set(CELLS) for k in ("endpoints", "within"))):
            raise ValueError("Changed fold or comparison")
        for target in TYPES:
            h, p, n = _check_panel(row[target], previous[target], source, target, i)
            for name, (task, positive, negative) in CELLS.items():
                if task != target:
                    continue
                sizes = p[codec._mask(positive)].sum(), n[codec._mask(negative)].sum()
                hist = al_pairs._cell_hist(h, positive, negative)
                _check_cell(row, name, hist, sizes)
                if name in ("HYP_001_0", "HYP_001_norm"):
                    pool = "all" if name == "HYP_001_0" else "norm"
                    _check_history(hist, sizes, history["folds"][i][pool])
        _joint_support(row)
        for k in BRIDGE_ROUTES:
            for (a, j, b, m), shared in zip(BRIDGES, row["shared"][k], strict=True):
                _check_shared(shared, row["endpoints"][a][k][j], row["endpoints"][b][k][m])


def analyze():
    prior, al, am = scatter.locked(), warp.locked(), clock.locked()
    locks = {**am, "AK": prior["AK"], "AL": al["AL"], "ALsame": al["ALsame"]}
    labels, fold = index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in ARMS[3:]):
            raise ValueError("Different historical grid")
        raw = _load(ARMS, i, y.shape, locks)[0]
        rows.append(_fold(y, raw, i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("am_pairs", analyze())
