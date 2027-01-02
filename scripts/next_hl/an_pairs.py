"""Trace graph and R-deletion reversals on the same locked grouped-fit pairs."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ak_pairs as codec, al_pairs, am_pairs, clock, scatter, transport, warp
from .ae_pairs import GROUPS, TYPES, _check_shared, _describe, _joint_support, _shared
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS
from .transport_cases import CLASSES, MODELS, STRATA


# The original AM histogram enumerates all pairs, retaining endpoint events
# whenever any of slots 3,4,5,7,8 disagree with slot 6. Keep exactly that layout.
ARMS = ("AM", "AMturn", "AMabs", "AN", "ANturn", "ANflat", "AL", "ANq", "ANr",
        "AC", "ALsame", "AK")
SLOTS = dict(zip(ARMS, am_pairs.ARMS, strict=True))
ERROR = {k: am_pairs.ERROR[v] for k, v in SLOTS.items()}
CURRENT = ("AN", "ANturn", "ANflat", "ANq", "ANr")
if tuple(SLOTS[k] for k in (*CURRENT, "AL")) != (*am_pairs.CURRENT, "AL"):
    raise ValueError("Changed positional pair codec")
BASE = ERROR["AL"]
FLIP = {k: v != BASE for k, v in ERROR.items()}
TRIO, QR = am_pairs.TRIO, am_pairs.QR
HISTORY, AL_NEW = am_pairs.HISTORY, am_pairs.AL_NEW
CLOCK = 2*FLIP["AM"] + FLIP["AMabs"]
NEW = (HISTORY == 0) & (CLOCK == 0)
GAIN = {k: BASE-ERROR[k] for k in CURRENT}
GAIN.update(an_only=GAIN["AN"]*(TRIO == 4), flat_also=GAIN["AN"]*(TRIO == 5),
            both_also=GAIN["AN"]*(TRIO == 7), an_new=GAIN["AN"]*NEW,
            al_new=GAIN["AN"]*AL_NEW, other=GAIN["AN"]*~AL_NEW,
            drop_r=ERROR["AN"]-ERROR["ANq"], drop_q=ERROR["AN"]-ERROR["ANr"])
GAIN.update(restore=GAIN["drop_r"]*FLIP["AN"], extra=GAIN["drop_r"]*~FLIP["AN"],
            drop_old=GAIN["drop_r"]*AL_NEW, drop_other=GAIN["drop_r"]*~AL_NEW,
            drop_new=GAIN["drop_r"]*NEW)
CELLS = {**am_pairs.CELLS, "HYP_rest": ("HYP", "0**", "rest")}
FOCUS = am_pairs.FOCUS
BRIDGES = [*am_pairs.BRIDGES, ("HYP_norm", 0, "HYP_rest", 0)]
BRIDGE_ROUTES = ("AN", "ANq", "drop_r", "restore", "extra", "an_new")
WITHIN = (("AN", "ANq"), ("flat_also", "both_also"), ("restore", "extra"),
          ("al_new", "other"), ("drop_old", "drop_other"), ("drop_r", "drop_q"))
# The first two columns are the reference and tested head. All others are
# measured on both sides after matching. Only named starting heads constrain it.
MATCHES = {"AN": ("AL", "AN", ()), "an_only": ("AL", "AN", ("ANturn", "ANflat")),
           "an_new": ("AL", "AN", ("AC", "ALsame", "AM", "AMabs")),
           "drop_r": ("AN", "ANq", ()), "extra": ("AN", "ANq", ("AL",))}
COLUMNS = {k: (a, b, *(h for h in ARMS if h not in (a, b))) for k, (a, b, _) in MATCHES.items()}
START = {k: (0, *(COLUMNS[k].index(h) for h in others)) for k, (_, _, others) in MATCHES.items()}
ALIAS = {"ANbase": "AL", "ANoff": "AC"}
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells={k: list(v) for k, v in CELLS.items()},
    rank2=am_pairs.META["rank2"], endpoints=am_pairs.META["endpoints"],
    changes="AN arms start at AL. Trio, QR, history, clock are MSB-first flip bits vs AL "
            "for AN/ANturn/ANflat, ANq/ANr, AC/ALsame, AM/AMabs. an_only, flat_also, "
            "both_also select trio 100,101,111. drop_r and drop_q start at AN, end "
            "at ANq and ANr. restore/extra partition drop_r by AN differing from/agreeing "
            "with AL. al_new/other (AN) and drop_old/drop_other (drop_r) split by the "
            "prior AL reversal where AC=ALsame=AK disagree with AL. an_new and drop_new "
            "select history=clock=00, without restricting AK or AMturn.",
    shared={**am_pairs.META["shared"], "bridges": [list(v) for v in BRIDGES],
            "within": [list(v) for v in WITHIN], "routes": list(BRIDGE_ROUTES)},
    matched=dict(columns={k: list(v) for k, v in COLUMNS.items()},
                 starting_columns={k: list(v) for k, v in START.items()},
                 rule="Columns 0 and 1 are reference and tested head. Starting columns agree "
                      "strictly on each pair. Same outer fold and positive, negatives identical "
                      "in five labels. Minimize signed reference margin distance for repair vs "
                      "common wrong, loss vs common correct. For common correct vs common wrong "
                      "minimize max then sum of absolute reference margins. Break ties in input "
                      "order. Keep ratio <=2 after selection. One triple per positive per "
                      "contrast. Signed margin sums, flips x2 relative to column 0."))


def summary(report, cell, route="AN", *, trio="***", qr="**", history="**", clock="**", ak="*"):
    """Filter the numerator only. All flip selectors refer to AL, including for deletions."""
    task, pos, neg = CELLS[cell]
    gain = GAIN[route].copy()
    for pattern, width, code in ((trio, 3, TRIO), (qr, 2, QR), (history, 2, HISTORY),
                                 (clock, 2, CLOCK), (ak, 1, FLIP["AK"].astype(int))):
        gain *= af_pairs._mask(pattern, width)[code]
    fixed, added, pairs, whole = [], [], [], []
    for row in report["folds"]:
        h = codec._dense(row[task])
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
    p, n, _ = events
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
        row[target], events, kind = am_pairs._panel(labels, raw[:, :, c], target)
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
                for route, columns in COLUMNS.items():
                    scores = raw[[ARMS.index(k) for k in columns], :, c]
                    row["matched"][name][route] = codec._matched(labels, scores, c, use, START[route])
    row["shared"] = {k: [_shared(counts[a][k][i], counts[b][k][j]) for a, i, b, j in BRIDGES]
                     for k in BRIDGE_ROUTES}
    return row


def _project(h, names):
    return am_pairs._project(h, tuple(SLOTS[k] for k in names))


def _check_panel(panel, old, source, target, i):
    h = codec._dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != old[k] for k in ("positive", "negative"))
            or any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, ties))
            or ties.shape != (8, 8, len(ARMS)) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Changed labels, ties or denominators")
    common = tuple(k for k in ARMS if k in am_pairs.ARMS)
    here, there = ([names.index(k) for k in common] for names in (ARMS, am_pairs.ARMS))
    if (not np.array_equal(_project(h, common), am_pairs._project(codec._dense(old), common))
            or not np.array_equal(ties[:, :, here], np.asarray(old["ties"])[:, :, there])):
        raise ValueError("Changed historical AM pairs or ties")
    # T/K/P are not needed for this audit. Sum over them in the registered table.
    current = tuple(ALIAS.get(k, k) for k in MODELS[3:])
    projected = _project(h, current)
    for key, (task, pattern) in GROUPS.items():
        if target != task:
            continue
        use = codec._mask(pattern)
        ref = source["groups"][key]["patterns"][i]
        counts = projected[np.ix_(use, use)].sum((0, 1))
        joint = np.zeros_like(counts)
        for bits, mass in ref["rank2"].items():
            joint[int(bits[3:], 2)] += mass
        if (not np.array_equal(counts, joint) or p[use].sum() != ref["positive"]
                or n[use].sum() != ref["negative"] or
                ties[np.ix_(use, use)].sum((0, 1))[[ARMS.index(k) for k in current]].tolist() != ref["ties"][3:]):
            raise ValueError("AN paired outcomes or ties changed")
    if target == "HYP":
        strata = _project(h, ("AC", "AL", "AN"))
        for j, key in enumerate(STRATA):
            if strata[j, :4].sum(0).tolist() != source["hyp_no_sttc_by_positive"][key]["folds"][i]["rank2"]:
                raise ValueError("HYP fixed-pool ranks changed")
    return h, p, n


def _check_history(hist, sizes, ref):
    if sizes != (ref["positive"], ref["negative"]) or set(ref["arms"]) != set(transport.NAMES):
        raise ValueError("Historical cohort changed")
    for name, prior in ref["arms"].items():
        now = ERROR[ALIAS.get(name, name)]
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
    for route, columns in COLUMNS.items():
        starting = START[route]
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
                    coflip = ERROR[arm] != ERROR[columns[0]]
                    if flips[0, j] > codec._mass(hist*coflip, GAIN[route])[direction]:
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
    """Check the previous and current joint tables, fixed cohorts and endpoint sums."""
    old, source, history = map(_read, ("am_pairs", "transport_cases", "transport_history"))
    if (report["definitions"] != META or source["models"] != list(MODELS)
            or old["definitions"] != am_pairs.META):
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
    locks = {**scatter.locked(), **warp.locked(), **clock.locked(), **transport.locked()}
    labels, fold = index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in ARMS):
            raise ValueError("Different historical grid")
        raw = _load(ARMS, i, y.shape, locks)[0]
        rows.append(_fold(y, raw, i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("an_pairs", analyze())
