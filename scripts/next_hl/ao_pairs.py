"""Cross AO, AN and their actual R deletions on locked grouped-fit rankings."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ak_pairs as codec, an_pairs, innovation, innovation_design
from . import innovation_history, scatter, transport, warp
from .ae_pairs import GROUPS, TYPES, _describe
from .c_cube import publish
from .constraint_pairs import _load
from .innovation_cases import CLASSES, MODELS, STRATA
from .observe import index
from .order_ledger import _read
from .split import FOLDS


ARMS = ("AN", "ANq", "ANflat", "AO", "AOshift", "AOsort", "AL", "AOq", "AOr",
        "AC", "ALsame", "AK")
SLOTS = dict(zip(ARMS, codec.ARMS, strict=True))
ERROR = {k: codec.ERROR[v] for k, v in SLOTS.items()}
AL, AO, Q, AN, NQ = (ERROR[k] for k in ("AL", "AO", "AOq", "AN", "ANq"))
FLIP = {k: v != AL for k, v in ERROR.items()}
PREVIOUS = ("AC", "ALsame", "AN", "ANq")
NEW = ~np.logical_or.reduce([FLIP[k] for k in PREVIOUS])
R_AN = AN - NQ
R_AO = AO - Q
GAIN = {k: AL-v for k, v in ERROR.items()}
GAIN.update(drop_r=R_AO, drop_q=AO-ERROR["AOr"], restore=R_AO*(AO != AL), extra=R_AO*(AO == AL),
            ao_new=(AL-AO)*NEW, drop_new=R_AO*(AO == AL)*NEW,
            direct=AN-AO, undo_an=(AN-AO)*(AO == AL), extra_an=(AN-AO)*(AN == AL),
            both=(AL-AO)*(AN == AO), an_drop=R_AN, same_drop=R_AO*(R_AN == R_AO),
            opposite_drop=R_AO*(R_AN == -R_AO), only_drop=R_AO*(R_AN == 0))
TRACK = ("AO", "drop_r", "restore", "extra", "ao_new", "drop_new", "direct", "undo_an",
         "extra_an", "both", "same_drop", "opposite_drop", "only_drop")
CHANGED = np.logical_or.reduce([GAIN[k] != 0 for k in TRACK])
CELLS = {**an_pairs.CELLS, "HYP_other": ("HYP", "except001", "0**")}
ST, HY, CD, OTHER = "STTC11", "HYP00", "HYP_001_0", "HYP_other"
FOCUS = (ST, HY, *("HYP_0"+k+"_0" for k in STRATA), OTHER)
MATCHES = {"AO": ("AL", "AO", ()), "drop_r": ("AO", "AOq", ()),
           "ao_new": ("AL", "AO", PREVIOUS), "drop_new": ("AO", "AOq", ("AL", *PREVIOUS))}
COLUMNS = {k: (a, b, *(h for h in ARMS if h not in (a, b))) for k, (a, b, _) in MATCHES.items()}
START = {k: (0, *(COLUMNS[k].index(h) for h in others)) for k, (_, _, others) in MATCHES.items()}
ALIAS = {"AObase": "AL", "AOoff": "AC"}
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells={k: list(v) for k, v in CELLS.items()},
    focus=list(FOCUS), tracked=list(TRACK),
    rank2="Sparse flat slots and half-counts in 16 x 16 x 4096. Positive and negative "
          "types use a high bit for >=5 beats then three companion bits. Error bits in arm "
          "order, MSB first, shared < and <= layers. Ties in ordinary pairs by companion "
          "bits and arm. except001 = 0** excluding 001. rest = 0** excluding 000.",
    changes="Ordinary arms start at AL. drop_r/drop_q start at AO and end at AOq/AOr. "
            "restore and extra split drop_r at AO != AL and AO = AL. ao_new and drop_new "
            "require AC, ALsame, AN and ANq to agree with AL and with the starting arm. "
            "direct AN to AO restores AL (undo_an) or changes it (extra_an). both counts "
            "coincident AO and AN flips from AL. same_drop/opposite_drop/only_drop split "
            "drop_r by the direction of AN to ANq. All filters act per half-layer.",
    endpoints=an_pairs.META["endpoints"],
    support="** unrestricted, 11 both endpoints >=5 usable beats, including all three "
            "records in each matched triple. Matches are selected anew in each pool.",
    matched=dict(columns={k: list(v) for k, v in COLUMNS.items()},
                 starting_columns={k: list(v) for k, v in START.items()},
                 rule=an_pairs.META["matched"]["rule"]))


def _mask(pattern):
    if pattern == "except001":
        return codec._mask("0**") & ~codec._mask("001")
    return codec._mask(pattern)


def _select(pattern, support):
    return np.repeat(af_pairs._mask(support, 1), 8) & np.tile(_mask(pattern), 2)


def _panel(labels, raw, target, beats):
    """Count every pair, recording transient endpoint information only for tracked changes."""
    if (labels.dtype != bool or labels.shape != (len(labels), 5) or not labels.any(1).all()
            or raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all()
            or beats.shape != (len(labels),) or not np.isfinite(beats).all()
            or (beats < 0).any() or (beats % 1).any()):
        raise ValueError("Expected aligned labels, finite raw scores and beat counts")
    kind = 8*(beats >= 5) + labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ np.array([4, 2, 1])
    truth = labels[:, CLASSES.index(target)]
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking pool")
    hist = np.zeros(256*codec.WIDTH, np.int64)
    ties = np.zeros((8, 8, len(ARMS)), np.int64)
    events = []
    for start in range(0, len(p), 64):
        pos = p[start:start+64]
        cell = 16*kind[pos, None] + kind[n]
        a, b = raw.T[pos, None], raw.T[n]
        i, j, k = np.nonzero(a == b)
        np.add.at(ties, (kind[pos[i]] % 8, kind[n[j]] % 8, k), 1)
        for compare in (np.less, np.less_equal):
            code = compare(a, b) @ codec.WEIGHTS
            hist += np.bincount((cell*codec.WIDTH+code).ravel(), minlength=hist.size)
            i, j = np.nonzero(CHANGED[code])
            events.append(np.array([pos[i], n[j], code[i, j]]))
    slots = np.flatnonzero(hist)
    panel = dict(positive=np.bincount(kind[p], minlength=16).tolist(),
                 negative=np.bincount(kind[n], minlength=16).tolist(),
                 ties=ties.tolist(), rank2=[slots.tolist(), hist[slots].tolist()])
    return panel, np.concatenate(events, axis=1), kind


def _hist(panel, pos, neg):
    slot, mass = map(np.asarray, panel["rank2"])
    cell, code = np.divmod(slot, codec.WIDTH)
    use = pos[cell//16] & neg[cell % 16]
    hist = np.zeros(codec.WIDTH, np.int64)
    np.add.at(hist, code[use], mass[use])
    return hist


def summary(report, cell, route="AO", *, support="**", flips=None):
    """Filter the pool by support, and only the numerator by named AL-relative flips."""
    task, positive, negative = CELLS[cell]
    a, b = support
    pos, neg = _select(positive, a), _select(negative, b)
    gain = GAIN[route].copy()
    for name, value in (flips or {}).items():
        if value not in (0, 1):
            raise ValueError("Expected binary flip")
        gain *= FLIP[name] == value
    fixed, added, pairs, whole = [], [], [], []
    for row in report["folds"]:
        panel = row[task]
        hist = _hist(panel, pos, neg)
        x, y = codec._mass(hist, gain)
        fixed.append(x/2)
        added.append(y/2)
        pairs.append(int(hist.sum())//2)
        whole.append(sum(panel["positive"])*sum(panel["negative"]))
    net = [x-y for x, y in zip(fixed, added, strict=True)]

    def mean(denom):
        if denom and all(denom):
            return float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(denom))

    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(whole))


def _endpoints(events, use):
    p, n, code = events[:, use[events[0]] & use[events[1]]]
    out = {}
    for name in TRACK:
        delta = GAIN[name][code]
        out[name] = [_describe(np.column_stack([np.bincount(side[delta == sign], minlength=len(use))
                                               for sign in (1, -1)])) for side in (p, n)]
    return out


def _fold(labels, raw, outer, beats):
    row = dict(outer=outer, endpoints={}, matched={})
    for target in TYPES:
        c = CLASSES.index(target)
        row[target], events, kind = _panel(labels, raw[:, :, c], target, beats)
        for name in FOCUS:
            task, positive, negative = CELLS[name]
            if task != target:
                continue
            row["endpoints"][name], row["matched"][name] = {}, {}
            for support in ("**", "11"):
                pos, neg = _select(positive, support[0]), _select(negative, support[1])
                use = np.where(labels[:, c], pos[kind], neg[kind])
                row["endpoints"][name][support] = _endpoints(events, use)
                row["matched"][name][support] = {
                    route: codec._matched(labels, raw[[ARMS.index(k) for k in columns], :, c],
                                          c, use, START[route]) for route, columns in COLUMNS.items()}
    return row


def _project(h, names):
    return codec._project(h, tuple(SLOTS[k] for k in names))


def _check_panel(panel, old, source, target, i):
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    slot, mass = map(np.asarray, panel["rank2"])
    if (any(x.dtype.kind != "i" for x in (p, n, ties, slot, mass))
            or p.shape != (16,) or n.shape != (16,) or ties.shape != (8, 8, len(ARMS))
            or min(p.min(), n.min(), ties.min()) < 0 or slot.ndim != 1 or not slot.size
            or slot.shape != mass.shape or slot[0] < 0 or slot[-1] >= 256*codec.WIDTH
            or (np.diff(slot) <= 0).any() or mass.min() <= 0):
        raise ValueError("Invalid AO sparse half-ranks or dimensions")
    h = np.zeros(256*codec.WIDTH, np.int64)
    h[slot] = mass
    if not np.array_equal(h.reshape(16, 16, -1).sum(2), 2*p[:, None]*n):
        raise ValueError("Changed support-specific ranking denominators")
    h = h.reshape(2, 8, 2, 8, -1).sum((0, 2))
    p, n = (x.reshape(2, 8).sum(0) for x in (p, n))
    common = tuple(k for k in ARMS if k in an_pairs.ARMS)
    here, there = ([names.index(k) for k in common] for names in (ARMS, an_pairs.ARMS))
    if (p.tolist() != old["positive"] or n.tolist() != old["negative"]
            or not np.array_equal(_project(h, common), an_pairs._project(codec._dense(old), common))
            or not np.array_equal(ties[:, :, here], np.asarray(old["ties"])[:, :, there])):
        raise ValueError("Changed previous AN ranks, labels or ties")
    current = tuple(ALIAS.get(k, k) for k in MODELS[3:])
    project = _project(h, current)
    for key, (task, pattern) in GROUPS.items():
        if task != target:
            continue
        use = _mask(pattern)
        ref = source["groups"][key]["patterns"][i]
        counts = project[np.ix_(use, use)].sum((0, 1))
        joint = np.zeros_like(counts)
        for bits, count in ref["rank2"].items():
            joint[int(bits[3:], 2)] += count
        if (not np.array_equal(counts, joint) or p[use].sum() != ref["positive"]
                or n[use].sum() != ref["negative"]
                or ties[np.ix_(use, use)].sum((0, 1))[[ARMS.index(k) for k in current]].tolist()
                != ref["ties"][3:]):
            raise ValueError("Changed registered AO pair outcomes")
    if target == "HYP":
        strata = _project(h, ("AC", "AL", "AO"))
        for j, key in enumerate(STRATA):
            if strata[j, :4].sum(0).tolist() != source["hyp_no_sttc_by_positive"][key]["folds"][i]["rank2"]:
                raise ValueError("Changed HYP fixed-pool ranking")


def _check_history(panel, history, i):
    old = FLIP["AC"] & FLIP["ALsame"] & FLIP["AK"]
    for key, pool in (("all", "0**"), ("norm", "000")):
        hist = _hist(panel, _select("001", "*"), _select(pool, "*"))
        a, b = codec._mass(hist, (1-2*AL)*old)
        for name, prior in history["folds"][i][key]["arms"].items():
            now = ERROR[ALIAS.get(name, name)]
            fixed, added = codec._mass(hist, AL-now)
            recovered, lost = codec._mass(hist, (AL-now)*old)
            shared = int(hist[(AL == 1) & (now == 1)].sum())
            if prior != dict(old_fixed=a/2, old_added=b/2, fixed=fixed/2, added=added/2,
                             recovered=recovered/2, lost=lost/2, shared=shared/2):
                raise ValueError("Changed AL history")
    bits = 4*AL+2*AO+Q
    for support in STRATA:
        pos, neg = _select("001", support[0]), _select("0**", support[1])
        hist = _hist(panel, pos, neg)
        counts = [int(hist[bits == j].sum()) for j in range(8)]
        sizes = [int(np.asarray(panel[k])[use].sum()) for k, use in zip(
            ("positive", "negative"), (pos, neg), strict=True)]
        if innovation_history._support_row(*sizes, counts) != history["by_support"][support]["folds"][i]:
            raise ValueError("Changed 235-record support split")


def _check_matches(rows, hist, sizes):
    signs = {"repair": (-1, -1), "loss": (1, 1), "bracket": (1, -1)}
    if set(rows) != set(MATCHES):
        raise ValueError("Missing AO matching contrast")
    for route, columns in COLUMNS.items():
        starting = START[route]
        if set(rows[route]) != set(signs):
            raise ValueError("Missing AO comparison")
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
                raise ValueError("Impossible AO matched support or margin")
            bracket = key == "bracket"
            oriented = gaps*np.array(signs[key])[:, None]
            if not bracket:
                direction = int(key == "loss")
                if 2*eligible > codec._mass(hist, GAIN[route])[direction]:
                    raise ValueError("More matches than reversals")
                oriented[0, 1] *= -1
            if (flips[0, 1] != (0 if bracket else 2*n) or oriented[:, [*starting, 1]].min() < 0
                    or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
                raise ValueError("Changed AO matched signs or margin ratio")


def _check_cell(row, name):
    task, positive, negative = CELLS[name]
    panel = row[task]
    if any(set(row[k][name]) != {"**", "11"} for k in ("matched", "endpoints")):
        raise ValueError("Missing AO support pool")
    for support, endpoints in row["endpoints"][name].items():
        pos, neg = _select(positive, support[0]), _select(negative, support[1])
        sizes = [int(np.asarray(panel[k])[use].sum()) for k, use in zip(
            ("positive", "negative"), (pos, neg), strict=True)]
        hist = _hist(panel, pos, neg)
        if set(endpoints) != set(TRACK):
            raise ValueError("Missing AO endpoint route")
        for key, sides in endpoints.items():
            mass = codec._mass(hist, GAIN[key])
            for side, size, bound in zip(sides, sizes, sizes[::-1], strict=True):
                num, mixed, win, loss, fixed, added, lo, hi = side
                if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(size, sum(mass))
                        or min(win, loss) < 0 or not num-mixed <= win+loss <= num
                        or [fixed, added] != mass or not -min(added, 2*bound) <= lo <= 0 <= hi <= min(fixed, 2*bound)
                        or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                    raise ValueError("Changed AO endpoint support or mass")
        _check_matches(row["matched"][name][support], hist, sizes)


def check_public(report):
    """Validate joint margins, the historical 235 pool, denominators and event counts."""
    old, source, history = map(_read, ("an_pairs", "innovation_cases", "innovation_history"))
    innovation_history.check_public(history, source)
    if (report["definitions"] != META or old["definitions"] != an_pairs.META
            or source["models"] != list(MODELS)):
        raise ValueError("Changed AO arm order or definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        if row["outer"] != i or any(set(row[k]) != set(FOCUS) for k in ("endpoints", "matched")):
            raise ValueError("Changed AO fold or focus group")
        for target in TYPES:
            _check_panel(row[target], old["folds"][i][target], source, target, i)
        _check_history(row["HYP"], history, i)
        for name in FOCUS:
            _check_cell(row, name)


def analyze():
    locks = {**scatter.locked(), **warp.locked(), **transport.locked(), **innovation.locked()}
    labels, fold = index()
    beats = innovation_design.diagnostics(fold)[:, 0, 0, 0]
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in ARMS):
            raise ValueError("Changed historical grid")
        raw = _load(ARMS, i, y.shape, locks)[0]
        rows.append(_fold(y, raw, i, beats[fold == i]))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ao_pairs", analyze())
