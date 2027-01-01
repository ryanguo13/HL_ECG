"""Trace AL reversals to AC and AK using locked grouped-fit scores only."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ak_pairs as codec, scatter, warp
from .ae_pairs import GROUPS, TYPES, _check_shared, _describe, _joint_support, _shared
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS
from .warp_cases import CLASSES, MODELS, STRATA


# Reuse only the positional arithmetic of AK's 12-bit table. This round the low
# bit is AK, the current head is AL, and the second control is ALflip.
ARMS = (*MODELS, "AK")
SLOTS = dict(zip(codec.ARMS, ARMS, strict=True))
POSITIONS = {name: slot for slot, name in SLOTS.items()}
MATCH_ARMS = ("ALsame", "AL", "AK", "AC", "ALshift", "ALflip")
if (tuple(SLOTS[k] for k in codec.MATCH_ARMS) != MATCH_ARMS
        or tuple(SLOTS[k] for k in ("T", "K", "P", "AKq", "AKr", "AKoff"))
        != ("T", "K", "P", "ALq", "ALr", "ALoff")):
    raise ValueError("Changed positional pair codec")
ROUTES = {k: {"aj": "ak", "ak": "al"}.get(k, k) for k in codec.GAIN}
GAIN = {ROUTES[k]: v for k, v in codec.GAIN.items()}
S, L, K, C, SHIFT, FLIP = (codec.ERROR[k] for k in codec.MATCH_ARMS)
HISTORY = 2*(C != S) + (K != S)
CONTROLS = 2*(SHIFT != S) + (FLIP != S)
CELLS = codec.CELLS
BRIDGES = [*codec.BRIDGES, ("STTC00", 1, "HYP_001_0", 0), ("STTC10", 1, "HYP_001_0", 0)]
BRIDGE_ROUTES = ("ac", "ak", "al", "direct", "unique", "fresh_unique")
WITHIN = [(ROUTES[x], ROUTES[y]) for x, y in codec.WITHIN]
FOCUS = ("STTC11", "HYP00", "HYP_001_0", "HYP_001_norm", "HYP_001_rest")
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, cells=codec.META["cells"],
    rank2=codec.META["rank2"], endpoints=codec.META["endpoints"],
    changes="S=ALsame=AKsame. ak and al compare AK and AL to S. ac and direct compare AL "
            "to AC and AK. From S, common flips both AK and AL, undo restores S from AK, "
            "extra flips only AL. Back restores AC, new starts at S=AC, fresh starts at "
            "S=AC=AK. Unique and triple require neither and both control flips respectively. "
            "Fresh_unique requires both fresh and unique.",
    provenance="Only AL flips from S. Bits indicate AC and AK flips from S, MSB first. "
               "For each history, positive and negative endpoint fields for control bits 00 "
               "(neither ALshift nor ALflip changes S).",
    shared={**codec.META["shared"], "bridges": [list(b) for b in BRIDGES],
            "within": [list(b) for b in WITHIN], "routes": list(BRIDGE_ROUTES)},
    matched=dict(columns=list(MATCH_ARMS),
                 starting_columns={ROUTES[k]: list(v) for k, v in codec.MATCHES.items()},
                 rule=codec.META["matched"]["rule"].replace("AK", "AL")))


def _cell_hist(hist, positive, negative):
    return hist[np.ix_(codec._mask(positive), codec._mask(negative))].sum((0, 1))


def _project(hist, names):
    return codec._project(hist, tuple(POSITIONS[k] for k in names))


def summary(report, cell, route="al", controls="**", history="**"):
    """Condition reversals, never the denominators, on control and historical flips."""
    task, positive, negative = CELLS[cell]
    gain = GAIN[route] * af_pairs._mask(controls, 2)[CONTROLS] * af_pairs._mask(history, 2)[HISTORY]
    fixed, added, pairs, full = [], [], [], []
    for row in report["folds"]:
        h = codec._dense(row[task])
        hist = _cell_hist(h, positive, negative)
        a, b = codec._mass(hist, gain)
        fixed.append(a/2)
        added.append(b/2)
        pairs.append(int(hist.sum())//2)
        full.append(int(h.sum())//2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]

    def mean(denom):
        if all(denom):
            return float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(denom))

    return dict(fixed=fixed, added=added, net=net, pairs=pairs, delta=mean(pairs),
                contribution=mean(full))


def _provenance(events, kind, positive, negative):
    p, n, code = events
    use = codec._mask(positive)[kind[p]] & codec._mask(negative)[kind[n]]
    p, n, code = events[:, use & (GAIN["unique"][code] != 0)]
    out = {}
    for j, key in enumerate(STRATA):
        gain = GAIN["unique"][code]*(HISTORY[code] == j)
        out[key] = [_describe(np.column_stack([np.bincount(side[gain == sign], minlength=len(kind))
                                               for sign in (1, -1)])) for side in (p, n)]
    return out


def _fold(labels, raw, outer):
    row = dict(outer=outer, endpoints={}, within={}, matched={}, provenance={})
    counts = {}
    for target in TYPES:
        c = CLASSES.index(target)
        row[target], events, kind = codec._panel(labels, raw[:, :, c], target)
        scores = raw[[ARMS.index(k) for k in MATCH_ARMS], :, c]
        for name, (task, positive, negative) in CELLS.items():
            if task != target:
                continue
            if name in FOCUS:
                row["provenance"][name] = _provenance(events, kind, positive, negative)
            ep = counts[name] = {ROUTES[k]: v for k, v in
                                 codec._endpoints(events, kind, positive, negative).items()}
            row["endpoints"][name] = {k: [_describe(x) for x in sides] for k, sides in ep.items()}
            row["within"][name] = [[_shared(a, b) for a, b in zip(ep[x], ep[y], strict=True)]
                                   for x, y in WITHIN]
            use = np.where(labels[:, c], codec._mask(positive)[kind], codec._mask(negative)[kind])
            row["matched"][name] = {ROUTES[k]: codec._matched(labels, scores, c, use, v)
                                    for k, v in codec.MATCHES.items()}
    row["shared"] = {k: [_shared(counts[a][k][i], counts[b][k][j]) for a, i, b, j in BRIDGES]
                     for k in BRIDGE_ROUTES}
    return row


def _check_panel(panel, previous, source, target, i):
    h = codec._dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != previous[k] for k in ("positive", "negative"))
            or any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, ties))
            or ties.shape != (8, 8, len(ARMS)) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Changed companion labels, ties or denominators")
    # Both sets of scores must give the identical 64-cell joint distribution
    # on the common six heads, including the previous candidate AK.
    old = ("T", "K", "P", "AK", "AKsame", "AC")
    new = ("T", "K", "P", "AK", "ALsame", "AC")
    here = [ARMS.index(k) for k in new]
    there = [codec.ARMS.index(k) for k in old]
    if (not np.array_equal(_project(h, new), codec._project(codec._dense(previous), old))
            or not np.array_equal(ties[:, :, here], np.asarray(previous["ties"])[:, :, there])):
        raise ValueError("AK joint ranks or ties changed")
    # Remove AK and recover all 11 AL bits, including both direction controls.
    al = h.reshape(8, 8, -1, 2).sum(3)
    for group, (name, pattern) in GROUPS.items():
        if name != target:
            continue
        use = codec._mask(pattern)
        expected = source["groups"][group]["patterns"][i]
        counts = al[np.ix_(use, use)].sum((0, 1))
        joint = {f"{j:011b}": int(counts[j]) for j in np.flatnonzero(counts)}
        if (joint != expected["rank2"] or p[use].sum() != expected["positive"]
                or n[use].sum() != expected["negative"]
                or ties[np.ix_(use, use)].sum((0, 1))[:-1].tolist() != expected["ties"]):
            raise ValueError("AL bitmap, ties or support changed")
    if target == "HYP":
        reduced = _project(h, ("AC", "ALsame", "AL"))
        for j, key in enumerate(STRATA):
            ref = source["hyp_no_sttc_by_positive"][key]["folds"][i]
            if reduced[j, :4].sum(0).tolist() != ref["rank2"]:
                raise ValueError("Fixed-pool HYP stratum changed")
    return h, p, n


def _check_provenance(parts, hist, sizes, endpoints):
    if set(parts) != set(STRATA) or parts["00"] != endpoints["fresh_unique"]:
        raise ValueError("Invalid historical partition")
    for j, key in enumerate(STRATA):
        mass = codec._mass(hist, GAIN["unique"]*(HISTORY == j))
        for side, size, bound in zip(parts[key], sizes, sizes[::-1], strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = side
            if (any(type(x) != int for x in side) or not 0 <= mixed <= num <= min(size, sum(mass))
                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num
                    or [fixed, added] != mass or not -min(added, 2*bound) <= lo <= 0 <= hi <= min(fixed, 2*bound)
                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                raise ValueError("Impossible historical endpoint mass")


def check_public(report):
    previous, source = _read("ak_pairs"), _read("warp_cases")
    if (report["definitions"] != META or source["models"] != list(MODELS)
            or previous["definitions"] != codec.META):
        raise ValueError("Changed arms or definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        old = previous["folds"][i]
        if (row["outer"] != i or old["outer"] != i or set(row["shared"]) != set(BRIDGE_ROUTES)
                or set(row["provenance"]) != set(FOCUS)
                or any(set(row[k]) != set(CELLS) for k in ("endpoints", "within", "matched"))):
            raise ValueError("Changed fold or comparison")
        for target in TYPES:
            h, p, n = _check_panel(row[target], old[target], source, target, i)
            for name, (task, positive, negative) in CELLS.items():
                if task != target:
                    continue
                sizes = p[codec._mask(positive)].sum(), n[codec._mask(negative)].sum()
                hist = _cell_hist(h, positive, negative)
                # Map only route names back for the shared positional consistency checks.
                view = {"within": row["within"]}
                for field, keys in (("endpoints", codec.GAIN), ("matched", codec.MATCHES)):
                    items = row[field][name]
                    if set(items) != {ROUTES[k] for k in keys}:
                        raise ValueError("Missing AL comparison")
                    view[field] = {name: {k: items[ROUTES[k]] for k in keys}}
                codec._check_cell(view, name, hist, sizes)
                if name in FOCUS:
                    _check_provenance(row["provenance"][name], hist, sizes, row["endpoints"][name])
        _joint_support(row)
        for key in BRIDGE_ROUTES:
            for (a, j, b, k), shared in zip(BRIDGES, row["shared"][key], strict=True):
                _check_shared(shared, row["endpoints"][a][key][j], row["endpoints"][b][key][k])


def analyze():
    al, ak = warp.locked(), scatter.locked()
    locks = {**al, "AK": ak["AK"], "AKsame": ak["AKsame"]}
    labels, fold = index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in (*MATCH_ARMS, "AKsame")):
            raise ValueError("Changed AL or AK grid")
        raw = _load((*ARMS, "AKsame"), i, y.shape, locks)[0]
        if not np.array_equal(raw[-1], raw[ARMS.index("ALsame")]):
            raise ValueError("Different same-phase raw scores")
        rows.append(_fold(y, raw[:-1], i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("al_pairs", analyze())
