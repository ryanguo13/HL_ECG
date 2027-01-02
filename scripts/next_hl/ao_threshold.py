"""Grouped fit only. AO strict cuts and endpoint influence, no fits or extraction."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import innovation, innovation_design, steady, transport, transport_design
from .af_threshold import _arm
from .ag_threshold import CD, HYP, MI, STTC
from .aj_threshold import SPECIAL
from .al_threshold import _pools
from .am_threshold import _counts, _strict
from .an_threshold import H, S, _common, _net
from .c_cube import publish
from .observe import index
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

BASE = "AObase"
STEPS = {"full": (BASE, "AO"), "drop_r": ("AO", "AOq")}
HISTORY = {"an": (BASE, "AN"), "an_drop_r": ("AN", "ANq"), "vs_an": ("AN", "AO")}
BITS = ("00", "01", "10", "11")
ARMS = ("AO", "AOq", "AOr", "AOshift", "AOsort", "AN", "ANq", "AC", "ALsame")
HITS = (BASE, "AN", "AO", "AOq")


def _sides(d, p, n):
    """Positive, negative bits in 00, 01, 10, 11 order. Empty cells count as zero."""
    return [[int(x.size), *_counts(x)] for a in (False, True) for b in (False, True)
            for x in (d[np.ix_(p == a, n == b)],)]


def _incident(d, sp, sn, bp, bn):
    """Rank both sides independently. Exclude the union, including their pair only once."""
    if d.shape != (len(sp), len(sn)) or sp.shape != bp.shape or sn.shape != bn.shape:
        raise ValueError("Mismatched endpoint masks")
    sides = d.sum(1), d.sum(0)
    row = dict(counts=_counts(d), support=_sides(d, bp, bn), shared=_sides(d, sp, sn),
               endpoints=[[int((v > 0).sum()), int((v < 0).sum())] for v in sides])
    if d.size:
        for label, extreme in (("best", np.argmax), ("worst", np.argmin)):
            i, j = map(extreme, sides)
            a, b = sides[0][i], sides[1][j]
            row[label] = dict(net=[float(a/2), float(b/2)], shared=[bool(sp[i]), bool(sn[j])],
                              support=[bool(bp[i]), bool(bn[j])], joint=float(d[i, j]/2),
                              remaining=float((d.sum()-a-b+d[i, j])/2))
    return row


def _decisions(d, old, new, p, n):
    low, cross = ~(old | new), old != new
    below = low[p, None] & low[None, n]
    moves = cross[p, None] | cross[None, n]
    return [[int(mask.sum()), *_counts(d[mask])] for mask in (below, moves, ~(below | moves))]


def _panel(raw, prob, cut, col, pos, neg, single, shared, enough):
    old = np.stack([prob[k][:, col] for k in ("AC", "ALsame", "AJ")])
    mask = pos | neg
    result = dict(corners={
        tag: _strict(pos[mask], raw[a][mask, col], raw[b][mask, col], cut[a][col], cut[b][col])
        for tag, (a, b) in STEPS.items()})
    for key, (p, n) in _pools(old, pos, neg, single).items():
        row = result[key] = dict(positive=int(p.sum()), negative=int(n.sum()),
                                 pairs=int(p.sum()*n.sum()), arms={})
        for name in ARMS:
            row["arms"][name] = _counts(_net(raw, BASE, name, col, p, n))
        for tag, (a, b) in STEPS.items():
            d = _net(raw, a, b, col, p, n)
            step = row[tag] = _incident(d, shared[p], shared[n], enough[p], enough[n])
            if key == "all":
                step["decisions"] = _decisions(d, prob[a][:, col] > .5, prob[b][:, col] > .5, p, n)
    return result


def _association(x, y):
    """Endpoints are shared. Separate gains, losses and zero net for both comparisons."""
    pairs = {}
    for i, u in enumerate("-0+"):
        for j, v in enumerate("-0+"):
            take = (np.sign(x) == i-1) & (np.sign(y) == j-1)
            pairs[u+v] = [int(take.sum()), float(x[take].sum()/2), float(y[take].sum()/2)]
    return pairs


def _contrast(y, raw):
    _, mi, s, cd, h = y.T
    pos, neg = h & ~s, ~h & ~s
    special = ~mi[pos] & cd[pos]
    result = {}
    for tag, (a, b) in STEPS.items():
        d = _net(raw, a, b, HYP, pos, neg)
        prior = _net(raw, *HISTORY["an" if tag == "full" else "an_drop_r"], HYP, pos, neg)
        result[tag] = dict(
            negative=_association(d[special].sum(0), d[~special].sum(0)),
            vs_an_positive=_association(prior.sum(1), d.sum(1)),
            vs_an_negative=_association(prior.sum(0), d.sum(0)))
    return result


def _unavailable(y, raw, prob, beats):
    """Stay on exactly the same AN no-graph positives and the same negative pools."""
    norm, mi, s, cd, h = y.T
    pos, neg = h & ~s & ~mi & cd, ~h & ~s
    old = np.stack([prob[k][:, HYP] for k in ("AC", "ALsame", "AJ")])
    pools = _pools(old, pos, neg, norm & (y.sum(1) == 1))
    out = {}
    for label, subset in (("no_beats", beats == 0), ("short", (beats > 0) & (beats < 5))):
        parts = out[label] = {}
        for key, (p, n) in pools.items():
            p = p & subset
            row = parts[key] = dict(positive=int(p.sum()), pairs=int(p.sum()*n.sum()))
            for tag, (a, b) in {**STEPS, **HISTORY}.items():
                d = _net(raw, a, b, HYP, p, n)
                row[tag] = _counts(d)
    return out


def _queue(y, raw, prob, cut):
    _, mi, s, _, h = y.T
    j, k = (prob[b][:, HYP] > .5 for b in ("J", "K"))
    hits = np.stack([prob[b][:, HYP] > .5 for b in HITS])
    state = np.array([8, 4, 2, 1]) @ hits
    out = {}
    for label, mask in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        q = mask & h & ~s
        cells = out[label] = {}
        for code in np.unique(state[q]):
            p = q & (state == code)
            row = cells[f"{code:04b}"] = dict(n=int(p.sum()), hits={
                name: int((prob[name][p, HYP] > .5).sum()) for name in ARMS})
            row["fn"] = {tag: [v[0] for v in _strict(h[p], raw[a][p, HYP], raw[b][p, HYP],
                                                    cut[a][HYP], cut[b][HYP])]
                         for tag, (a, b) in STEPS.items()}
            for name, col, left, right in (("no_sttc", HYP, p, ~s & ~h),
                                           ("with_sttc", HYP, p, s & ~h),
                                           ("as_negative", STTC, s & mi, mi & p)):
                rank = row[name] = dict(pairs=int(left.sum()*right.sum()))
                for tag, (a, b) in {**STEPS, **HISTORY}.items():
                    rank[tag] = _counts(_net(raw, a, b, col, left, right))
    return out


def _check(row, cases, previous, i):
    for group, name in ((H, H), (S, S), ("01", SPECIAL)):
        panel = row["groups"][group]
        for key, pool in panel.items():
            if key == "corners":
                continue
            ref = previous["groups"][name][key]
            if (any(pool[k] != ref[k] for k in ("positive", "negative", "pairs"))
                    or any(pool["arms"][k] != ref["arms"][k] for k in ("AN", "ANq"))):
                raise ValueError("Changed AJ pool or AN history")
        if name != SPECIAL:
            ref = cases["groups"][name]["folds"][i]["arms"]
            for tag, (a, b) in STEPS.items():
                v = ref[b]["vs"][a]
                if (panel["all"][tag]["counts"] != [v["fixed"], v["introduced"]] or
                        panel["corners"][tag][-1] != [ref[b]["fn"], ref[b]["fp"]]):
                    raise ValueError("AO decision or rank drift")
    for key, cells in row["queue"].items():
        tracked = cases["tracked"]["folds"][i][key]
        if (sum(r["n"] for r in cells.values()) != tracked["n"] or
                any(sum(r["hits"][k] for r in cells.values()) != tracked[k]["tp"]
                    for k in ("AO", "AOq", "AOshift", "AOsort", "AOr", "AC"))):
            raise ValueError("Changed J/K queue")


def _beats(fold):
    beats = None
    for module in (transport_design, innovation_design):
        stats = module.diagnostics(fold)
        count = stats[:, 0, 0, 0].copy()
        if ((beats is not None and not np.array_equal(beats, count))
                or stats[count >= 5, :, :, 1].any()):
            raise ValueError("AN and AO no longer share the same five-beat support")
        beats = count
    return beats


def audit():
    innovation.locked()
    transport.locked()
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    labels, fold = index()
    beats = _beats(fold)
    prev, cases = _read("an_threshold")["folds"], _read("innovation_cases")
    rows = []
    for i in FOLDS:
        names = (BASE, *ARMS, "AJ", "J", "K")
        raw, prob, cut = [dict(zip(names, part, strict=True))
                          for part in zip(*(_arm(k, i) for k in names), strict=True)]
        for a, b in zip(_arm("AJsame", i), (raw, prob, cut), strict=True):
            if not np.array_equal(a, b["ALsame"]):
                raise ValueError("Changed AJ reference")
        y, count = labels[fold == i].astype(bool), beats[fold == i]
        norm, mi, s, cd, h = y.T
        groups = {S: (STTC, mi & s, mi & ~s), H: (HYP, ~s & h, ~s & ~h)}
        for k in BITS:
            groups[k] = (HYP, ~s & h & (mi == (k[0] == "1")) & (cd == (k[1] == "1")), ~s & ~h)
        single = norm & (y.sum(1) == 1)
        panels = {k: _panel(raw, prob, cut, col, p, n, single if col == HYP else None,
                            mi & ~s, count >= 5) for k, (col, p, n) in groups.items()}
        row = dict(groups=panels, shared={k: _common(y, raw, a, b) for k, (a, b) in STEPS.items()},
                   contrast=_contrast(y, raw), unavailable=_unavailable(y, raw, prob, count),
                   queue=_queue(y, raw, prob, cut))
        _check(row, cases, prev[i], i)
        rows.append(row)
    return dict(folds=rows, definitions=dict(
        source="Grouped fit folds 0-4, raw score, ties half wrong. All rank counts are fixed, added.",
        steps={**STEPS, **HISTORY}, arms="Relative to AObase, verified equivalent to AL.",
        groups="MI and CD bits on HYP positives only. All HYP negatives without STTC in each fold.",
        pools="Tiny: AC, ALsame and AJ both <=.5, ALsame positive <=.05. Norm: single NORM negative.",
        corners="FN/FP, old, score only, cut only, both. Strict probability > .5.",
        decisions="Pairs, fixed, added where both always <= .5, either crosses, rest.",
        endpoints="Positive then negative counts gaining and losing. Best and worst per side "
                  "independently, first on ties. Remaining net removes their union once, fixed heads.",
        support="Pairs, fixed, added in 00 01 10 11 order, positive then negative >=5 beats. "
                "Shared uses the same order for MI+ STTC- membership.",
        shared="HYP role and CD bit. Count, HYP net, STTC net, both gain, both lose, opposite. "
               "HYP roles overlap. Pairs sharing endpoints are not independent.",
        contrast="Count and two nets by their signs. Negative compares 01 with remaining positives. "
                 "vs_an compares AN with AO, each vs AL or after its own R deletion.",
        unavailable="01 positives with zero or one to four beats in AN and AO.",
        queue="J to K new or recovered misses without STTC split by hit bits " + ", ".join(HITS) +
              ". Empty cells omitted. FN follows corners. HYP ranks by negative STTC status and "
              "as STTC negatives with MI."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ao_threshold", audit())
