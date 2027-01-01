"""AK decisions on the exact held-out endpoints used in the AJ audit. Grouped fit only."""

from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_threshold as th, observe, scatter, steady
from .ag_threshold import CD, HYP, MI, STTC, _hist
from .ai_threshold import _loss
from .aj_threshold import SPECIAL, _rank
from .alignment_overlap import _project
from .c_cube import publish
from .k_cases import _corners
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

ARMS = ("AC", "AKsame", "AJ", "AK")
BASES = ARMS[:3]


def _endpoints(x, y, *, detail=True):
    """The old AJ-positive net change selects the strata, never the AK score."""
    loss = np.stack([_loss(a, b) for a, b in zip(x, y, strict=True)])
    aj, ak = (loss[1] - loss[2:]) / 2
    out = {k: _rank(x[[b, 1, 3]], y[[b, 1, 3]], 0, endpoints=detail)
           for b, k in enumerate(BASES)}
    if detail:
        for axis, tag in ((1, "positive"), (0, "negative")):
            old, new = aj.sum(axis), ak.sum(axis)
            cells = {}
            for name, mask in (("lost", old < 0), ("even", old == 0), ("won", old > 0)):
                a, b = old[mask], new[mask]
                cells[name] = dict(n=len(a), aj=float(a.sum()), ak=float(b.sum()),
                                   ak_wins=int((b > 0).sum()), ak_losses=int((b < 0).sum()),
                                   ak_gain=float(b[b > 0].sum()), ak_damage=float(b[b < 0].sum()))
            out[tag] = cells
    return out


def _panel(raw, prob, cut, pos, neg, j, single, prior=None):
    if not pos.any() or not neg.any() or (pos & neg).any():
        raise ValueError("Empty or overlapping ranking sides")
    # Fixed BEFORE looking at AK. Some previously low endpoints can cross in AK.
    low = (prob[:3, :, j] <= .5).all(0)
    tiny = low & (prob[1, :, j] <= .05)
    pools = {"all": (pos, neg), "tiny": (pos & tiny, neg & low)}
    if single is not None:
        pools.update(norm=(pos, neg & single), tiny_norm=(pos & tiny, neg & low & single))
    result = {}
    for name, (p, n) in pools.items():
        x, y = raw[:, p, j], raw[:, n, j]
        row = result[name] = _endpoints(x, y)
        if prior and name in ("all", "tiny"):
            # Identical cohort, historical rank accounting and entire endpoint distribution.
            if _rank(x, y, 1) != prior[name]:
                raise ValueError("AJ endpoint or denominator changed")
        row["crossed"] = [int((m & (prob[3, :, j] > .5)).sum()) for m in (p, n)]
    take = pos | neg
    result["corners"] = {k: _corners(pos[take], raw[[b, 3]][:, take, j], cut[[b, 3], j])
                         for b, k in enumerate(BASES)}
    return result


def _history(y, raw, prob, cut, i, refs):
    s, h = y[:, [STTC, HYP]].T
    hit = prob[:, :, HYP] > .5
    j, k = (th._arm(name, i)[1][:, HYP] > .5 for name in ("J", "K"))
    eligible = h & ~s
    old, back = eligible & j & ~k, eligible & ~j & k
    for source, names, ids in ((refs[0], ("AC", "AJsame", "AJ"), [0, 1, 2]),
                                (refs[1], ("AC", "AKsame", "AK"), [0, 1, 3])):
        for key, mask in (("new_fn", old), ("recovered_fn", back)):
            patterns = source["tracked"]["patterns"][i][key]
            if Counter(_hist(~hit[ids], mask)) != _project(patterns, source["models"], names):
                raise ValueError("Historical misses changed")
    groups = dict(history43=old, history11=back, cd235=eligible & ~y[:, MI] & y[:, CD])
    groups.update({"hits" + bits: old & (hit[1:] == np.array(list(bits), int)[:, None]).all(0)
                   for bits in _hist(hit[1:], old)})
    out = {}
    for name, mask in groups.items():
        x = raw[:, mask, HYP]
        out[name] = dict(n=int(mask.sum()), hits=hit[:, mask].sum(1).tolist(),
                         patterns=_hist(hit, mask), margin_sum=(x-cut[:, HYP, None]).sum(1).tolist(),
                         corners=_corners(h[mask], x[[2, 3]], cut[[2, 3], HYP]),
                         no_sttc=_endpoints(x, raw[:, ~h & ~s, HYP], detail=False),
                         with_sttc=_endpoints(x, raw[:, ~h & s, HYP], detail=False))
    return out


def audit():
    scatter.locked()
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    prior = _read("aj_threshold")["comparisons"]["AJsame"]
    refs = [_read(name + "_cases") for name in ("steady", "scatter")]
    labels, fold = observe.index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        raw, prob, cut = [np.stack(v) for v in zip(*(th._arm(k, i) for k in ARMS), strict=True)]
        if any(not np.array_equal(a[1], b) for a, b in
               zip((raw, prob, cut), th._arm("AJsame", i), strict=True)):
            raise ValueError("Changed common head")
        mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
        groups = {}
        for name, j, pos, neg in (("HYP", HYP, h, ~h), ("STTC", STTC, s, ~s),
                                  ("HYP_no_STTC", HYP, h & ~s, ~h & ~s),
                                  (SPECIAL, HYP, h & ~s & ~mi & cd, ~h & ~s),
                                  ("STTC_MI", STTC, s & mi, ~s & mi)):
            single = (y[:, 0] & (y.sum(1) == 1)) if j == HYP else None
            r = groups[name] = _panel(raw, prob, cut, pos, neg, j, single, prior[i]["groups"][name])
            if name == SPECIAL:
                expected = refs[1]["hyp_no_sttc_by_positive"]["01"]["folds"][i]["vs"]["AKsame"]
            else:
                table = refs[1]["groups"][name]["patterns"][i]["rank2"]
                c = _project(table, refs[1]["models"], ("AKsame", "AK"))
                expected = dict(fixed=c["10"]/2, introduced=c["01"]/2, shared=c["11"]/2)
            if any(r["all"]["AKsame"][k] != expected[k] for k in ("fixed", "introduced", "shared")):
                raise ValueError("AK rank comparison changed")
        rows.append(dict(groups=groups, history=_history(y, raw, prob, cut, i, refs)))
    return dict(arms=list(ARMS), folds=rows, definitions=dict(
        source="Existing grouped fit only. Fold order 0..4. Each named baseline compared to AK.",
        pools="All within fold. Tiny fixes AC, same and AJ probabilities <=.5 at both ends, "
              "same positive <=.05. Norm limits negatives to single NORM. Crossed counts AK hits.",
        endpoints="AJ net vs same defines lost/even/won separately for positive and negative. "
                  "AK net also vs same. Shared endpoints, half credit for ties.",
        history="J to K HYP misses and recoveries without STTC. Hits suffix in same, AJ, AK order. "
                "Patterns use all four arms. Margin = raw minus own cut. Corners from AJ to AK."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ak_threshold", audit())
