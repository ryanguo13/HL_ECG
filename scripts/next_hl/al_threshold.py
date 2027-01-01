"""AL cut crossings, shared endpoints and exact AJ pools on grouped fit."""
from collections import Counter

import numpy as np

from . import af_threshold as th, observe, scatter, steady, warp
from .ag_threshold import CD, HYP, MI, STTC, _hist
from .ai_threshold import _loss
from .aj_threshold import SPECIAL, _rank
from .alignment_overlap import _project
from .c_cube import publish
from .k_cases import _corners
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

ARMS = ("AC", "ALsame", "AJ", "AK", "AL")
BASES = ARMS[:-1]


def _pools(prob, pos, neg, single):
    if not pos.any() or not neg.any() or (pos & neg).any():
        raise ValueError("Both endpoint sets must exist and be disjoint")
    low = (prob[:3] <= .5).all(0)
    tiny = low & (prob[1] <= .05)
    out = dict(all=(pos, neg), tiny=(pos & tiny, neg & low))
    if single is not None:
        out.update(norm=(pos, neg & single), tiny_norm=(pos & tiny, neg & low & single))
    return out


def _common(x, y):
    """Net changes vs the same unregistered timing, by AK endpoint direction."""
    same, ak, al = (_loss(x[b], y[b]) for b in (1, 3, 4))
    old, new = (same - ak) / 2, (same - al) / 2
    out = {}
    for side, axis in (("positive", 1), ("negative", 0)):
        a, b = old.sum(axis), new.sum(axis)
        out[side] = {
            label: dict(n=int(mask.sum()), ak=float(a[mask].sum()), al=float(b[mask].sum()),
                        won=int((b[mask] > 0).sum()), lost=int((b[mask] < 0).sum()))
            for label, mask in (("lost", a < 0), ("even", a == 0), ("won", a > 0))}
    return out


def _panel(raw, prob, cut, pos, neg, j, single, previous):
    rows = {}
    for name, (p, n) in _pools(prob[:, :, j], pos, neg, single).items():
        x, y = raw[:, p, j], raw[:, n, j]
        if _rank(x[[1, 1, 3]], y[[1, 1, 3]], 0) != previous[name]["AKsame"]:
            raise ValueError("AK pool changed")
        rows[name] = {k: _rank(x[[b, 1, 4]], y[[b, 1, 4]], 0) for b, k in enumerate(BASES)}
        rows[name]["endpoints"] = _common(x, y)
    m = pos | neg
    rows["corners"] = {k: _corners(pos[m], raw[[b, 4]][:, m, j], cut[[b, 4], j])
                       for b, k in enumerate(BASES)}
    return rows


def _history(y, raw, prob, cuts, i, sources):
    eligible = y[:, HYP] & ~y[:, STTC]
    hit = prob[:, :, HYP] > .5
    j, k = (th._arm(name, i)[1][:, HYP] > .5 for name in ("J", "K"))
    result = {}
    for key, mask in (("new_fn", eligible & j & ~k), ("recovered_fn", eligible & ~j & k)):
        for ref, idx, names in zip(sources, (3, 4), (("AC", "AKsame", "AK"),
                                                       ("AC", "ALsame", "AL")), strict=True):
            expected = _project(ref["tracked"]["patterns"][i][key], ref["models"], names)
            if Counter(_hist(~hit[[0, 1, idx]], mask)) != expected:
                raise ValueError("Historical joint decisions drifted")
        x = raw[:, mask, HYP]
        result[key] = dict(patterns=_hist(hit, mask),
                           corners=_corners(y[mask, HYP], x[[3, 4]], cuts[[3, 4], HYP]),
                           vs_ak=_rank(x[[3, 1, 4]], raw[[3, 1, 4]][:, ~y[:, HYP] & ~y[:, STTC], HYP], 0))
    return result


def _shared(y, raw, prob, b):
    """Identical HYP positives and STTC negatives in the two protected pools."""
    mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
    mask = h & ~s & mi
    # Each pair has precisely one endpoint on this shared side.
    def incident(j, p, n, axis):
        return sum(sign * _loss(raw[t, p, j], raw[t, n, j]).sum(axis)
                   for t, sign in ((b, 1), (4, -1))) / 2
    a = incident(HYP, mask, ~h & ~s, 1)
    d = incident(STTC, s & mi, mask, 0)
    r = {}
    for key, take in (("all", mask), ("cd", mask & cd), ("no_cd", mask & ~cd)):
        u, v = a[take[mask]], d[take[mask]]
        # positive signs indicate fewer inversions, regardless of endpoint role
        r[key] = dict(n=len(u), hyp=float(u.sum()), sttc=float(v.sum()),
                      same_gain=int(((u > 0) & (v > 0)).sum()),
                      same_loss=int(((u < 0) & (v < 0)).sum()),
                      trade=int((u*v < 0).sum()), patterns=_hist(np.vstack(
                          [prob[[b, 4], :, j] > .5 for j in (HYP, STTC)]), take))
    return r


def audit():
    warp.locked()
    scatter.locked()
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    prior = _read("ak_threshold")["folds"]
    sources = [_read(k + "_cases") for k in ("scatter", "warp")]
    labels, fold = observe.index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        raw, prob, cut = [np.stack(v) for v in zip(*(th._arm(k, i) for k in ARMS), strict=True)]
        for name in ("AKsame", "AJsame"):
            if any(not np.array_equal(a[1], b) for a, b in
                   zip((raw, prob, cut), th._arm(name, i), strict=True)):
                raise ValueError("Common head changed")
        mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
        groups = {}
        for name, j, pos, neg in (("HYP", HYP, h, ~h), ("STTC", STTC, s, ~s),
                                  ("HYP_no_STTC", HYP, h & ~s, ~h & ~s),
                                  (SPECIAL, HYP, h & ~s & ~mi & cd, ~h & ~s),
                                  ("STTC_MI", STTC, s & mi, ~s & mi)):
            single = (y[:, 0] & (y.sum(1) == 1)) if j == HYP else None
            groups[name] = _panel(raw, prob, cut, pos, neg, j, single, prior[i]["groups"][name])
        rows.append(dict(groups=groups, history=_history(y, raw, prob, cut, i, sources),
                         shared={k: _shared(y, raw, prob, b) for b, k in enumerate(BASES)}))
    return dict(arms=list(ARMS), folds=rows, definitions=dict(
        pools="Frozen AJ membership. All named comparisons move to AL. Half credit for ties.",
        endpoints="Stratify by AK vs same, sum AL vs same on identical endpoints.",
        history="Hits in arm order. Corners and ranks go from AK to AL.",
        shared="HYP positives with MI but no STTC serve as STTC negatives too. "
               "Hits in reference, AL order for HYP then STTC. Trade requires opposite signs."))


if __name__ == "__main__":
    publish("al_threshold", audit())
