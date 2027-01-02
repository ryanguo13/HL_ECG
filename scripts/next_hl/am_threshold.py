"""AM on the frozen AJ pools, AL reversals, strict cuts and J/K misses. Fit only."""
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_threshold as th, clock, observe, scatter, steady
from .ag_threshold import CD, HYP, MI, STTC, _hist
from .ai_threshold import _loss
from .aj_threshold import SPECIAL, _rank
from .al_threshold import _pools
from .alignment_overlap import _project
from .c_cube import publish
from .k_cases import _corners
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

BASE = "AMbase"
ARMS = ("AM", "AMturn", "AMabs", "AMr", "AMq")
REFS = ("AC", "ALsame", "AJ", "AK", BASE)
STATES = ("00", "01", "10", "11")


def _strict(truth, a, b, ca, cb):
    corners = _corners(truth, np.stack([a, b]), np.array([ca, cb]))
    return [[corners[key][k] for k in ("fn", "fp")]
            for key in ("old", "score_only", "cut_only", "new")]


def _counts(delta):
    """The input is twice the net repair per pair, positive endpoint first."""
    return [float(np.maximum(delta, 0).sum()/2), float(np.maximum(-delta, 0).sum()/2)]


def _transition(x, y, name, old):
    new = _loss(x[name], y[name])
    d = old - new
    # Average both orders of changing one endpoint at a time, before summing.
    own = old - _loss(x[name], y[BASE]) + _loss(x[BASE], y[name]) - new
    effect = float(own.sum()/4)
    return d, [*_counts(d), float(np.minimum(old, new).sum()/2),
               effect, float(d.sum()/2) - effect]


def _fresh(x, y, old):
    """Each layer independently asks whether AL first broke AC, same and AK agreement."""
    prior = [_loss(x[k], y[k]) for k in ("ALsame", "AC", "AK")]
    masks = []
    for t in (0, 1):
        same, ac, ak = (v > t for v in prior)
        masks.append((same == ac) & (same == ak) & (same != (old > t)))
    return masks


def _split(old, d, masks):
    """Account separately for other pairs touching the same historical endpoints."""
    new = old - d
    moved = np.zeros_like(d)
    for t, take in enumerate(masks):
        moved += take * ((old > t).astype(np.int8) - (new > t))
    # Membership refers to AL's original reversals, even where the new arm agrees with AL.
    touched = masks[0] | masks[1]
    left, right = touched.any(1), touched.any(0)
    other = d - moved
    cells = [float(other[np.ix_(left == p, right == n)].sum()/2)
             for p in (False, True) for n in (False, True)]
    if float(moved.sum()/2) + sum(cells) != float(d.sum()/2):
        raise ValueError("Historical endpoint cells lost half pairs")
    return dict(fresh=_counts(moved), other=_counts(other), overlap=cells)


def _endpoints(d):
    def side(v):
        return [int((v > 0).sum()), int((v < 0).sum()),
                float(v.max(initial=0)/2), float(v.min(initial=0)/2)]
    return [side(d.sum(axis)) for axis in (1, 0)]


def _pool(x, y, previous, special):
    common = ["ALsame", "ALsame", BASE]
    prior = _rank(np.stack([x[k] for k in common]), np.stack([y[k] for k in common]), 0)
    if prior != previous["ALsame"]:
        raise ValueError("Frozen AL endpoint distribution changed")
    old = _loss(x[BASE], y[BASE])
    row = dict(positive=old.shape[0], negative=old.shape[1], pairs=old.size, arms={})
    if special:
        masks = _fresh(x, y, old)
        row["historical"] = dict(
            original=[sum(int((mask & ((old > t) == err)).sum())
                          for t, mask in enumerate(masks))/2 for err in (False, True)],
            endpoints=[int((masks[0] | masks[1]).any(axis).sum()) for axis in (1, 0)],
            arms={})
    for name in ARMS:
        d, rank = _transition(x, y, name, old)
        row["arms"][name] = rank
        if name == "AM":
            row["endpoints"] = _endpoints(d)
        if special:
            row["historical"]["arms"][name] = _split(old, d, masks)
    return row


def _panel(raw, prob, cut, pos, neg, j, single, previous, special):
    reference = np.stack([prob[k][:, j] for k in REFS[:3]])
    out = {}
    for key, (p, n) in _pools(reference, pos, neg, single).items():
        x, y = ({k: v[mask, j] for k, v in raw.items()} for mask in (p, n))
        out[key] = _pool(x, y, previous[key], special)
    take = pos | neg
    out["corners"] = {k: _strict(pos[take], raw[BASE][take, j], raw[k][take, j],
                                 cut[BASE][j], cut[k][j]) for k in ARMS}
    # AJ's historical low pool is not necessarily below the two current cuts.
    low = (prob[BASE][:, j] <= .5) & (prob["AM"][:, j] <= .5)
    cross = (prob[BASE][:, j] > .5) != (prob["AM"][:, j] > .5)
    both_low = low[pos, None] & low[None, neg]
    crossing = cross[pos, None] | cross[None, neg]
    d = (_loss(raw[BASE][pos, j], raw[BASE][neg, j])
         - _loss(raw["AM"][pos, j], raw["AM"][neg, j]))
    out["decisions"] = [_counts(d[mask]) for mask in (both_low, crossing, ~(crossing | both_low))]
    return out


def _history(y, raw, prob, cut, j, k, expected, models):
    mi, s, h = y[:, [MI, STTC, HYP]].T
    hits = np.stack([prob[name][:, HYP] > .5 for name in (BASE, *ARMS)])
    result = {}
    for key, flag in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        take = h & ~s & flag
        if Counter(_hist(~hits, take)) != _project(expected[key], models, (BASE, *ARMS)):
            raise ValueError("Changed J/K decisions or joint cohort membership")
        cells = result[key] = {}
        for state in STATES:
            p = take & (hits[0] == (state[0] == "1")) & (hits[1] == (state[1] == "1"))
            if not p.any():
                continue
            row = cells[state] = dict(n=int(p.sum()), mi=int((p & mi).sum()),
                                      special=int((p & ~mi & y[:, CD]).sum()),
                                      hits=hits[:, p].sum(1).tolist(),
                                      fn=[v[0] for v in _strict(h[p], raw[BASE][p, HYP],
                                          raw["AM"][p, HYP], cut[BASE][HYP], cut["AM"][HYP])])
            for label, left, right, col in (("no_sttc", p, ~h & ~s, HYP),
                                             ("with_sttc", p, ~h & s, HYP),
                                             ("as_sttc_negative", s & mi, p & mi, STTC)):
                x, z = ({name: v[mask, col] for name, v in raw.items()} for mask in (left, right))
                old = _loss(x[BASE], z[BASE])
                row[label] = dict(pairs=old.size, arms={
                    name: _transition(x, z, name, old)[1] for name in ARMS})
    return result


def _shared(y, raw, prob, name):
    """All endpoints common to the two protected groups are MI+ and STTC-."""
    mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
    common = mi & ~s
    def incident(j, pos, neg, axis):
        return (_loss(raw[BASE][pos, j], raw[BASE][neg, j])
                - _loss(raw[name][pos, j], raw[name][neg, j])).sum(axis)/2
    result = {}
    for role, mask in (("positive", common & h), ("negative", common & ~h)):
        a = (incident(HYP, mask, ~h & ~s, 1) if role == "positive"
             else incident(HYP, h & ~s, mask, 0))
        b = incident(STTC, s & mi, mask, 0)
        crossed = (prob[BASE][mask] > .5) != (prob[name][mask] > .5)
        parts = result[role] = {}
        for key, subset in (("cd", cd[mask]), ("no_cd", ~cd[mask])):
            r, t = a[subset], b[subset]
            parts[key] = [len(r), float(r.sum()), float(t.sum()),
                          int(((r > 0) & (t > 0)).sum()), int(((r < 0) & (t < 0)).sum()),
                          int((r*t < 0).sum()), int(crossed[subset][:, [HYP, STTC]].any(1).sum())]
    return result


def _check(row, cases, history, i):
    for group, panel in row["groups"].items():
        pool = panel["all"]
        if group == SPECIAL:
            for key, ref in history.items():
                a = panel[key]
                if any(a[k] != ref[k] for k in ("positive", "negative")):
                    raise ValueError("Changed historical support")
                for name in ARMS:
                    target = ref["arms"][name]
                    old = a["historical"]
                    if (old["original"] != [target["old_fixed"], target["old_added"]]
                            or old["arms"][name]["fresh"] != [target["recovered"], target["lost"]]
                            or a["arms"][name][:3] != [target[k] for k in ("fixed", "added", "shared")]):
                        raise ValueError("AL historical reversals disagree with release")
            continue
        ref = cases["groups"][group]["folds"][i]
        for name in ARMS:
            arm = ref["arms"][name]
            v = arm["vs"][BASE]
            if (pool["pairs"] != ref["pairs"] or pool["arms"][name][:3] !=
                    [v[k] for k in ("fixed", "introduced", "shared")]
                    or panel["corners"][name][-1] != [arm["fn"], arm["fp"]]):
                raise ValueError("AM rank or cut changed")


def audit():
    clock.locked()
    scatter.locked()
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    prior, history = (_read(k)["folds"] for k in ("al_threshold", "clock_history"))
    cases = _read("clock_cases")
    labels, fold = observe.index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
        names = REFS + ARMS
        raw, prob, cut = [dict(zip(names, v, strict=True))
                          for v in zip(*(th._arm(k, i) for k in names), strict=True)]
        if any(not np.array_equal(v["ALsame"], a) for v, a in
               zip((raw, prob, cut), th._arm("AJsame", i), strict=True)):
            raise ValueError("AJ common head changed")
        groups = {}
        for group, j, pos, neg in (("HYP", HYP, h, ~h), ("STTC", STTC, s, ~s),
                                   ("HYP_no_STTC", HYP, h & ~s, ~h & ~s),
                                   (SPECIAL, HYP, h & ~s & ~mi & cd, ~h & ~s),
                                   ("STTC_MI", STTC, s & mi, ~s & mi)):
            single = y[:, 0] & (y.sum(1) == 1) if j == HYP else None
            groups[group] = _panel(raw, prob, cut, pos, neg, j, single,
                                   prior[i]["groups"][group], group == SPECIAL)
        jk = [th._arm(k, i)[1][:, HYP] > .5 for k in ("J", "K")]
        row = dict(groups=groups, shared={k: _shared(y, raw, prob, k) for k in ARMS},
                   history=_history(y, raw, prob, cut, *jk, cases["tracked"]["patterns"][i],
                                    cases["models"]))
        _check(row, cases, history[i], i)
        rows.append(row)
    return dict(base=BASE, arms=list(ARMS), folds=rows, definitions=dict(
        units="Grouped fit folds 0-4. Every arm versus AMbase. Half ties. No cross-fold pairs.",
        pools="Same as al_threshold. Tiny uses AC, ALsame, AJ both <=.5 and ALsame positive <=.05. "
              "Norm restricts negatives to single-label NORM. Special restricts positives only.",
        ranks="Pool arms: fixed, added, shared, positive effect, negative effect. "
              "Effects average both orders of switching one side's raw scores.",
        endpoints="AM only. Positive then negative. Counts better, worse, maximum gain, minimum net.",
        corners="False negatives and positives with base, score only, cut only, both. Strict p>.5.",
        decisions="AM fixed and added where both always low, either crosses, remaining stable pairs.",
        historical="Old AL fixes and additions where AC, same and AK agreed. Positive and negative "
                   "endpoints touching these reversals in each pool. Fresh and other show fixes and "
                   "additions. Other nets split by touching these endpoints, positive then negative "
                   "bits in 00 01 10 11 order.",
        shared="MI+ STTC- by HYP and CD status. Count, HYP net, STTC net, both gain, both lose, "
               "opposite signs, cross either cut. Do not sum HYP effects over both endpoint roles.",
        history="HYP without STTC. J to K new and recovered misses by AMbase/AM hit bits. Empty "
                "cells omitted. Hits in base then arms order. FN in corners order. Ranks by "
                "negative STTC status and as MI+ STTC negatives."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("am_threshold", audit())
