"""Reconcile AR cuts, endpoint crossings and exact J/K cohorts on grouped fit."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import allocation, innovation, observe, passage, replicate, replicate_design
from .af_threshold import _arm
from .ag_threshold import HYP, STTC
from .am_threshold import _counts, _strict
from .an_threshold import H, S, _net
from .ao_threshold import _decisions
from .ao_wave import _groups
from .c_cube import publish
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

HITS = ("ARbase", "AO", "AP", "AQ", "AR", "ARwithin", "ARshift", "ARq", "ARr")
STEPS = dict(full=("ARbase", "AR"), ao=("AO", "AR"), ap=("AP", "AR"),
             aq=("AQ", "AR"), within=("ARwithin", "AR"), shift=("ARshift", "AR"),
             drop_q=("AR", "ARr"), drop_r=("AR", "ARq"))


def _crossings(a, b, ca, cb):
    state = 8*(a > ca) + 4*(b > ca) + 2*(a > cb) + (b > cb)
    return {f"{x:04b}": int(np.sum(state == x)) for x in np.unique(state)}


def _panel(raw, cuts, col, pos, neg, count):
    take = pos | neg
    out = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()))
    for step, (a, b) in STEPS.items():
        x, z = raw[a][:, col], raw[b][:, col]
        ca, cb = cuts[a][col], cuts[b][col]
        d = _net(raw, a, b, col, pos, neg)
        out[step] = dict(
            corners=_strict(pos[take], x[take], z[take], ca, cb),
            positives=_crossings(x[pos], z[pos], ca, cb),
            negatives=_crossings(x[neg], z[neg], ca, cb),
            decisions=_decisions(d, x > ca, z > cb, pos, neg),
            counts=_counts(d), cuts=[float(ca), float(cb)],
            supported={str(t): _counts(d[np.ix_(count[pos] >= t, count[neg] >= t)])
                       for t in (5, 10)})
    return out


def _queue(y, raw, prob, cuts):
    _, mi, s, _, h = y.T
    j, k = (prob[b][:, HYP] > .5 for b in ("J", "K"))
    states = (1 << np.arange(len(HITS))[::-1]) @ np.stack([prob[b][:, HYP] > .5 for b in HITS])
    result = {}
    for name, mask in (("new_fn", j & ~k), ("recovered_fn", k & ~j)):
        q = mask & h & ~s
        cells = result[name] = {}
        for code in np.unique(states[q]):
            p = q & (states == code)
            r = cells[f"{code:0{len(HITS)}b}"] = dict(n=int(p.sum()))
            for key, col, u, v in (("same", HYP, p, ~s & ~h), ("other", HYP, p, s & ~h),
                                   ("negative", STTC, s & mi, mi & p)):
                r[key] = {t: _counts(_net(raw, a, b, col, u, v)) for t, (a, b) in STEPS.items()}
            r["fn"] = {t: [row[0] for row in _strict(h[p], raw[a][p, HYP], raw[b][p, HYP],
                                                     cuts[a][HYP], cuts[b][HYP])]
                       for t, (a, b) in STEPS.items()}
    return result


def check(row, i, cases, prior):
    for name, panel in row["groups"].items():
        old = prior["groups"][name]
        for key, threshold in (("all", None), ("both", "5")):
            def net(tag):
                u, v = panel[tag]["counts"] if threshold is None else panel[tag]["supported"][threshold]
                return u - v
            win, loss = old[key]["full"]["counts"]
            if net("full") - net("aq") != win - loss:
                raise ValueError("AQ to AR ranks disagree")
        if name in (H, S):
            arms = cases["groups"][name]["folds"][i]["arms"]
            for t, (a, b) in STEPS.items():
                if a not in arms:
                    continue
                reverse = a not in arms[b]["vs"]
                d = arms[a]["vs"][b] if reverse else arms[b]["vs"][a]
                pair = [d["fixed"], d["introduced"]]
                if (panel[t]["counts"] != (pair[::-1] if reverse else pair)
                        or panel[t]["corners"][-1] != [arms[b]["fn"], arms[b]["fp"]]):
                    raise ValueError("AR decision drift")
    for name, cells in row["queue"].items():
        old = prior["queue"][name]
        tracked = cases["tracked"]["folds"][i][name]
        for code in {m[:4] for m in (*cells, *old)}:
            if sum(x["n"] for m, x in cells.items() if m[:4] == code) != sum(
                    x["n"] for m, x in old.items() if m[:4] == code):
                raise ValueError("Historical intersection drift")
        if (sum(v["n"] for v in cells.values()) != tracked["n"]
                or any(sum(v["n"] for m, v in cells.items() if m[j] == "1") != tracked[b]["tp"]
                       for j, b in enumerate(HITS) if b.startswith("AR"))):
            raise ValueError("AR hits changed")


def audit():
    for module in (replicate, passage, allocation, innovation):
        module.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    labels, fold = observe.index()
    count = replicate_design.diagnostics(fold)[:, 0, 0, 0]
    cases, prior = map(_read, ("replicate_cases", "aq_threshold"))
    rows = []
    for i in FOLDS:
        names = (*HITS, "J", "K")
        raw, prob, cuts = [dict(zip(names, v, strict=True))
                           for v in zip(*(_arm(k, i) for k in names), strict=True)]
        if any(not np.array_equal(a, v["ARbase"]) for a, v in zip(
                _arm("AQbase", i), (raw, prob, cuts), strict=True)):
            raise ValueError("AL mismatch")
        y = labels[fold == i].astype(bool)
        panels = {{"H": H, "S": S}.get(g, g[1:]): _panel(raw, cuts, col, p, n, count[fold == i])
                  for g, col, p, n in _groups(y)}
        row = dict(groups=panels, queue=_queue(y, raw, prob, cuts))
        check(row, i, cases, prior["folds"][i])
        rows.append(row)
    return dict(folds=rows, hits=HITS, steps=STEPS, definitions=dict(
        source="Grouped fit. Step from first to second. Counts fixed, added, ties half.",
        corners="Strict >0.5: old, score only, cut only, new. FN and FP. Bits in same order.",
        decisions="Pairs, fixed, added: both always low, either crosses, rest.",
        supported="Require the stated minimum number of beats at both ends.",
        queue="J/K HYP misses without STTC. Same/other negative STTC absent/present, negative as MI+ STTC-."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ar_threshold", audit())
