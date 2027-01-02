"""Cross-check AP versus AO at fixed cutoffs and on supported grouped-fit endpoints."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import allocation, allocation_design, innovation, innovation_design, steady
from .af_threshold import _arm
from .ag_threshold import HYP, STTC
from .al_threshold import _pools
from .am_threshold import _counts, _strict
from .an_threshold import H, S, _net
from .ao_threshold import BITS, _decisions, _incident
from .c_cube import publish
from .observe import index
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

BASE = "APbase"
STEPS = dict(full=(BASE, "AP"), ao=(BASE, "AO"), change=("AO", "AP"),
             drop_r=("AP", "APq"), drop_q=("AP", "APr"))
HITS = (BASE, "AO", "AP", "APq", "APr")


def _cost(raw, col, p, n):
    return {k: _counts(_net(raw, a, b, col, p, n)) for k, (a, b) in STEPS.items()}


def _queue(y, raw, prob, cuts):
    _, mi, s, _, h = y.T
    j, k = (prob[b][:, HYP] > .5 for b in ("J", "K"))
    hits = np.stack([prob[b][:, HYP] > .5 for b in HITS])
    state = (1 << np.arange(len(hits))[::-1]) @ hits
    out = {}
    for label, mask in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        q = mask & h & ~s
        cells = out[label] = {}
        for code in np.unique(state[q]):
            p = q & (state == code)
            cells[f"{code:05b}"] = dict(
                n=int(p.sum()), no_sttc=_cost(raw, HYP, p, ~s & ~h),
                with_sttc=_cost(raw, HYP, p, s & ~h), as_negative=_cost(raw, STTC, s & mi, mi & p),
                fn={tag: [v[0] for v in _strict(h[p], raw[a][p, HYP], raw[b][p, HYP],
                                                cuts[a][HYP], cuts[b][HYP])]
                    for tag, (a, b) in STEPS.items()})
    return out


def _panel(raw, prob, cuts, col, p, n, beats, shared, norm):
    enough = beats >= 5
    take = p | n
    out = dict(corners={t: _strict(p[take], raw[a][take, col], raw[b][take, col],
                                   cuts[a][col], cuts[b][col]) for t, (a, b) in STEPS.items()})
    old = np.stack([prob[k][:, col] for k in ("AC", "ALsame", "AJ")])
    pools = _pools(old, p, n, norm)
    pools["both"] = p & enough, n & enough
    for tag, (x, z) in pools.items():
        r = out[tag] = dict(positive=int(x.sum()), negative=int(z.sum()), pairs=int(x.sum()*z.sum()))
        for t, (a, b) in STEPS.items():
            d = _net(raw, a, b, col, x, z)
            if tag in ("all", "both"):
                row = r[t] = _incident(d, shared[x], shared[z], enough[x], enough[z])
                row["decisions"] = _decisions(d, prob[a][:, col] > .5, prob[b][:, col] > .5, x, z)
            else:
                r[t] = _counts(d)
                r.setdefault("both", {})[t] = _counts(d[np.ix_(enough[x], enough[z])])
    out["short"] = _cost(raw, col, p & (beats > 0) & ~enough, n)
    out["none"] = _cost(raw, col, p & (beats == 0), n)
    return out


def _check(row, cases, previous, hist, i):
    for name, panel in row["groups"].items():
        prev = previous["groups"][name]
        for key in ("all", "tiny", "norm", "tiny_norm"):
            if key not in panel:
                continue
            r, ref = panel[key], prev[key]
            if (any(r[k] != ref[k] for k in ("positive", "negative", "pairs"))
                    or (r["ao"]["counts"] if key == "all" else r["ao"]) != ref["full"]["counts"]):
                raise ValueError("Changed pool or AO counts")
        if name in (S, H):
            arms = cases["groups"][name]["folds"][i]["arms"]
            for tag in ("full", "drop_r", "drop_q"):
                a, b = STEPS[tag]
                ref = arms[b]["vs"][a]
                if (panel["all"][tag]["counts"] != [ref["fixed"], ref["introduced"]]
                        or panel["corners"][tag][-1] != [arms[b]["fn"], arms[b]["fp"]]):
                    raise ValueError("Changed AP decisions")
        if name in ("01", H):
            support = hist["by_support" if name == "01" else "by_support_all"]
            for cell, k in enumerate(BITS):
                ref = support[k]["folds"][i]
                for tag, key in (("full", "vs_al"), ("drop_r", "drop_r")):
                    x = ref[key]
                    if panel["all"][tag]["support"][cell] != [ref["pairs"], x["fixed"], x["added"]]:
                        raise ValueError("Changed support ranks")
    for label, cells in row["queue"].items():
        tracked = cases["tracked"]["folds"][i][label]
        if (sum(x["n"] for x in cells.values()) != tracked["n"]
                or any(sum(x["n"] for mask, x in cells.items() if mask[j] == "1") != tracked[k]["tp"]
                       for j, k in enumerate(HITS) if k != "AO")):
            raise ValueError("AP queue drift")


def audit():
    allocation.locked()
    innovation.locked()
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    labels, fold = index()
    beats = allocation_design.diagnostics(fold)
    old = innovation_design.diagnostics(fold)
    count = beats[:, 0, 0, 0]
    if (not np.array_equal(count, old[:, 0, 0, 0])
            or any(x[count >= 5, :, :, 1].any() for x in (beats, old))):
        raise ValueError("AO and AP support changed")
    cases, prev, hist = map(_read, ("allocation_cases", "ao_threshold", "allocation_history"))
    rows = []
    for i in FOLDS:
        names = (*HITS, "AC", "AJ", "ALsame", "J", "K")
        raw, prob, cut = [dict(zip(names, part, strict=True))
                          for part in zip(*(_arm(k, i) for k in names), strict=True)]
        for k, key in (("AJsame", "ALsame"), ("AObase", BASE)):
            if any(not np.array_equal(a, r[key]) for a, r in zip(_arm(k, i), (raw, prob, cut), strict=True)):
                raise ValueError("Changed baseline")
        y, b = labels[fold == i].astype(bool), count[fold == i]
        norm, mi, s, cd, h = y.T
        groups = {S: (STTC, s & mi, ~s & mi), H: (HYP, h & ~s, ~h & ~s)}
        for k in BITS:
            groups[k] = (HYP, h & ~s & (mi == (k[0] == "1")) & (cd == (k[1] == "1")), ~h & ~s)
        single = norm & (y.sum(1) == 1)
        panels = {k: _panel(raw, prob, cut, col, p, n, b, mi & ~s, single if col == HYP else None)
                  for k, (col, p, n) in groups.items()}
        row = dict(groups=panels, queue=_queue(y, raw, prob, cut))
        _check(row, cases, prev["folds"][i], hist, i)
        rows.append(row)
    return dict(folds=rows, definitions=dict(
        source="Grouped fit. Same-fold raw ranks. Counts are fixed, added, ties half wrong.",
        steps=STEPS, hits=HITS, groups="MI, CD bits on HYP positives without STTC. Same negative pool.",
        both="At least five beats at both ends. Short and none restrict only the positive endpoint.",
        corners="Strict probability > .5. FN/FP with old, score only, cut only, both.",
        decisions="Pairs, fixed, added with both always <= .5, any crossing, remaining.",
        support="Pairs, fixed, added by positive/negative bits 00,01,10,11. Shared uses MI+ STTC-.",
        endpoints="Counts gaining and losing per side. First on ties. Remove union of two extrema.",
        tiny="AC, ALsame, AJ <= .5 at both ends and ALsame positive <= .05. Norm restricts negatives.",
        queue="J to K HYP misses without STTC by hit bits. Costs as HYP positives or STTC negatives."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ap_threshold", audit())
