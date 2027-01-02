"""Grouped-fit AQ ranks, cut changes, historical misses and first-fold control gaps."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import allocation, innovation, observe, passage, passage_design, steady
from .af_threshold import _arm
from .ag_threshold import HYP, STTC
from .al_threshold import _pools
from .am_threshold import _counts, _strict
from .an_threshold import H, S, _net
from .ao_threshold import BITS, _decisions, _incident
from .ao_wave import _groups
from .c_cube import publish
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

BASE = "AQbase"
STEPS = dict(full=(BASE, "AQ"), ao=("AO", "AQ"), ap=("AP", "AQ"),
             drop_q=("AQ", "AQr"), drop_r=("AQ", "AQq"),
             shift=("AQshift", "AQ"), flat=("AQflat", "AQ"))
HITS = (BASE, "AO", "AP", "AQ", "AQr", "AQq")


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
            cell = cells[f"{code:06b}"] = dict(n=int(p.sum()))
            for name, col, x, z in (("same", HYP, p, ~s & ~h), ("other", HYP, p, s & ~h),
                                    ("negative", STTC, s & mi, mi & p)):
                cell[name] = {tag: _counts(_net(raw, a, b, col, x, z))
                              for tag, (a, b) in STEPS.items()}
            cell["fn"] = {t: [v[0] for v in _strict(h[p], raw[a][p, HYP], raw[b][p, HYP],
                                                    cuts[a][HYP], cuts[b][HYP])]
                          for t, (a, b) in STEPS.items()}
    return out


def _panel(raw, prob, cuts, col, p, n, beats, shared, norm):
    take = p | n
    out = dict(corners={t: _strict(p[take], raw[a][take, col], raw[b][take, col],
                                   cuts[a][col], cuts[b][col]) for t, (a, b) in STEPS.items()})
    enough = beats >= 5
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
                if tag == "all":
                    row["short"] = _counts(d[(beats[x] > 0) & ~enough[x]])
                    row["none"] = _counts(d[beats[x] == 0])
            else:
                r[t] = _counts(d)
                r.setdefault("both", {})[t] = _counts(d[np.ix_(enough[x], enough[z])])
    return out


def _control(raw, y, other, col):
    """All positives vs all negatives. No subgroup restriction on either endpoint."""
    truth, label = y[:, col], y[:, STTC if col == HYP else 1]
    d = _net(raw, other, "AQ", col, truth, ~truth)
    row = _incident(d, label[truth], label[~truth], truth[truth], ~truth[~truth])
    del row["support"]
    for k in ("best", "worst"):
        del row[k]["support"]
    row["pairs"] = d.size
    row["delta"] = float(d.sum()/(2*d.size))
    return row


def _check(entry, i, cases, hist, prior):
    for name, panel in entry["groups"].items():
        prev = prior["groups"][name]
        for pool in ("all", "both", "norm", "tiny", "tiny_norm"):
            if pool not in panel:
                continue
            a, b = panel[pool], prev[pool]
            if any(a[k] != b[k] for k in ("positive", "negative", "pairs")):
                raise ValueError("Endpoint pool drift")
            def net(row):
                u, v = row["counts"] if isinstance(row, dict) else row
                return u-v
            if net(a["full"]) != net(b["full"])+net(a["ap"]):
                raise ValueError("AP to AQ net ranks disagree")
        if name in (H, S):
            arms = cases["groups"][name]["folds"][i]["arms"]
            for tag in ("full", "drop_q", "drop_r", "shift", "flat"):
                x, z = STEPS[tag]
                reverse = x not in arms[z]["vs"]
                r = arms[x]["vs"][z] if reverse else arms[z]["vs"][x]
                counts = [r["fixed"], r["introduced"]]
                if (panel["all"][tag]["counts"] != (counts[::-1] if reverse else counts)
                        or panel["corners"][tag][-1] != [arms[z]["fn"], arms[z]["fp"]]):
                    raise ValueError("AQ decision drift")
        if name in ("01", H):
            ref = hist["by_support" if name == "01" else "by_support_all"]
            for j, key in enumerate(BITS):
                cell = ref[key]["folds"][i]
                for t, label in (("full", "vs_al"), ("drop_r", "drop_r")):
                    v = cell[label]
                    if panel["all"][t]["support"][j] != [cell["pairs"], v["fixed"], v["added"]]:
                        raise ValueError("Support counts disagree")
    for k, cells in entry["queue"].items():
        ref = cases["tracked"]["folds"][i][k]
        if (sum(v["n"] for v in cells.values()) != ref["n"]
                or any(sum(v["n"] for m, v in cells.items() if m[j] == "1") != ref[name]["tp"]
                       for j, name in enumerate(HITS) if name.startswith("AQ"))):
            raise ValueError("Historical misses changed")


def audit():
    for module in (passage, allocation, innovation, steady):
        module.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    labels, fold = observe.index()
    count = passage_design.diagnostics(fold)[:, 0, 0, 0]
    cases, hist, prior = map(_read, ("passage_cases", "passage_history", "ap_threshold"))
    rows = []
    for i in FOLDS:
        names = (*HITS, "AQflat", "AQshift", "AC", "AJ", "ALsame", "J", "K")
        raw, prob, cuts = [dict(zip(names, part, strict=True))
                           for part in zip(*(_arm(k, i) for k in names), strict=True)]
        for k, key in (("AJsame", "ALsame"), ("AObase", BASE), ("APbase", BASE)):
            if any(not np.array_equal(a, r[key]) for a, r in zip(_arm(k, i), (raw, prob, cuts), strict=True)):
                raise ValueError("Baseline mismatch")
        y = labels[fold == i].astype(bool)
        norm, mi, s = y[:, :3].T
        single = norm & (y.sum(1) == 1)
        panels = {}
        for name, col, p, n in _groups(y):
            k = {"S": S, "H": H}.get(name, name[1:])
            panels[k] = _panel(raw, prob, cuts, col, p, n, count[fold == i], mi & ~s,
                               single if col == HYP else None)
        controls = {arm: {k: _control(raw, y, arm, col) for k, col in (("S", STTC), ("H", HYP))}
                    for arm in ("AQshift", "AQflat")}
        entry = dict(groups=panels, queue=_queue(y, raw, prob, cuts), controls=controls)
        _check(entry, i, cases, hist, prior["folds"][i])
        rows.append(entry)
    return dict(folds=rows, hits=HITS, steps=STEPS, definitions=dict(
        source="Grouped fit. Counts fixed, added, half loss on ties. Support bits positive then negative.",
        corners="Strict > .5. FN and FP with old, score only, cut only, both.",
        decisions="Pairs, fixed, added with both always <= .5, any crossing, rest.",
        shared="Group panels use MI+ STTC-. Control panels split STTC on MI, HYP on STTC at each end.",
        both="Both >=5 beats. Short and none restrict positive endpoints only.",
        tiny="AC, ALsame, AJ <= .5 on both ends, ALsame <= .05 on positives. Norm is single NORM.",
        queue="J/K HYP misses without STTC. Same/other negative STTC absent/present. Negative as MI+ STTC-.",
        endpoints="First extreme on each side. Remove union once."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aq_threshold", audit())
