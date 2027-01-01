"""AJ held-out ranks, decision cuts and historical near-misses on grouped fit only."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from . import af_threshold as th, observe, steady
from .ag_threshold import CD, HYP, MI, STTC, _hist
from .ah_threshold import _distribution
from .ai_threshold import _loss
from .alignment_overlap import _project
from .c_cube import publish
from .k_cases import _corners
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

ARMS = ("AC", "AJsame", "AJ", "AJturn", "AJflat", "AJq", "AJr")
SPECIAL = "HYP_no_STTC_no_MI_CD"


def _rank(x, y, base, *, endpoints=True):
    """Compare the very same positive and negative rows. Loss units are half pairs."""
    old, new = _loss(x[base], y[base]), _loss(x[2], y[2])
    d = old - new
    own = old - _loss(x[2], y[base]) + _loss(x[base], y[2]) - new
    fixed, added = (float(np.maximum(a, 0).sum()/2) for a in (d, -d))
    row = dict(pairs=d.size, fixed=fixed, introduced=added, net=fixed-added,
               shared=float(np.minimum(old, new).sum()/2), positive_effect=float(own.sum()/4))
    if endpoints:
        row.update(positive=_distribution(d.sum(1)/2), negative=_distribution(d.sum(0)/2))
    return row


def _pool(raw, prob, j, pos, neg, base):
    # Eligibility never changes with the choice of baseline; controls do not select the pool.
    low = (prob[:3, :, j] <= .5).all(0)
    tiny = low & (prob[1, :, j] <= .05)
    x = raw[:3, :, j]
    return dict(all=_rank(x[:, pos], x[:, neg], base),
                tiny=_rank(x[:, pos & tiny], x[:, neg & low], base))


def _group(raw, prob, cuts, j, pos, neg, base, expected):
    take = pos | neg
    if np.any(pos & neg) or not pos.any() or not neg.any():
        raise ValueError("Invalid ranking support")
    detail = th._account(pos[take], raw[[base, 2]][:, take, j], cuts[[base, 2], j])
    row = _pool(raw, prob, j, pos, neg, base)
    diff = np.asarray(detail["fixed"]) - detail["introduced"]
    row.update(cuts=detail["cuts"], corners=detail["corners"],
               bands={k: v["net"][0] for k, v in th.summarize([detail]).items()},
               by_positive={state: dict(n=detail["positive"][state]["n"], net=float(d.sum()))
                            for state, d in zip(th.STATES, diff, strict=True)})
    for k in ("fixed", "introduced", "shared"):
        if np.sum(detail[k]) != row["all"][k]:
            raise ValueError("Decision cells do not recover paired loss")
    if expected:
        for name, slot in ((ARMS[base], "old"), ("AJ", "new")):
            if any(expected["arms"][name][k] != v for k, v in row["corners"][slot].items()):
                raise ValueError("Cut decisions differ from AJ release")
        check = _project(expected["rank2"], expected["models"], (ARMS[base], "AJ"))
        if (row["all"]["pairs"] != expected["pairs"] or
                any(check[bits]/2 != row["all"][k] for bits, k in
                    (("10", "fixed"), ("01", "introduced"), ("11", "shared")))):
            raise ValueError("Ranking differs from AJ release")
    return row


def _panels(labels, raw, prob, cuts, base, ref, i):
    mi, s, cd, h = labels[:, [MI, STTC, CD, HYP]].T
    groups, cells = {}, {}
    for name, j, truth, flag in (("HYP", HYP, h, s), ("STTC", STTC, s, mi)):
        panel = cells[name] = {}
        for a, b in product((0, 1), repeat=2):
            panel[f"{a}{b}"] = _pool(raw, prob, j, truth & (flag == a), ~truth & (flag == b), base)
    for name, j, pos, neg in (
            ("HYP", HYP, h, ~h), ("HYP_no_STTC", HYP, h & ~s, ~h & ~s),
            (SPECIAL, HYP, h & ~s & ~mi & cd, ~h & ~s),
            ("HYP_CD", HYP, h & cd, ~h & cd),
            ("STTC", STTC, s, ~s), ("STTC_MI", STTC, s & mi, ~s & mi)):
        expected = None
        if name in ref["groups"]:
            source = ref["groups"][name]
            expected = dict(**source["folds"][i], rank2=source["patterns"][i]["rank2"],
                            models=ref["models"])
        row = groups[name] = _group(raw, prob, cuts, j, pos, neg, base, expected)
        if name == SPECIAL:
            r = ref["hyp_no_sttc_by_positive"]["01"]["folds"][i]
            if row["all"]["pairs"] != r["pairs"] or any(
                    row["all"][k] != v for k, v in r["vs"][ARMS[base]].items()):
                raise ValueError("Changed fixed negative pool or CD stratum")
        if name in cells:
            for part in ("all", "tiny"):
                for key in ("pairs", "fixed", "introduced", "shared", "positive_effect"):
                    if row[part][key] != sum(v[part][key] for v in cells[name].values()):
                        raise ValueError("Crossed cells fail to reconstruct whole fold")
    return dict(groups=groups, cells=cells)


def _match(score, recovered, controls, labels=None):
    """Within one fold. Maximize coverage, then minimize total absolute starting gap."""
    if np.any(recovered & controls):
        raise ValueError("A record cannot match itself")
    left, right = map(np.flatnonzero, (recovered, controls))
    cost = np.abs(score[left, None] - score[right])
    allowed = np.ones(cost.shape, bool)
    if labels is not None:
        allowed = (labels[left, None] == labels[right]).all(-1)
    penalty = (len(left)+1) * (1 + cost.max(initial=0))
    a, b = linear_sum_assignment(np.where(allowed, cost, penalty))
    ok = allowed[a, b]
    u, v = left[a[ok]], right[b[ok]]
    if labels is None:
        # Resolve crossing ties between equally good assignments by score order.
        u, v = (ids[np.argsort(score[ids], kind="stable")] for ids in (u, v))
    return u, v, np.abs(score[u] - score[v])


def _cohorts(labels, raw, prob, j_hit, k_hit, ref, i):
    s, h = labels[:, [STTC, HYP]].T
    hit = prob[:, :, HYP] > .5
    ac, same, aj = hit[:3]
    eligible = h & ~s
    old = eligible & j_hit & ~k_hit
    back = eligible & ~j_hit & k_hit
    for k, mask in (("new_fn", old), ("recovered_fn", back)):
        released = _project(ref["tracked"]["patterns"][i][k], ref["models"], ARMS)
        if Counter(_hist(~hit, mask)) != released:
            raise ValueError("AJ historical identities changed")
    gain = old & ~same & aj
    pool = old & ~same & ~aj
    masks = dict(history43=old, retained=old & same & aj, extra=gain, still_missed=pool,
                 dropped=old & same & ~aj, history11=back, lost=eligible & same & ~aj)
    matches = {}
    for key, candidates, exact in (("historic", pool, False), ("historic_exact", pool, True),
                                   ("expanded_exact", eligible & ~ac & ~same & ~aj, True)):
        left, right, gap = _match(raw[1, :, HYP], gain, candidates, labels if exact else None)
        matched = masks[key] = np.zeros_like(eligible)
        matched[right] = True
        matches[key] = dict(n=len(left), gap=float(gap.sum()), max_gap=float(gap.max(initial=0)),
                            same_labels=int((labels[left] == labels[right]).all(1).sum()))
        if key == "historic_exact":
            anchors = masks["historic_exact_anchors"] = np.zeros_like(eligible)
            anchors[left] = True
    return masks, matches


def _proximity(sums, raw, cuts, masks):
    """Pool cut margins only after subtraction within each fold. Never publish row scores."""
    for key in ("extra", "still_missed", "historic", "expanded_exact",
                "historic_exact", "historic_exact_anchors"):
        take = masks[key]
        total = sums.setdefault(key, dict(n=0, margin=np.zeros(3), raw_change=np.zeros(2),
                                         cut_change=np.zeros(2), in_43=0, in_historic_match=0))
        x, c = raw[:3, take, HYP], cuts[:3, HYP]
        total["n"] += int(take.sum())
        total["in_43"] += int((take & masks["history43"]).sum())
        total["in_historic_match"] += int((take & masks["historic"]).sum())
        total["margin"] += (x - c[:, None]).sum(1)
        total["raw_change"] += (x[2] - x[:2]).sum(1)
        total["cut_change"] += (c[2] - c[:2]) * x.shape[1]


def _history(labels, raw, prob, cuts, masks, base):
    mi, s, cd, h = labels[:, [MI, STTC, CD, HYP]].T
    out = {}
    for key, take in masks.items():
        x = raw[:, take, HYP]
        corners = _corners(h[take], x[[base, 2]], cuts[[base, 2], HYP])
        out[key] = dict(
            n=int(take.sum()), cd=int(cd[take].sum()), mi=int(mi[take].sum()),
            hits=(prob[:, take, HYP] > .5).sum(1).tolist(),
            fn={k: v["fn"] for k, v in corners.items()},
            no_sttc=_rank(x, raw[:, ~h & ~s, HYP], base, endpoints=False),
            with_sttc=_rank(x, raw[:, ~h & s, HYP], base, endpoints=False),
            as_sttc_negative=_rank(raw[:, mi & s, STTC], raw[:, mi & take, STTC],
                                   base, endpoints=False))
    return out


def audit():
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    ref = _read("steady_cases")
    y, fold = observe.index()
    comparisons = {k: [] for k in ARMS[:2]}
    matches, proximity = {}, {}
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, prob, cuts = [np.stack(v) for v in zip(*(th._arm(k, i) for k in ARMS), strict=True)]
        jk = [th._arm(k, i)[1][:, HYP] > .5 for k in ("J", "K")]
        masks, diagnostics = _cohorts(labels, raw, prob, *jk, ref, i)
        _proximity(proximity, raw, cuts, masks)
        for key, d in diagnostics.items():
            total = matches.setdefault(key, dict(n=0, same_labels=0, gap=0., max_gap=0.))
            for k in ("n", "same_labels", "gap"):
                total[k] += d[k]
            total["max_gap"] = max(total["max_gap"], d["max_gap"])
        for base, name in enumerate(ARMS[:2]):
            part = _panels(labels, raw, prob, cuts, base, ref, i)
            part["history"] = _history(labels, raw, prob, cuts, masks, base)
            comparisons[name].append(part)
    for row in proximity.values():
        for k in ("margin", "raw_change", "cut_change"):
            row[k] = (row[k]/row["n"]).tolist() if row["n"] else None
    return dict(to="AJ", arms=list(ARMS), comparisons=comparisons, matches=matches,
                proximity=proximity, definitions=dict(
        units="Fit only. Each comparison lists five outer folds in order. Nets are fixes minus "
              "introductions, ties half. Divide by the target group's all.pairs within each fold "
              "before averaging contributions. Endpoint distributions summarize signed net repairs.",
        decisions="Strict probability > .5. Corners count errors. Effects average two substitution "
                  "orders. by_positive uses old and new detection bits. Bands compare these two heads.",
        cells="Positive then negative flag: STTC for HYP, MI for STTC. Tiny requires both endpoints "
              "at or below .5 under AC, AJsame, AJ and the positive at or below .05 under AJsame. "
              "Positive effect averages both raw-score substitution orders. Negative effect is the rest.",
        special="HYP_no_STTC_no_MI_CD restricts only positives by MI absent and CD present. "
                "All HYP negatives without STTC remain eligible.",
        history="43 new and 11 recovered J to K HYP misses without STTC. Retained, extra, still_missed, "
                "dropped use AJsame and AJ detections 11,01,00,10 within 43. Lost covers all eligible "
                "10. Hits in arms order. STTC opponent pairs require MI on both sides.",
        proximity="Average raw minus fold cut in AC, AJsame, AJ order. Average changes to AJ "
                  "from AC, AJsame. In-historic-match counts overlap with the score-only controls.",
        matches="Extra vs still_missed or all AC, AJsame, AJ misses without STTC (expanded). "
                "Exact uses every label. Within fold, no reuse, maximize count then minimize sum "
                "of absolute AJsame raw gaps. Gap is summed. No individual scores or identities."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aj_threshold", audit())
