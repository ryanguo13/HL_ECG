"""Track AP on AL's earlier HYP reversals and by beat support at both endpoints."""
from collections import Counter
from fractions import Fraction

import numpy as np

from . import allocation, observe, scatter, warp
from .alignment_overlap import _project
from .allocation_cases import MODELS as CASE_MODELS
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS

MODELS = ("ALsame", "AC", "AK", "AL", *allocation.NAMES)
FIELDS = {"old_fixed", "old_added", "lost", "recovered", "fixed", "added", "shared"}
SUPPORT = ("00", "01", "10", "11")
POOLS = {"by_support": ("01",), "by_support_other": ("00", "10", "11"),
         "by_support_all": ("00", "01", "10", "11")}
SCORES = ("AL", "AP", "APq")
STEPS = ("vs_al", "drop_r")


def _validate(scores, pos, neg):
    if (pos.ndim != 1 or neg.shape != pos.shape or pos.dtype != bool or neg.dtype != bool
            or not pos.any() or not neg.any() or (pos & neg).any() or not np.isfinite(scores).all()
            or scores.shape != (len(MODELS), len(pos))):
        raise ValueError("Invalid AP history pool")


def _audit(scores, pos, neg):
    """Split a tie into the same two ordered layers for every path."""
    _validate(scores, pos, neg)
    rows = {k: Counter() for k in allocation.NAMES}
    for op in (np.less, np.less_equal):
        loss = op(scores[:, pos, None], scores[:, None, neg])
        same, ac, ak, al = loss[:4]
        if not np.array_equal(al, loss[MODELS.index("APbase")]) or not np.array_equal(
                ac, loss[MODELS.index("APoff")]):
            raise ValueError("Reference ranking not reproduced")
        fresh = (same == ac) & (same == ak) & (al != same)
        for name, err in zip(allocation.NAMES, loss[4:], strict=True):
            for key, mask in dict(old_fixed=fresh & ~al, old_added=fresh & al,
                                  lost=fresh & ~al & err, recovered=fresh & al & ~err,
                                  fixed=al & ~err, added=~al & err, shared=al & err).items():
                rows[name][key] += int(mask.sum()) / 2
    return dict(positive=int(pos.sum()), negative=int(neg.sum()), arms=rows)


def _support_row(positive, negative, rank2):
    """Eight half-pair bins in AL, AP, APq error-bit order, high bit first."""
    h = np.asarray(rank2)
    if (any(type(n) is not int or n < 0 for n in (positive, negative))
            or h.shape != (8,) or h.dtype.kind != "i" or h.min() < 0
            or sum(map(int, h)) != 2 * positive * negative):
        raise ValueError("Invalid AP support histogram")

    def changes(before, after):
        a, b = (np.arange(8) & bit != 0 for bit in (before, after))
        fixed, added, shared = (int(h[mask].sum()) / 2 for mask in (a & ~b, ~a & b, a & b))
        return dict(fixed=fixed, added=added, shared=shared, net=fixed-added)

    return dict(positive=positive, negative=negative, pairs=positive*negative,
                rank2=h.tolist(), vs_al=changes(4, 2), drop_r=changes(2, 1))


def _support(scores, pos, neg, beats):
    """Compute joint counts directly, even for a cell with an empty side."""
    _validate(scores, pos, neg)
    if (beats.shape != pos.shape or not np.isfinite(beats).all() or (beats < 0).any()
            or (beats % 1).any()):
        raise ValueError("Invalid AP beat counts")
    enough = beats >= 5
    x = scores[[MODELS.index(k) for k in SCORES]]
    side = 2 * enough[pos, None] + enough[None, neg]
    hist = np.zeros(32, dtype=np.int64)
    for compare in (np.less, np.less_equal):
        al, ap, q = compare(x[:, pos, None], x[:, None, neg])
        codes = 8 * side + 4 * al + 2 * ap + q
        hist += np.bincount(codes.ravel(), minlength=32)
    return {key: _support_row(int((enough[pos] == (key[0] == "1")).sum()),
                              int((enough[neg] == (key[1] == "1")).sum()), h)
            for key, h in zip(SUPPORT, hist.reshape(4, 8), strict=True)}


def _support_summary(rows):
    """Use the actual pair count of each fold, including in the sensitivity panel."""
    if len(rows) != len(FOLDS):
        raise ValueError("Incomplete AP support folds")
    total = {k: sum(r[k] for r in rows) for k in ("positive", "negative", "pairs")}
    for step in STEPS:
        total[step] = {k: sum(r[step][k] for r in rows) for k in ("fixed", "added", "shared", "net")}
    rates, deltas = dict.fromkeys(SCORES), dict.fromkeys(STEPS)
    if all(r["pairs"] for r in rows):
        # Keep the small paired differences exact until the final conversion.
        for name, bit in zip(SCORES, (4, 2, 1), strict=True):
            rates[name] = sum(Fraction(sum(v for j, v in enumerate(r["rank2"]) if j & bit),
                                       2 * r["pairs"]) for r in rows) / len(rows)
        deltas = {step: float(rates[a] - rates[b])
                  for step, a, b in zip(STEPS, SCORES[:-1], SCORES[1:], strict=True)}
        rates = {k: float(v) for k, v in rates.items()}
    return dict(folds=rows, total=total, mean_rate=rates, mean_delta=deltas)


def _check_support(data, cases):
    """Project the three eight-bin tables back onto the registered same-pair ledgers."""
    strata = cases["hyp_no_sttc_by_positive"]
    for pool, keys in POOLS.items():
        panels = data.get(pool, {})
        if set(panels) != set(SUPPORT):
            raise ValueError("Missing AP support cells")
        for panel in panels.values():
            if panel != _support_summary([_support_row(r["positive"], r["negative"], r["rank2"])
                                          for r in panel["folds"]]):
                raise ValueError("Changed AP support summary")
        for i in FOLDS:
            rows = {k: panels[k]["folds"][i] for k in SUPPORT}
            refs = [strata[k]["folds"][i] for k in keys]
            if (any(rows[k + "0"]["positive"] != rows[k + "1"]["positive"]
                    or rows["0" + k]["negative"] != rows["1" + k]["negative"] for k in "01")
                    or sum(rows[k]["positive"] for k in ("00", "10")) != sum(r["positive"] for r in refs)
                    or any(rows["00"]["negative"] + rows["01"]["negative"] != r["negative"] for r in refs)):
                raise ValueError("AP support does not partition the HYP pool")
            if any(sum(r["vs_al"][k] for r in rows.values())
                   != sum(r["vs"]["APbase"][field] for r in refs)
                   for k, field in (("fixed", "fixed"), ("added", "introduced"), ("shared", "shared"))):
                raise ValueError("AP support rankings disagree with HYP strata")
    for i, part in enumerate(data["folds"]):
        for cell in SUPPORT:
            sub, other, full = (data[k][cell]["folds"][i] for k in POOLS)
            if (sub["positive"] + other["positive"] != full["positive"]
                    or not sub["negative"] == other["negative"] == full["negative"]
                    or not np.array_equal(np.add(sub["rank2"], other["rank2"]), full["rank2"])):
                raise ValueError("AP support subsets do not sum to the full pool")
        hist = np.sum([data["by_support_all"][k]["folds"][i]["rank2"] for k in SUPPORT], axis=0)
        pattern = cases["groups"]["HYP_no_STTC"]["patterns"][i]["rank2"]
        prior = _project(pattern, CASE_MODELS, ("APbase", "AP", "APq"))
        if hist.tolist() != [prior[f"{j:03b}"] for j in range(8)]:
            raise ValueError("AP support rankings disagree with all HYP pairs")
        hist = np.sum([data["by_support"][k]["folds"][i]["rank2"] for k in SUPPORT], axis=0)
        for name, bit in (("AP", 2), ("APq", 1)):
            al, arm = (np.arange(8) & b != 0 for b in (4, bit))
            for field, mask in (("fixed", al & ~arm), ("added", ~al & arm), ("shared", al & arm)):
                if int(hist[mask].sum()) / 2 != part["all"]["arms"][name][field]:
                    raise ValueError("AP support rankings disagree with history")


def audit():
    from . import allocation_design

    refs = {**scatter.locked(), **warp.locked(), **allocation.locked()}
    labels, fold = observe.index()
    beats = allocation_design.diagnostics(fold)[:, 0, 0, 0]
    out, support = [], {pool: [] for pool in POOLS}
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        norm, mi, sttc, cd, hyp = y.T
        raw, _ = _load(MODELS, i, y.shape, refs)
        p, n = hyp & ~sttc & ~mi & cd, ~hyp & ~sttc
        for pool, pos in (("by_support", p), ("by_support_other", hyp & ~sttc & ~p),
                          ("by_support_all", hyp & ~sttc)):
            support[pool].append(_support(raw[:, :, 4], pos, n, beats[fold == i]))
        out.append(dict(all=_audit(raw[:, :, 4], p, n),
                        norm=_audit(raw[:, :, 4], p, n & norm & (y.sum(1) == 1))))
    result = dict(folds=out,
                  **{pool: {k: _support_summary([s[k] for s in rows]) for k in SUPPORT}
                     for pool, rows in support.items()},
                  support_definition="Both endpoints lack STTC. by_support uses the 235 HYP positives "
                  "with CD but no MI. by_support_other uses the remaining three positive strata. "
                  "by_support_all combines both. Each uses the full same-fold negative pool. "
                  "Bits mean positive then negative endpoint has at least five usable beats. "
                  "rank2 counts half pairs in AL, AP, APq error-bit order, high bit first. "
                  "vs_al is AL to AP, drop_r is AP to refitted APq. Net is fixed minus added. "
                  "Totals add counts within folds. Endpoints recur across cells. mean_rate is the "
                  "equal-fold inversion rate, mean_delta its reduction. Both are null if any fold "
                  "has zero pairs. The 11 sensitivity does not affect the gate.",
                  definition="AL vs same reversals where AC and AK agree with same. "
                  "Lost and recovered restrict to those reversals. Fixed, added and shared "
                  "compare AL to each new arm across the entire pool. Half ties. Fit only.")
    check_public(result, _read("allocation_cases"))
    return result


def check_public(data, cases):
    if len(data["folds"]) != len(FOLDS) or any(set(row) != {"all", "norm"} for row in data["folds"]):
        raise ValueError("Incomplete history")
    for i, part in enumerate(data["folds"]):
        ref = cases["hyp_no_sttc_by_positive"]["01"]["folds"][i]
        for key, row in part.items():
            if (row["positive"] != ref["positive"]
                    or set(row["arms"]) != set(allocation.NAMES)
                    or not 0 < row["negative"] <= ref["negative"]):
                raise ValueError("Changed AP history support")
            prior = row["arms"]["APbase"]
            for name, a in row["arms"].items():
                if (set(a) != FIELDS or min(a.values()) < 0
                        or any(a[k] != prior[k] for k in ("old_fixed", "old_added"))
                        or a["fixed"] + a["shared"] != prior["shared"]):
                    raise ValueError("Inconsistent AP historical pair counts")
                if (a["lost"] > a["old_fixed"] or a["recovered"] > a["old_added"]
                        or a["lost"] > a["added"] or a["recovered"] > a["fixed"]
                        or (name == "APbase" and (a["added"] or a["fixed"]))
                        or (name == "APoff" and (a["lost"] != a["old_fixed"]
                                                 or a["recovered"] != a["old_added"]))):
                    raise ValueError("Inconsistent reversal accounting")
                if key == "all" and (row["negative"] != ref["negative"] or
                        a["old_fixed"]-a["old_added"] != (-4, -20, -6, -43, -4)[i]):
                    raise ValueError("AL historical population changed")
    if sum(p["norm"]["arms"]["AP"]["old_fixed"]-p["norm"]["arms"]["AP"]["old_added"]
           for p in data["folds"]) != -49:
        raise ValueError("AL single-NORM reference changed")
    _check_support(data, cases)


if __name__ == "__main__":
    publish("allocation_history", audit())
