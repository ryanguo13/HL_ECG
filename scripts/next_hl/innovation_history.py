"""Track AO on AL's earlier HYP reversals and by beat support at both endpoints."""
from collections import Counter

import numpy as np

from . import innovation, observe, scatter, warp
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS

MODELS = ("ALsame", "AC", "AK", "AL", *innovation.NAMES)
FIELDS = {"old_fixed", "old_added", "lost", "recovered", "fixed", "added", "shared"}
SUPPORT = ("00", "01", "10", "11")


def _validate(scores, pos, neg):
    if (pos.ndim != 1 or neg.shape != pos.shape or pos.dtype != bool or neg.dtype != bool
            or not pos.any() or not neg.any() or (pos & neg).any() or not np.isfinite(scores).all()
            or scores.shape != (len(MODELS), len(pos))):
        raise ValueError("Invalid AO history pool")


def _audit(scores, pos, neg):
    """Split a tie into the same two ordered layers for every path."""
    _validate(scores, pos, neg)
    rows = {k: Counter() for k in innovation.NAMES}
    for op in (np.less, np.less_equal):
        loss = op(scores[:, pos, None], scores[:, None, neg])
        same, ac, ak, al = loss[:4]
        if not np.array_equal(al, loss[MODELS.index("AObase")]) or not np.array_equal(
                ac, loss[MODELS.index("AOoff")]):
            raise ValueError("Reference ranking not reproduced")
        fresh = (same == ac) & (same == ak) & (al != same)
        for name, err in zip(innovation.NAMES, loss[4:], strict=True):
            for key, mask in dict(old_fixed=fresh & ~al, old_added=fresh & al,
                                  lost=fresh & ~al & err, recovered=fresh & al & ~err,
                                  fixed=al & ~err, added=~al & err, shared=al & err).items():
                rows[name][key] += int(mask.sum()) / 2
    return dict(positive=int(pos.sum()), negative=int(neg.sum()), arms=rows)


def _support_row(positive, negative, rank2):
    """Eight half-pair bins in AL, AO, AOq error-bit order, high bit first."""
    h = np.asarray(rank2)
    if (any(type(n) is not int or n < 0 for n in (positive, negative))
            or h.shape != (8,) or h.dtype.kind != "i" or h.min() < 0
            or sum(map(int, h)) != 2 * positive * negative):
        raise ValueError("Invalid AO support histogram")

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
        raise ValueError("Invalid AO beat counts")
    enough = beats >= 5
    x = scores[[MODELS.index(k) for k in ("AL", "AO", "AOq")]]
    side = 2 * enough[pos, None] + enough[None, neg]
    hist = np.zeros(32, dtype=np.int64)
    for compare in (np.less, np.less_equal):
        al, ao, q = compare(x[:, pos, None], x[:, None, neg])
        codes = 8 * side + 4 * al + 2 * ao + q
        hist += np.bincount(codes.ravel(), minlength=32)
    return {key: _support_row(int((enough[pos] == (key[0] == "1")).sum()),
                              int((enough[neg] == (key[1] == "1")).sum()), h)
            for key, h in zip(SUPPORT, hist.reshape(4, 8), strict=True)}


def _support_summary(rows):
    total = {k: sum(r[k] for r in rows) for k in ("positive", "negative", "pairs")}
    for step in ("vs_al", "drop_r"):
        total[step] = {k: sum(r[step][k] for r in rows) for k in ("fixed", "added", "shared", "net")}
    return dict(folds=rows, total=total)


def _check_support(data):
    panels = data.get("by_support", {})
    if set(panels) != set(SUPPORT):
        raise ValueError("Missing AO support cells")
    for panel in panels.values():
        rows = panel["folds"]
        if len(rows) != len(FOLDS) or panel != _support_summary([
                _support_row(r["positive"], r["negative"], r["rank2"]) for r in rows]):
            raise ValueError("Changed AO support summary")
    for i, part in enumerate(data["folds"]):
        ref = part["all"]
        rows = {k: panels[k]["folds"][i] for k in SUPPORT}
        if (any(rows[k + "0"]["positive"] != rows[k + "1"]["positive"]
                or rows["0" + k]["negative"] != rows["1" + k]["negative"] for k in "01")
                or sum(rows[k]["positive"] for k in ("00", "10")) != ref["positive"]
                or sum(rows[k]["negative"] for k in ("00", "01")) != ref["negative"]):
            raise ValueError("AO support does not partition the HYP pool")
        hist = np.sum([r["rank2"] for r in rows.values()], axis=0)
        for name, bit in (("AO", 2), ("AOq", 1)):
            al, arm = (np.arange(8) & b != 0 for b in (4, bit))
            for field, mask in (("fixed", al & ~arm), ("added", ~al & arm), ("shared", al & arm)):
                if int(hist[mask].sum()) / 2 != ref["arms"][name][field]:
                    raise ValueError("AO support rankings disagree with history")


def audit():
    from . import innovation_design

    refs = {**scatter.locked(), **warp.locked(), **innovation.locked()}
    labels, fold = observe.index()
    beats = innovation_design.diagnostics(fold)[:, 0, 0, 0]
    out, support = [], []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        norm, mi, sttc, cd, hyp = y.T
        raw, _ = _load(MODELS, i, y.shape, refs)
        p, n = hyp & ~sttc & ~mi & cd, ~hyp & ~sttc
        support.append(_support(raw[:, :, 4], p, n, beats[fold == i]))
        out.append(dict(all=_audit(raw[:, :, 4], p, n),
                        norm=_audit(raw[:, :, 4], p, n & norm & (y.sum(1) == 1))))
    result = dict(folds=out, by_support={k: _support_summary([s[k] for s in support]) for k in SUPPORT},
                  support_definition="HYP 235 pool with all same-fold HYP negatives without STTC. "
                  "Bits mean positive then negative endpoint has at least five usable beats. "
                  "rank2 counts half pairs in AL, AO, AOq error-bit order, high bit first. "
                  "vs_al is AL to AO, drop_r is AO to refitted AOq. Net is fixed minus added. "
                  "Each cell sums fold counts. Endpoints recur across cells.",
                  definition="AL vs same reversals where AC and AK agree with same. "
                  "Lost and recovered restrict to those reversals. Fixed, added and shared "
                  "compare AL to each new arm across the entire pool. Half ties. Fit only.")
    check_public(result, _read("innovation_cases"))
    return result


def check_public(data, cases):
    if len(data["folds"]) != len(FOLDS) or any(set(row) != {"all", "norm"} for row in data["folds"]):
        raise ValueError("Incomplete history")
    for i, part in enumerate(data["folds"]):
        ref = cases["hyp_no_sttc_by_positive"]["01"]["folds"][i]
        for key, row in part.items():
            if (row["positive"] != ref["positive"]
                    or set(row["arms"]) != set(innovation.NAMES)
                    or not 0 < row["negative"] <= ref["negative"]):
                raise ValueError("Changed AO history support")
            prior = row["arms"]["AObase"]
            for name, a in row["arms"].items():
                if (set(a) != FIELDS or min(a.values()) < 0
                        or any(a[k] != prior[k] for k in ("old_fixed", "old_added"))
                        or a["fixed"] + a["shared"] != prior["shared"]):
                    raise ValueError("Inconsistent AO historical pair counts")
                if (a["lost"] > a["old_fixed"] or a["recovered"] > a["old_added"]
                        or a["lost"] > a["added"] or a["recovered"] > a["fixed"]
                        or (name == "AObase" and (a["added"] or a["fixed"]))
                        or (name == "AOoff" and (a["lost"] != a["old_fixed"]
                                                 or a["recovered"] != a["old_added"]))):
                    raise ValueError("Inconsistent reversal accounting")
                if key == "all" and (row["negative"] != ref["negative"] or
                        a["old_fixed"]-a["old_added"] != (-4, -20, -6, -43, -4)[i]):
                    raise ValueError("AL historical population changed")
    if sum(p["norm"]["arms"]["AO"]["old_fixed"]-p["norm"]["arms"]["AO"]["old_added"]
           for p in data["folds"]) != -49:
        raise ValueError("AL single-NORM reference changed")
    _check_support(data)


if __name__ == "__main__":
    publish("innovation_history", audit())
