"""Where did the earlier AL-only inversions go? Fixed grouped-fit pairs, no fitting."""
from collections import Counter

import numpy as np

from . import clock, observe, scatter, warp
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS

MODELS = ("ALsame", "AC", "AK", "AL", *clock.NAMES)


def _audit(scores, pos, neg):
    """Split a tie into the same two ordered layers for every path."""
    if (not pos.any() or not neg.any() or (pos & neg).any() or not np.isfinite(scores).all()
            or scores.shape != (len(MODELS), len(pos))):
        raise ValueError("Invalid AM history pool")
    rows = {k: Counter() for k in clock.NAMES}
    for op in (np.less, np.less_equal):
        loss = op(scores[:, pos, None], scores[:, None, neg])
        same, ac, ak, al = loss[:4]
        if not np.array_equal(al, loss[MODELS.index("AMbase")]) or not np.array_equal(
                ac, loss[MODELS.index("AMoff")]):
            raise ValueError("Reference ranking not reproduced")
        fresh = (same == ac) & (same == ak) & (al != same)
        for name, err in zip(clock.NAMES, loss[4:], strict=True):
            for key, mask in dict(old_fixed=fresh & ~al, old_added=fresh & al,
                                  lost=fresh & ~al & err, recovered=fresh & al & ~err,
                                  fixed=al & ~err, added=~al & err, shared=al & err).items():
                rows[name][key] += int(mask.sum()) / 2
    return dict(positive=int(pos.sum()), negative=int(neg.sum()), arms=rows)


def audit():
    refs = {**scatter.locked(), **warp.locked(), **clock.locked()}
    labels, fold = observe.index()
    out = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        norm, mi, sttc, cd, hyp = y.T
        raw, _ = _load(MODELS, i, y.shape, refs)
        p, n = hyp & ~sttc & ~mi & cd, ~hyp & ~sttc
        out.append(dict(all=_audit(raw[:, :, 4], p, n),
                        norm=_audit(raw[:, :, 4], p, n & norm & (y.sum(1) == 1))))
    result = dict(folds=out, definition="AL vs same reversals where AC and AK agree with same. "
                  "Lost and recovered restrict to those reversals. Fixed, added and shared "
                  "compare AL to each new arm across the entire pool. Half ties. Fit only.")
    check_public(result, _read("clock_cases"))
    return result


def check_public(data, cases):
    if len(data["folds"]) != 5:
        raise ValueError("Incomplete history")
    for i, part in enumerate(data["folds"]):
        ref = cases["hyp_no_sttc_by_positive"]["01"]["folds"][i]
        for key, row in part.items():
            if (key not in ("all", "norm") or row["positive"] != ref["positive"]
                    or set(row["arms"]) != set(clock.NAMES)
                    or not 0 < row["negative"] <= ref["negative"]):
                raise ValueError("Changed AM history support")
            for name, a in row["arms"].items():
                if (min(a.values()) < 0 or a["lost"] > a["old_fixed"] or a["recovered"] > a["old_added"]
                        or a["lost"] > a["added"] or a["recovered"] > a["fixed"]
                        or (name == "AMbase" and (a["added"] or a["fixed"]))
                        or (name == "AMoff" and (a["lost"] != a["old_fixed"]
                                                 or a["recovered"] != a["old_added"]))):
                    raise ValueError("Inconsistent reversal accounting")
                if key == "all" and (row["negative"] != ref["negative"] or
                        a["old_fixed"]-a["old_added"] != (-4, -20, -6, -43, -4)[i]):
                    raise ValueError("AL historical population changed")
    if sum(p["norm"]["arms"]["AM"]["old_fixed"]-p["norm"]["arms"]["AM"]["old_added"]
           for p in data["folds"]) != -49:
        raise ValueError("AL single-NORM reference changed")


if __name__ == "__main__":
    publish("clock_history", audit())
