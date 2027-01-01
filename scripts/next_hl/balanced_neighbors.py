"""Equal-size pool sensitivity of the fit-only, within-outer-fold neighbor audit."""

import json
from math import comb, fsum

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from .decide import prediction
from .metrics import _groups
from .neighbors import ARMS, MODELS, _representative, _scale
from .nested import t_matrix, verify_inputs
from .observe import index, training_indices
from .split import FOLDS, PRIVATE, PUBLIC


def probabilities(tp, tn):
    """Return P(TN closer), P(tie), P(TP closer) without replacement.

    The smaller pool stays whole. Compare the larger pool against its fixed
    minimum. Count subsets avoiding all closer items, then all closer or tied
    items. Subtract integer counts before dividing, even for rare outcomes.
    """
    tp, tn = np.asarray(tp), np.asarray(tn)
    if any(a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (a < 0).any()
           for a in (tp, tn)):
        raise ValueError("Expected two nonempty finite distance vectors")
    small, large = (tp, tn) if len(tp) <= len(tn) else (tn, tp)
    d, k = small.min(), len(small)
    total = comb(len(large), k)
    no_closer = comb(np.count_nonzero(large >= d), k)
    farther = comb(np.count_nonzero(large > d), k)
    result = ((total - no_closer) / total, (no_closer - farther) / total, farther / total)
    return result if len(tp) <= len(tn) else result[::-1]


def _rms(pool, anchor, scale):
    delta = pool - anchor
    delta /= scale
    np.square(delta, out=delta)
    return np.sqrt(delta.mean(axis=1))


def _group(y, ids, x, scale, prob, group, previous):
    target, mask = _groups(y.astype(bool))[group]
    c = SUPERCLASS_NAMES.index(target)
    truth, base = y[:, c].astype(bool), prob["T"][:, c]
    missed = mask & truth & np.logical_and.reduce([prob[k][:, c] <= .5 for k in MODELS])
    anchor = _representative(missed, base)
    tp = np.flatnonzero(mask & truth & (base > .5))
    tn = np.flatnonzero(mask & ~truth & (base <= .5))
    keep = scale > 0
    if anchor is None or not len(tp) or not len(tn) or not keep.any():
        raise ValueError("Missing a required anchor, pool or active T column")
    if (ids[anchor] != previous["fn"]["fit_index"] or missed.sum() != previous["shared_fn"]
            or keep.sum() != previous["active_columns"] or len(tp) != previous["t_tp"]
            or len(tn) != previous["t_tn"]):
        raise ValueError("Original anchor or pool changed")

    # Same ordering of operations and retained columns as neighbors._nearest.
    pos, neg, std = x[tp][:, keep], x[tn][:, keep], scale[keep]
    rows = []
    for i in np.flatnonzero(missed):
        point = x[i, keep]
        dp, dn = _rms(pos, point, std), _rms(neg, point, std)
        if i == anchor:
            for role, pool, distances in (("tp", tp, dp), ("tn", tn, dn)):
                j = distances.argmin()
                old = previous[role]
                if ids[pool[j]] != old["fit_index"] or distances[j] != old["distance"]:
                    raise ValueError("Original nearest neighbor changed")
        rows.append((i == anchor, dn.min() < dp.min(), dn.min() == dp.min(), *probabilities(dp, dn)))
    return rows


def _summary(rows):
    if len(rows) < 2:
        raise ValueError("An aggregate must cover at least two events")
    _, closer, ties, neg, equal, pos = zip(*rows, strict=True)
    return dict(events=len(rows), full_closer_tn=int(sum(closer)), full_ties=int(sum(ties)),
                balanced_expected_closer_tn=fsum(neg), balanced_p_closer_tn=fsum(neg) / len(rows),
                balanced_p_tie=fsum(equal) / len(rows), balanced_p_closer_tp=fsum(pos) / len(rows))


def _both(rows):
    return dict(original_anchors=_summary([row for row in rows if row[0]]), all_shared_fn=_summary(rows))


def _locked_probabilities(outer, records):
    result = {}
    for name in MODELS:
        row = records[name][outer]
        _, result[name], saved = prediction(name, outer)
        if row["fold"] != outer or row["probabilities_sha256"] != saved["probabilities_sha256"]:
            raise ValueError(f"Outer probabilities changed for {name}")
    return result


def analyze():
    verify_inputs()
    y, fold = index()
    previous = json.loads((PRIVATE / "neighbors.json").read_bytes())
    records = {}
    for stage in ("first", "second"):
        records.update(json.loads((PUBLIC / f"grouped_{stage}.json").read_bytes())["folds"])
    events = {g: [] for g in ARMS}
    folds = {g: [] for g in ARMS}
    for outer, old in zip(FOLDS, previous, strict=True):
        if old["outer"] != outer:
            raise ValueError("Original fold order changed")
        prob = _locked_probabilities(outer, records)
        ids = np.flatnonzero(fold == outer)
        matrix = t_matrix((outer,), fold)
        if matrix.shape != (len(y), 1895) or not np.isfinite(matrix).all():
            raise ValueError("Invalid outer T matrix")
        scale = _scale(matrix[training_indices(fold, (outer,))])
        x = matrix[ids]
        del matrix
        for g in ARMS:
            prior = old["groups"][g]
            rows = _group(y[ids], ids, x, scale, prob, g, prior)
            events[g].extend(rows)
            folds[g].append(dict(fold=outer, t_tp=prior["t_tp"], t_tn=prior["t_tn"],
                                 draw_each=min(prior["t_tp"], prior["t_tn"]), **_summary(rows)))
    return {
        "models": list(MODELS),
        "selection": "Fit only. All models p <= 0.5 on a true positive. Original anchors reuse "
                     "the median T margin in each group and fold, checked against neighbors.json.",
        "distance": "T-correct positives and negatives in the same group and outer fold. RMS over "
                    "T columns divided by outer training population std, excluding constants.",
        "sampling": "Uniform subsets without replacement, min(TP, TN) from each pool per fold. "
                    "Exact combination counts. Strictly closer excludes equal RMS distances.",
        "aggregation": "Each group-label miss has equal weight. Records can occur in multiple groups. "
                       "Fold rows cover all shared misses. No individual matched rows are published.",
        "overall": _both([row for rows in events.values() for row in rows]),
        "groups": {g: dict(**_both(events[g]), folds=folds[g]) for g in ARMS},
    }


def main():
    with threadpool_limits(1):
        report = analyze()
    path = PUBLIC / "balanced_neighbors.json"
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError("Refusing to overwrite a different neighbor audit")
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
