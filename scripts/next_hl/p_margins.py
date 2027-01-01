"""Decompose saved grouped-fit K → P raw scores and within-fold pair rankings."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, k_cases, observe, occupancy, occupancy_fit
from .c_cube import publish
from .energy_paths import paths
from .k_voltage import LIMIT
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC
from .trajectory_pairs import _sum_counts

CELLS = ("MI_only", "only_vs_NORM", "other_vs_abnormal", "other_vs_NORM")
GUARDS = ("STTC_MI", "HYP_no_STTC")
TERMS = ("Q", "S", "refit")
SETS = ("fixed", "introduced", "shared", "near_K")
FIELDS = ("K", "P", "change", *TERMS)
ATOL = 2e-10


def _masks(y):
    """Stratify the two sides independently. NORM never overrides a positive MI."""
    norm, mi, sttc, cd, hyp = y.T
    other = sttc | cd | hyp
    groups = _groups(y)
    out = {"MI": ("MI", np.ones(len(y), bool))}
    for key, (pos, neg) in zip(CELLS, ((~other, ~norm), (~other, norm),
                                       (other, ~norm), (other, norm)), strict=True):
        out[key] = ("MI", np.where(mi, pos, neg))
    if not np.array_equal(out["MI_only"][1], groups["MI_only"][1]):
        raise ValueError("Four cells no longer reproduce the registered MI group")
    out.update({k: groups[k] for k in GUARDS})
    return out


def _terms(old, code, k, p, split):
    """Use training-centered columns, with P ordered [T, Q, S, Irel]."""
    if code.shape != (len(old), 408) or len(k) != old.shape[1] or len(p) != len(k) + 408:
        raise ValueError("Unexpected P column layout")
    q, s = np.split(p[split:split + 408], [24])
    diff = np.vstack((p[:split], p[split + 408:])) - k
    return np.stack((code[:, :24] @ q, code[:, 24:] @ s, old @ diff), axis=-1)


def _replay(i, y, fold, z, locks):
    """Check both published endpoints and reconstruct the intercept via the fit mean."""
    train = observe.training_indices(fold, (i,))
    valid = fold == i
    t, codes = occupancy_fit._features((i,), fold)
    code = codes["P"]
    del codes
    x, extra = t[valid], z[valid]
    k = k_cases._read("K", i, x, extra, locks["K"][i])
    p = k_cases._read("P", i, np.column_stack((x, code[valid])), extra, locks["P"][i])
    mask, _ = constraint.specification("K")
    if any(a["coef"][-len(mask):][~mask].any() for a in (k, p)):
        raise ValueError("Forbidden repolarization coefficient")
    old = np.column_stack((x - t[train].mean(0), extra - z[train].mean(0)))
    terms = _terms(old, code[valid] - code[train].mean(0), k["coef"], p["coef"], x.shape[1])
    ref = y[train].mean(0) + old @ k["coef"]
    err = max(float(np.abs(ref - k["scores"]).max()),
              float(np.abs(ref + terms.sum(2) - p["scores"]).max()))
    if not err <= ATOL:
        raise ValueError("Failed training-centered score reconstruction")
    return k, p, terms, err


def _pairs(truth, raw, terms):
    """Use stored raw scores for endpoint ties and every K proximity decision."""
    endpoints, effects = paths(truth, *raw, terms.T)
    matrix = np.column_stack((raw.T, raw[1] - raw[0], terms))
    pos, neg = matrix[truth], matrix[~truth]
    row = dict(pairs=len(pos) * len(neg), loss=np.zeros(2), near_net=0.,
               mass=np.zeros(len(SETS)), sums=np.zeros((len(SETS), len(FIELDS))))
    for start, cost in _loss_blocks(truth, raw):
        row["loss"] += cost.sum((1, 2)) / 2
        delta = cost[0] - cost[1]
        near = np.abs(pos[start:start + len(delta), 0, None] - neg[None, :, 0]) <= LIMIT
        row["near_net"] += float(delta[near].sum() / 2)
        for j, weights in enumerate((delta, -delta, np.minimum(*cost), 2 * near)):
            a, b = np.nonzero(weights > 0)
            w = weights[a, b] / 2
            row["mass"][j] += w.sum()
            row["sums"][j] += w @ (pos[start + a] - neg[b])
    fixed, introduced, shared, _ = row["mass"]
    if not np.array_equal(row["loss"], [fixed + shared, introduced + shared]):
        raise ValueError("Broken pair accounting")
    np.testing.assert_allclose(endpoints, 1 - row["loss"] / row["pairs"], atol=1e-14, rtol=0)
    return row, effects


def _check_mi(groups):
    """Each path and every weighted margin sum must exhaust the all-MI pair space."""
    total, effects = groups["MI"]
    cells = [groups[key][0] for key in CELLS]
    counted = _sum_counts(cells)
    for key in ("pairs", "loss", "near_net", "mass"):
        np.testing.assert_array_equal(total[key], counted[key])
    np.testing.assert_allclose(total["sums"], counted["sums"], atol=1e-9, rtol=1e-12)
    weighted = sum(groups[key][1] * groups[key][0]["pairs"] for key in CELLS)
    np.testing.assert_allclose(effects, weighted / total["pairs"], atol=1e-14, rtol=0)


def _hyp(k, p, terms, labels):
    """Track raw-score and cut changes for positives with HYP but no STTC."""
    j = CLASSES.index("HYP")
    keep = labels[:, j] & _groups(labels)["HYP_no_STTC"][1]
    raw = np.stack([a["scores"][keep, j] for a in (k, p)])
    cuts = np.array([a["cut"][j] for a in (k, p)])
    before, after = raw > cuts[:, None]
    cases = {"recovered": ~before & after, "new_miss": before & ~after,
             "shared_miss": ~before & ~after}
    values = np.column_stack((terms[keep, j], raw[1] - raw[0], np.full(keep.sum(), cuts[1] - cuts[0])))
    return dict(fn=(~np.stack([before, after])).sum(1),
                crossed_fn=(raw[[1, 0]] <= cuts[:, None]).sum(1),
                states={s: dict(n=int(m.sum()), sums=values[m].sum(0)) for s, m in cases.items()})


def _fold(i, y, fold, z, locks, paired):
    k, p, terms, err = _replay(i, y, fold, z, locks)
    labels = y[fold == i].astype(bool)
    groups = {}
    for key, (target, keep) in _masks(labels).items():
        j = CLASSES.index(target)
        truth = labels[keep, j]
        raw = np.stack([a["scores"][keep, j] for a in (k, p)])
        row, effects = groups[key] = _pairs(truth, raw, terms[keep, j])
        if key in paired or key == "MI":
            section = "classes" if key == "MI" else "groups"
            for a, arm in enumerate(("K", "P")):
                ref = locks[arm][i][section][key]
                if (ref["positive"], ref["pairs"], ref["loss"]) != (
                        truth.sum(), row["pairs"], row["loss"][a]):
                    raise ValueError("Ranking no longer matches publication")
            if key in paired:
                ref = paired[key]["folds"][i]["arms"]["P"]["vs"]["K"]
                np.testing.assert_array_equal(row["mass"][:2], [ref["fixed"], ref["introduced"]])
    _check_mi(groups)
    hyp = _hyp(k, p, terms, labels)
    expected = [locks[a][i]["groups"]["HYP_no_STTC"]["fn"] for a in ("K", "P")]
    np.testing.assert_array_equal(hyp["fn"], expected)
    return groups, hyp, err


def _margins(row):
    result = {}
    for key, n, sums in zip(SETS, row["mass"], row["sums"], strict=True):
        mean = None
        if n:
            v = sums / n
            np.testing.assert_allclose([v[1] - v[0], v[3:].sum()], v[2], rtol=0, atol=2 * ATOL)
            mean = v.round(10).tolist()
        result[key] = dict(mass=float(n), mean=mean)
    return result


def _summary(folds, key):
    rows, paths_by_fold = zip(*(f[key] for f in folds), strict=True)
    paths_by_fold = np.stack(paths_by_fold)
    denominators = [f["MI" if key in CELLS else key][0]["pairs"] for f in folds]
    weights = np.array([r["pairs"] / d for r, d in zip(rows, denominators, strict=True)])
    means = paths_by_fold.mean(1)
    orders = paths_by_fold.mean(0)
    return dict(folds=[dict(pairs=r["pairs"], denominator=d, near_net=r["near_net"],
                            margins=_margins(r), terms=v.tolist())
                       for r, d, v in zip(rows, denominators, means, strict=True)],
                margins=_margins(_sum_counts(rows)), terms=means.mean(0).tolist(),
                contribution=(weights @ means / len(rows)).tolist(),
                order_min=orders.min(0).tolist(), order_max=orders.max(0).tolist())


def analyze():
    z = constraint.audited_inputs(False)
    locks = {"K": constraint.published()["folds"]["K"], "P": occupancy.locked()["P"]}
    paired = json.loads((PUBLIC / "occupancy_pairs.json").read_bytes())["groups"]
    y, fold = observe.index()
    groups, hyp, errors = zip(*[_fold(i, y, fold, z, locks, paired) for i in FOLDS], strict=True)
    total = _sum_counts(hyp)
    fn = total["fn"].tolist()
    score_only, cut_only = total["crossed_fn"].tolist()
    effect = (score_only - fn[0] + fn[1] - cut_only) / 2
    states = {k: dict(n=v["n"], mean=(v["sums"] / v["n"]).round(10).tolist() if v["n"] else None)
              for k, v in total["states"].items()}
    norm, mi, sttc, cd, h = y.astype(bool).T
    return dict(split="fit", records=len(y), folds=list(FOLDS), max_abs_replay_error=max(errors),
                NORM_with_MI=int((norm & mi).sum()), NORM_without_MI_with_other=int(
                    (norm & ~mi & (sttc | cd | h)).sum()), terms=list(TERMS), near_limit=LIMIT,
                fields=list(FIELDS), groups={k: _summary(groups, k) for k in groups[0]},
                HYP_no_STTC=dict(fn=fn, score_only=score_only, cut_only=cut_only,
                                 score_effect=effect, cut_effect=fn[1] - fn[0] - effect,
                                 fields=[*TERMS, "change", "cut_change"], states=states),
                definitions=dict(
                    masks="MI positives split on any STTC/CD/HYP, negatives on NORM including mixed "
                          "labels. MI_only compares unaccompanied positives to non-NORM negatives.",
                    margins="Within-fold positive minus negative. Fixed, introduced and shared use "
                            "decrease, increase and minimum K/P loss with half ties. near_K uses all "
                            "absolute K gaps <= near_limit. Means pool pairs in fields order.",
                    terms="Training-centered Q and S at P weights plus old-column coefficient changes. "
                          "AUROC gains average six orders and folds equally. Order bounds apply after "
                          "fold averaging. Contribution scales cells by pairs/denominator in each fold.",
                    hyp="Positive records only. FN in K/P order at strict probability > 0.5. Changes "
                        "are P minus K. FN effects average both orders of replacing scores and cuts."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("p_margins", analyze())
