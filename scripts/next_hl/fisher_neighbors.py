"""Conditional Fisher contrasts on published J/K fit errors. No fitting."""

from functools import lru_cache
import json

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from . import constraint, k_cases, neighbors, nested, observe
from .c_cube import publish
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC

GROUPS = ("HYP_no_STTC", "STTC_MI", "MI_only")
VIEWS = ("match", "first", "second")
ORDERS = (slice(583, 967), slice(967, 1351))
ARMS = ("J", "K")


@lru_cache(maxsize=128)
def _minimum(n, draw):
    """Distribution of first retained rank in a uniform subset, without replacement."""
    if not 1 <= draw <= n:
        raise ValueError("Invalid balanced draw")
    # P(rank r) = C(n-r-1, draw-1) / C(n, draw), counting from zero.
    w = np.zeros(n)
    w[0] = draw / n
    r = np.arange(n - draw)
    w[1:len(r) + 1] = w[0] * np.cumprod((n - r - draw) / (n - r - 1))
    w.flags.writeable = False
    return w


def _balanced(n, draw, excluded=None):
    """Marginalize over the opposite endpoint, which cannot be its own control.

    excluded[r] is the probability that TN rank r is the original paired negative.
    Remaining probability belongs to partners outside the stable TN pool.
    """
    w = _minimum(n, draw)
    if excluded is None:
        return w
    if (excluded.shape != (n,) or not np.isfinite(excluded).all()
            or excluded.min() < 0 or excluded.sum() > 1 + 1e-12):
        raise ValueError("Invalid exclusion mass")
    rest = _minimum(n - 1, draw)
    before = np.cumsum(excluded[:-1])
    after = np.cumsum(excluded[:0:-1])[::-1]
    mixed = max(0., 1 - excluded.sum()) * w
    mixed[1:] += before * rest
    mixed[:-1] += after * rest
    if abs(mixed.sum() - 1) > 1e-11:
        raise ValueError("Lost matched probability mass")
    return mixed


def _scaled(x, train, held):
    """Each block has unit mean training squared norm. Omit training constants."""
    sample = x[train]
    sd = neighbors._scale(sample)
    keep = sd > 0
    if not keep.any() or not np.isfinite(sd).all():
        raise ValueError("No usable training scale")
    v = (x[held][:, keep] - sample.mean(0)[keep]) / sd[keep]
    if not np.isfinite(v).all():
        raise ValueError("Invalid held-out geometry")
    return v / np.sqrt(keep.sum())


def _views(t, z, train, held):
    fixed = np.column_stack((t[:, :583], t[:, 1351:]))
    base = np.column_stack((_scaled(fixed, train, held), _scaled(z[:, :351], train, held)))
    return (base / np.sqrt(2), *(_scaled(t[:, col], train, held) for col in ORDERS))


def _gaps(delta, w):
    """Order-specific contributions in original raw score units, query minus other."""
    out = {}
    for arm, d in zip(ARMS, delta, strict=True):
        first, second, raw = d.T
        out.update({arm + "_" + key: value for key, value in
                    zip(("first", "second", "raw"), w @ d, strict=True)})
        if arm == "K":
            fisher = first + second
            other = raw - fisher
            out.update(first_alone=w @ ((first > 0) & (second <= 0)),
                       second_alone=w @ ((first <= 0) & (second > 0)),
                       fisher_only=w @ ((fisher > 0) & (other <= 0)),
                       other_only=w @ ((fisher <= 0) & (other > 0)))
    return out


def _distances(d):
    return dict(zip(VIEWS, d, strict=True))


def _match(i, distance, scores, tp, tn, partner=None):
    """Both arms correct. Remove the query and, for a shared pair, its negative."""
    tp = tp[tp != i]
    # In all audited groups TN remains the larger pool even after a deletion.
    if not len(tp) or len(tn) <= len(tp):
        raise ValueError("Expected stable TP and a strictly larger stable TN pool")
    p = tp[distance[tp, 0].argmin()]
    n = tn[np.argsort(distance[tn, 0], kind="stable")]
    excluded = None if partner is None else partner[n]
    w = _balanced(len(n), len(tp), excluded)
    dp, dn = distance[p], distance[n]
    yes, no = dp < dn, dp > dn
    result = dict(
        tp_rms=_distances(dp), tn_rms=_distances(w @ dn),
        uniform_tp_rms=_distances(distance[tp].mean(0)),
        uniform_tn_rms=_distances(_balanced(len(n), 1, excluded) @ dn),
        tp_closer=_distances(w @ (yes + .5 * (dp == dn))),
        turns_to_tp=dict(zip(VIEWS[1:], w @ (no[:, :1] & yes[:, 1:]), strict=True)),
        turns_to_tn=dict(zip(VIEWS[1:], w @ (yes[:, :1] & no[:, 1:]), strict=True)),
        tp_gap=_gaps(scores[:, [i]] - scores[:, [p]], np.ones(1)),
        tn_gap=_gaps(scores[:, [i]] - scores[:, n], w))
    if partner is not None:
        ids = np.flatnonzero(partner)
        result["paired_rms"] = _distances(partner[ids] @ distance[ids])
        result["paired_gap"] = _gaps(scores[:, [i]] - scores[:, ids], partner[ids])
    return result


def _summary(rows):
    mass, measures = zip(*rows, strict=True)
    total = sum(mass)
    out = dict(anchors=len(rows), mass=total)
    for name, columns in measures[0].items():
        values = np.array([list(m[name].values()) for m in measures])
        out[name] = dict(zip(columns, (np.asarray(mass) @ values / total).tolist(), strict=True))
    return out


def _queries(truth, raw, hit, views, scores, new_fn):
    """Keep pair weights separate from record weights. All rows are from one fold/group."""
    pos, neg = np.flatnonzero(truth), np.flatnonzero(~truth)
    tp = np.flatnonzero(truth & hit.all(0))
    tn = np.flatnonzero(~truth & ~hit.any(0))
    rows = dict(shared_pairs=[], shared_fn=[])
    if new_fn:
        rows["new_fn"] = []
    for start, loss in _loss_blocks(truth, raw):
        shared = loss.min(0) / 2
        ids = pos[start:start + len(shared)]
        distances = np.stack([cdist(v[ids], v) for v in views], axis=-1)
        for i, losses, d in zip(ids, shared, distances, strict=True):
            mass = float(losses.sum())
            if mass:
                partner = np.zeros(len(truth))
                partner[neg] = losses / mass
                rows["shared_pairs"].append((mass, _match(i, d, scores, tp, tn, partner)))
            if not hit[:, i].any():
                rows["shared_fn"].append((1, _match(i, d, scores, tp, tn)))
            if new_fn and hit[0, i] and not hit[1, i]:
                rows["new_fn"].append((1, _match(i, d, scores, tp, tn)))
    return rows, dict(tp=len(tp), tn=len(tn))


def _audit(summary, reference):
    gap = summary["paired_gap"]
    if summary["mass"] != reference["mass"]:
        raise ValueError("Shared inversion mass changed")
    for arm in ARMS:
        prior = reference[f"mean_{arm}_margin"]
        if not np.allclose([gap[arm + "_first"] + gap[arm + "_second"], gap[arm + "_raw"]],
                           [prior["Fisher"], prior["total"]], rtol=0., atol=1e-11):
            raise ValueError("Two Fisher orders or original pair margin failed to replay")


def analyze():
    z = constraint.audited_inputs(False)
    locks = constraint.published()["folds"]
    y, fold = observe.index()
    with observe.package() as package:
        names = package.inference.FEATURE_NAMES
        expected = tuple(f"fv.{order}.g{k:02d}.pc{j:02d}" for order in ("mean", "variance")
                         for k in range(24) for j in range(16))
        if len(names) != 1895 or tuple(names[583:1351]) != expected:
            raise ValueError("Fisher layout changed")
    reference = json.loads((PUBLIC / "k_attribution.json").read_bytes())["groups"]
    pooled = {g: {} for g in GROUPS}
    folds = []
    for outer in FOLDS:
        train = observe.training_indices(fold, (outer,))
        held = fold == outer
        t = nested.t_matrix((outer,), fold)
        views = _views(t, z, train, held)
        x = t[held]
        del t
        arms = [k_cases._read(a, outer, x, z[held], locks[a][outer]) for a in ARMS]
        scores = np.stack([np.stack([*(x[:, col] @ a["coef"][col] for col in ORDERS),
                                     a["scores"]], axis=-1) for a in arms])
        labels = y[held].astype(bool)
        groups = {}
        for g in GROUPS:
            target, mask = _groups(labels)[g]
            c = SUPERCLASS_NAMES.index(target)
            truth = labels[mask, c]
            hit = np.stack([a["prob"][mask, c] > .5 for a in arms])
            values = scores[:, mask, c, :]
            rows, pools = _queries(truth, values[:, :, 2], hit, [v[mask] for v in views],
                                   values, g == "HYP_no_STTC")
            groups[g] = dict(pools=pools)
            for key, items in rows.items():
                pooled[g].setdefault(key, []).extend(items)
                if key == "new_fn":
                    groups[g][key] = dict(anchors=len(items))
                    continue
                s = _summary(items)
                if key == "shared_pairs":
                    _audit(s, reference[g]["folds"][outer]["shared"])
                groups[g][key] = {k: s[k] for k in ("anchors", "mass", "tp_closer")}
        folds.append(dict(outer=outer, groups=groups))
    totals = {g: {k: _summary(items) for k, items in rows.items()} for g, rows in pooled.items()}
    return dict(
        definitions=dict(
            scope="Held-out fit records only. J and K published heads. Groups and controls may overlap. "
                  "No refit, new prediction, cross-fold comparison of coordinates, or causal claim.",
            anchors="shared_pairs weights each positive by its shared raw inversion mass within the fold "
                    "(minimum of J and K losses, ties cost half). shared_fn weights each joint miss once. "
                    "new_fn is J positive, K negative on true HYP positives without STTC. Strict p > 0.5.",
            controls="Stable correct TP/TN in the same group and fold, excluding both original endpoints "
                     "for paired analysis or just the query for misses. Draw as many TN as eligible TP "
                     "uniformly without replacement. Average nearest-match statistics analytically over "
                     "all subsets. First in fit order wins distance ties. Pools shown before exclusions.",
            distance="Outer training SD, omitting constants. Match by RMS with equal block weight for "
                     "1127 non-Fisher T and 351 Hloop columns. First and second are separate 384-column "
                     "Fisher RMS distances to those same controls. Uniform uses one eligible control per "
                     "side before matching. Paired uses the actual shared-error negative.",
            direction="tp_closer gives half credit for ties. Turns count strict reversals of the match "
                      "preference when comparing Fisher distances to those same two controls.",
            gap="Query minus indicated other in raw J/K units. First and second use original coefficients. "
                "For K, first_alone or second_alone means only that order has a positive gap. fisher_only "
                "or other_only means only that side of the Fisher vs remainder split has a positive gap."),
        folds=folds, groups=totals)


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("fisher_neighbors", analyze())
