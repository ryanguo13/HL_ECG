"""Compare fit-only local mass and centered scatter on the same K-matched controls."""

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import coherence, constraint, energy_mass, energy_paths, fisher_neighbors, k_cases, nested, observe
from .c_cube import publish
from .metrics import _groups
from .split import FOLDS

VIEWS = ("K_distance", "M", "Q", "S", "Q_full", "S_full")
ARMS = ("K", "Oenergy", "O")
COHORTS = ("K_fn", "all_fn", "energy_recovered", "energy_new_fn")


def _matching(t, z, train, held):
    """One third each for morphology, Fisher, and the accessible K additions."""
    def scale(a):
        return fisher_neighbors._scaled(a, train, held)
    shared = [scale(np.column_stack((t[:, :583], t[:, 1351:]))), scale(t[:, 583:1351])]
    return {b: np.column_stack((*shared, scale(z[:, :b]))) / np.sqrt(3) for b in (351, 639)}


def _balanced_distances(match, views, query, positives, negatives):
    """Exact average over equal-size pools. Query rows are disjoint from the pools."""
    p, n = np.flatnonzero(positives), np.flatnonzero(negatives)
    if not len(p) or not len(n) or (positives & negatives).any() or ((positives | negatives) & query).any():
        raise ValueError("Require disjoint nonempty stable pools")
    q = np.flatnonzero(query)
    draw = min(len(p), len(n))
    # The smaller pool is complete. Only the first draw rank varies in the larger pool.
    flip = len(p) > len(n)
    fixed, sampled = (n, p) if flip else (p, n)
    w = fisher_neighbors._minimum(len(sampled), draw)
    support = np.flatnonzero(w > 0)
    matched = cdist(match[q], match)
    nearest = fixed[matched[:, fixed].argmin(1)]
    ordered = sampled[np.argsort(matched[:, sampled], axis=1, kind="stable")[:, support]]
    values = []
    for view in (None, *views):
        d = matched if view is None else cdist(view[q], view)
        a = d[np.arange(len(q)), nearest, None]
        b = np.take_along_axis(d, ordered, axis=1)
        prefer = (a > b) if flip else (a < b)
        values.append((prefer + .5 * (a == b)) @ w[support])
    return np.column_stack(values)


def _cohorts(y, hit, valid):
    k, e, o = hit
    return np.stack((~k, ~k & ~e & ~o, ~k & e, k & ~e)) & y & valid


def _distances(r):
    arrays = (r.M, r.Q, r.S, r.Q_full, r.S_full)
    return [energy_mass.normalize(x, r.prior).reshape(len(r.ids), -1) for x in arrays]


def _fold(i, y, fold, z, locks):
    r = energy_mass.fold_mass(i)
    held = fold == i
    if not np.array_equal(np.flatnonzero(held), r.ids):
        raise ValueError("Unaligned mass")
    t = nested.t_matrix((i,), fold)
    matched = _matching(t, z, ~held, held)
    base, extra, truth = t[held], z[held], y[held].astype(bool)
    del t
    views = _distances(r)
    k = k_cases._read("K", i, base, extra, locks["K"][i])
    e = k_cases._read("Oenergy", i, np.column_stack((base, views[0])), extra, locks["Oenergy"][i])
    with np.load(nested.OOF / "O" / f"{i}.npz", allow_pickle=False) as f:
        positive = np.stack((k["prob"], e["prob"], f["prob"])) > .5
    # Unit-norm Q, expanded isometrically onto the component-common direction.
    mass = np.repeat(views[1] / 4., 16, axis=1)
    w = e["coef"][1895:-639]
    q = mass @ w
    correction = (views[0] - mass) @ w
    old = e["scores"] - k["scores"] - views[0] @ w
    groups = {key: _groups(truth)[key] for key in constraint.GROUPS}
    groups["CD"] = "CD", np.ones(len(base), bool)
    results = {}
    for g, (target, mask) in groups.items():
        col = CLASSES.index(target)
        label = truth[:, col]
        hit = positive[:, :, col]
        cases = _cohorts(label, hit, mask & r.valid)
        pos = label & mask & r.valid & hit.all(0)
        neg = ~label & mask & r.valid & ~hit.any(0)
        query = cases.any(0)
        dist = _balanced_distances(matched[639 if target in constraint.SH else 351], views, query, pos, neg)
        _, changes = energy_paths.paths(label[mask], k["scores"][mask, col], e["scores"][mask, col],
                                        [x[mask, col] for x in (old, q, correction)])
        summaries = {key: dist[take[query]] for key, take in zip(COHORTS, cases, strict=True)}
        results[g] = (summaries, changes, dict(tp=int(pos.sum()), tn=int(neg.sum()),
                      omitted_K_fn=int((label & mask & ~hit[0] & ~r.valid).sum())))
    return results


def _summary(a):
    return dict(n=len(a), tp_closer=dict(zip(VIEWS, a.mean(0).tolist(), strict=True)) if len(a) else None)


def analyze():
    z = constraint.audited_inputs(False)
    locks = {"K": constraint.published()["folds"]["K"], **coherence.locked()}
    y, fold = observe.index()
    rows = []
    for i in FOLDS:
        rows.append(_fold(i, y, fold, z, locks))
        print("Verified held-out mass and matches", i, flush=True)
    groups = {}
    for g in rows[0]:
        samples, changes, pools = zip(*(row[g] for row in rows), strict=True)
        groups[g] = dict(
            folds=[dict(outer=i, **pool, **{k: _summary(x) for k, x in s.items()})
                   for i, s, pool in zip(FOLDS, samples, pools, strict=True)],
            total={k: _summary(np.vstack([s[k] for s in samples])) for k in COHORTS},
            rank_means=np.mean(changes, axis=1).tolist(),
            rank_order_means=np.mean(changes, axis=0).tolist())
    return dict(split="fit", arms=list(ARMS), rank="K to Oenergy, all group pairs including zero support",
                rank_terms=["old", "unit_Q", "M_minus_unit_Q"], groups=groups)


if __name__ == "__main__":
    with threadpool_limits(1):
        result = analyze()
    publish("energy_neighbors", result)
    for group, row in result["groups"].items():
        print(group, row["total"]["K_fn"], np.mean(row["rank_means"], axis=0))
