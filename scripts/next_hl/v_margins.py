"""Within-fold Vfull → V margin audit from the locked grouped-fit artifacts."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, enrichment, enrichment_cases, enrichment_design, k_cases
from . import nested, observe, p_shards
from .c_cube import publish
from .energy_paths import paths
from .enrichment_effects import ARMS, GROUPS
from .k_voltage import LIMIT
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS

MODELS = (*ARMS, "Vraw", "Vcat")
COMPARED = ("V", "Vraw", "Vcat")
FIELDS = {"V": ("T", "Irel", "F", "R", "D"),
          "Vraw": ("T", "Irel", "F", "Qa-Qb", "Sa-Sb"),
          "Vcat": ("T", "Irel", "-Qf", "-Sf", "Qa", "Sa", "Qb", "Sb")}
BALANCE = ("opposed", "old_larger_opposed", "abs_old", "abs_new", "cancelled")
STAT = (*MODELS, *(k + "." + v for k in COMPARED for v in (*FIELDS[k], *BALANCE)))
WIDTH = 1 << len(MODELS)
BITS = (np.arange(2 * WIDTH)[None, :] >> np.arange(len(MODELS) + 1)[:, None]) & 1
ATOL = 2e-10


def _decompose(t, z, codes, heads):
    """All terms are increments vs Vfull. Intercepts cancel in positive-negative gaps."""
    base = heads["Vfull"]["coef"]
    nt, nz = t.shape[1], z.shape[1]
    f = codes["Vfull"]
    if (nt, nz, f.shape[1]) != (1895, 639, 408):
        raise ValueError("Unexpected Vfull partition")
    for arm in ("V", "Vraw", "VnoR", "VnoD"):
        np.testing.assert_array_equal(codes[arm][:, :408], f)
    np.testing.assert_array_equal(codes["V"][:, 408:432], codes["VnoD"][:, 408:])
    np.testing.assert_array_equal(codes["V"][:, 432:], codes["VnoR"][:, 408:])
    terms = {}
    for name in COMPARED:
        w = heads[name]["coef"]
        v = w[nt:-nz]
        x = codes[name]
        if v.shape != (816, len(CLASSES)) or x.shape != (len(t), 816):
            raise ValueError("Unexpected V comparison width")
        parts = [t @ (w[:nt] - base[:nt]), z @ (w[-nz:] - base[-nz:])]
        if name == "Vcat":
            parts.extend((-(f[:, :24] @ base[nt:nt + 24]), -(f[:, 24:] @ base[nt+24:-nz])))
            bounds = (0, 24, 408, 432, 816)
        else:
            parts.append(f @ (v[:408] - base[nt:-nz]))
            bounds = (408, 432, 816)
        parts.extend(x[:, a:b] @ v[a:b] for a, b in zip(bounds, bounds[1:]))
        terms[name] = np.stack(parts, axis=-1)
    return terms


def _replay(i, fold, z, locks):
    held = (i,)
    strips = p_shards.read(held, fold, outer_only=True)
    codes = enrichment_design.encode(strips)
    ids = strips.ids
    np.testing.assert_array_equal(ids, np.flatnonzero(fold == i))
    t, extra = nested.t_matrix(held, fold)[ids], z[ids]
    mask, _ = constraint.specification("K")
    heads, bias = {}, {}
    for name in MODELS:
        x = np.column_stack((t, codes[name]))
        head = heads[name] = k_cases._read(name, i, x, extra, locks[name][i])
        if head["coef"][-len(mask):][~mask].any():
            raise ValueError("Forbidden Irel coefficient")
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            bias[name] = data["bias"]
    terms = _decompose(t, extra, codes, heads)
    raw = np.stack([heads[k]["scores"] for k in MODELS])
    error = 0.
    for k, parts in terms.items():
        delta = bias[k] - bias["Vfull"]
        err = float(np.abs(raw[0] + parts.sum(2) + delta - heads[k]["scores"]).max())
        if not err <= ATOL:
            raise ValueError("V margin reconstruction failed")
        error = max(error, err)
    return raw, terms, {k: bias[k] - bias["Vfull"] for k in COMPARED}, error


def _three(name, columns):
    """Return old, occupancy and scatter. Vcat replaces F, separately by moment."""
    if name == "Vcat":
        t, i, qf, sf, qa, sa, qb, sb = columns
        return t + i, qf + qa + qb, sf + sa + sb
    t, i, f, r, d = columns
    return t + i + f, r, d


def _stats(name, parts):
    old, q, s = _three(name, parts.T)
    new = q + s
    oppose = old * new < 0
    a, b = abs(old), abs(new)
    return np.column_stack((parts, oppose, oppose & (a > b), a, b, oppose * np.minimum(a, b)))


def _bins(truth, raw, terms):
    """Keep sufficient statistics by six error bits and baseline proximity.

    Use two aligned half-layers for all comparisons. Skip dot products for the
    far, Vfull/V-correct pairs, which only contribute to the pattern checksum.
    """
    if (truth.dtype != bool or raw.shape != (len(MODELS), len(truth))
            or not np.isfinite(raw).all() or not 0 < truth.sum() < len(truth)):
        raise ValueError("Invalid grouped V predictions")
    values = np.column_stack((raw.T, *(terms[k] for k in COMPARED)))
    pos, neg = values[truth], values[~truth]
    sums = np.zeros((2 * WIDTH, 1 + len(STAT)))
    ties = np.zeros(len(MODELS), dtype=np.int64)
    for start, cost in _loss_blocks(truth, raw):
        ties += (cost == 1).sum((1, 2))
        gap = pos[start:start+cost.shape[1], 0, None] - neg[None, :, 0]
        near = abs(gap) <= LIMIT
        a, b = np.nonzero((cost[0] > 0) | (cost[3] > 0) | near)
        selected = pos[start + a] - neg[b]
        rows = [selected[:, :len(MODELS)]]
        j = len(MODELS)
        for name in COMPARED:
            end = j + len(FIELDS[name])
            rows.append(_stats(name, selected[:, j:end]))
            j = end
        stats = np.column_stack(rows)
        layers = ((0, 1), (1, 1)) if (cost == 1).any() else ((0, 2),)
        for layer, weight in layers:
            key = near.astype(np.uint8) * WIDTH
            for bit, errors in enumerate(cost):
                key |= (errors > layer).astype(np.uint8) << bit
            sums[:, 0] += weight * np.bincount(key.ravel(), minlength=2 * WIDTH)
            seen = key[a, b]
            for col, v in enumerate(stats.T, 1):
                sums[:, col] += weight * np.bincount(seen, weights=v, minlength=2 * WIDTH)
    return sums / 2, ties


def _check(sums, ties, part, order, truth):
    """Collapse the original 11-arm error patterns onto exactly our six arms."""
    indices = [order.index(k) for k in MODELS]
    expected = np.zeros(WIDTH, dtype=np.int64)
    if part["positive"] != truth.sum() or part["negative"] != (~truth).sum():
        raise ValueError("Different V group support")
    for pattern, n in part["rank2"].items():
        index = sum(int(pattern[h]) << j for j, h in enumerate(indices))
        expected[index] += n
    np.testing.assert_array_equal(2 * (sums[:WIDTH, 0] + sums[WIDTH:, 0]), expected)
    np.testing.assert_array_equal(ties, np.asarray(part["ties"])[indices])


def _cohorts(detailed):
    base, r, d, joint, _, _, near = BITS.astype(bool)
    fixed, new = base & ~joint, ~base & joint
    out = dict(fixed=fixed, introduced=new, shared=base & joint, near=near,
               near_correct=near & ~base & ~joint, always_wrong=base & joint & r & d)
    if detailed:
        for key in ("001", "011", "101", "111"):
            same = ((r ^ base) == int(key[0])) & ((d ^ base) == int(key[1]))
            out["fixed_" + key] = fixed & same
            out["introduced_" + key] = new & same
    return out


def _margins(sums, masks):
    out = {}
    for name, mask in masks.items():
        n, *values = sums[mask].sum(0)
        if np.any(mask & ~(BITS[0] | BITS[3] | BITS[6]).astype(bool)):
            raise ValueError("Unavailable far correct margins")
        loss = BITS[:len(MODELS), mask] @ sums[mask, 0]
        mean = np.asarray(values) / n if n else None
        if n:
            for arm in COMPARED:
                j = STAT.index(arm + ".T")
                change = mean[MODELS.index(arm)] - mean[0]
                np.testing.assert_allclose(mean[j:j + len(FIELDS[arm])].sum(), change,
                                           rtol=0, atol=2 * ATOL)
        out[name] = dict(n=float(n), loss=loss.tolist(),
                         mean=mean.round(9).tolist() if n else None)
    return out


def _fold(i, labels, raw, terms, bias, cases):
    groups = {}
    masks = enrichment_cases._masks(labels)
    for key in GROUPS:
        target, keep = masks[key]
        c = CLASSES.index(target)
        truth, scores = labels[keep, c], raw[:, keep, c]
        terms_g = {k: t[keep, c] for k, t in terms.items()}
        subgroups = {}
        if key == "MI_only":
            # Positive pool stays fixed. Partition negatives by HYP exactly once.
            hyp = labels[keep, CLASSES.index("HYP")]
            ties = np.zeros(len(MODELS), dtype=np.int64)
            for tag, include in (("with_HYP", hyp), ("without_HYP", ~hyp)):
                take = truth | include
                subgroups[tag], counts = _bins(truth[take], scores[:, take],
                                                {k: v[take] for k, v in terms_g.items()})
                ties += counts
            sums = sum(subgroups.values())
        else:
            sums, ties = _bins(truth, scores, terms_g)
        part = cases["groups"][key]["patterns"][i]
        _check(sums, ties, part, cases["models"], truth)
        loss = BITS[:len(MODELS)] @ sums[:, 0]
        effects = {}
        for name in COMPARED:
            idx = MODELS.index(name)
            old, q, s = _three(name, terms_g[name].T)
            endpoints, effects[name] = paths(truth, scores[0], scores[idx], (old + bias[name][c], q, s))
            np.testing.assert_allclose(endpoints, 1 - loss[[0, idx]] / sums[:, 0].sum(),
                                       atol=1e-14, rtol=0)
        groups[key] = sums, effects, subgroups
    return groups


def _hyp_row(table):
    near = BITS[-1].astype(bool)
    weights = table[near, 0]
    n = weights.sum()
    if not n:
        raise ValueError("Empty near-MI HYP stratum")
    loss = BITS[:len(MODELS), near] @ weights
    values = table[near, 1:].sum(0) / n
    row = [float(n)]
    for name in ("V", "Vraw"):
        j = STAT.index(name + ".T")
        t, i, f, q, s = values[j:j+5]
        row.extend((loss[MODELS.index(name)] - loss[0], t, i, f, q + s))
    return np.round(row, 9).tolist()


def _summary(folds, key):
    tables, effects, subs = zip(*(row[key] for row in folds), strict=True)
    masks = _cohorts(key == "MI_only")
    by_fold = {k: v for k, v in masks.items()
               if k == "near" or key == "MI_only" and not k.endswith(("101", "111"))}
    auc = {}
    for name in COMPARED:
        paths_by_fold = np.stack([e[name] for e in effects])
        orders = paths_by_fold.mean(0)
        auc[name] = dict(folds=paths_by_fold.mean(1).tolist(), mean=orders.mean(0).tolist(),
                         low=orders.min(0).tolist(), high=orders.max(0).tolist())
    result = dict(margins=_margins(sum(tables), masks), folds=[_margins(t, by_fold) for t in tables],
                  auroc=auc)
    if key == "MI_only":
        fields = ["n", *(k + "." + v for k in ("V", "Vraw")
                         for v in ("net_added", "T", "Irel", "F", "new"))]
        result["near_negative"] = {"fields": fields}
        for tag in subs[0]:
            parts = [r[tag] for r in subs]
            result["near_negative"][tag] = dict(pooled=_hyp_row(sum(parts)), folds=list(map(_hyp_row, parts)))
    return result


def analyze():
    z = constraint.audited_inputs(False)
    y, fold = observe.index()
    locks = enrichment.locked()
    cases = _read("enrichment_cases")
    if tuple(cases["models"]) != enrichment_cases.MODELS:
        raise ValueError("Unexpected V bitmap order")
    results, errors = [], []
    for i in FOLDS:
        raw, terms, bias, err = _replay(i, fold, z, locks)
        results.append(_fold(i, y[fold == i].astype(bool), raw, terms, bias, cases))
        errors.append(err)
    return dict(
        split="fit", records=len(y), folds=list(FOLDS), max_abs_replay_error=max(errors),
        models=list(MODELS), fields=list(STAT), near_limit=LIMIT,
        groups={k: _summary(results, k) for k in GROUPS},
        definitions=dict(
            cohorts="Within each fold, raw positive minus negative. Each tie is wrong in one of two "
                    "aligned half-layers. V vs Vfull fixed, introduced or shared errors. Suffix bits "
                    "are changes vs Vfull by VnoD, VnoR, V. Always wrong requires all four wrong. "
                    "Near uses absolute Vfull gap <= near_limit. Near_correct also requires Vfull and V correct.",
            margins="n is pooled pair mass. Loss follows models order. Mean follows fields order: "
                    "raw gaps, then block changes from Vfull and balance per arm. Vcat removes F "
                    "explicitly. Bias cancels. Old is T + Irel + F refit for V and Vraw, T + Irel "
                    "only for Vcat. New includes -Qf and -Sf for Vcat. Opposed and old_larger_opposed "
                    "are fractions of all selected pairs. Cancelled is min(abs_old,abs_new) when "
                    "signs oppose, zero otherwise.",
            auroc="Old, occupancy and scatter changes in that order. V uses R,D. Vraw uses raw "
                  "differences. Vcat uses Qa+Qb-Qf, Sa+Sb-Sf contributions. Average all six orders "
                  "and folds equally. Low/high are order extremes after averaging folds. "
                  "Intermediate raw scores only account for ranks, with no retraining or selection."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("v_margins", analyze())
