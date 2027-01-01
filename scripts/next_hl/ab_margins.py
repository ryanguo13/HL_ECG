"""Within-fold MI rank and margin accounting from the locked grouped-fit AB grid."""

from math import comb

import numpy as np
from threadpoolctl import threadpool_limits

from . import direction, direction_cases, direction_design, direction_fit, nested, observe
from .c_cube import publish
from .energy_paths import _auc
from .k_voltage import LIMIT
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS
from .subspace_check import MI, Z

BASE = "ABoff"
ARMS = ("ABq", "ABs", "AB", "ABpool", "ABabs")
MODELS = (BASE, *ARMS)
GROUPS = ("MI", "MI_only", "MI_norm", "MI_only_HYP_neg")
TERMS = ("shape", "fisher", "bounded", "F", "Irel", "Q", "S")
CELL = (10., 10.)
GRID = direction_fit.GRID.index(CELL)
ATOL = 2e-10
BITS = ((np.arange(256)[None, :] >> np.arange(7, -1, -1)[:, None]) & 1).astype(bool)


def _replay(i, y, fold, h):
    held = (i,)
    train = observe.training_indices(fold, held)
    t, f, z, missing = direction_fit.aa._features(held, fold)
    old = direction_fit._digest(train, y, fold, t, f, z, h, np.asarray(direction_fit.GRID))
    blocks = direction_design.load(held, fold)
    heads, stored = direction_fit._load(held, direction_fit._signature(old, blocks, missing))
    valid = fold == i
    scores = np.column_stack([stored[i][k][GRID, :, MI] for k in MODELS])
    x = (t[:, :583], t[:, 583:1351], t[:, 1351:], f, h)
    w = np.column_stack([np.r_[heads[k][0][GRID, :2711, MI], heads[k][0][GRID, -639:, MI]]
                         for k in MODELS])
    if w[Z].any() or w[3062:].any():
        raise ValueError("Forbidden MI coefficient")
    parts = np.zeros((len(y), len(MODELS), len(TERMS)))
    for j, (a, sl) in enumerate(zip(x, (slice(583), slice(583, 1351), slice(1351, 1895),
                                         slice(1895, 2303), slice(2711, None)), strict=True)):
        parts[:, :, j] = a @ w[sl]
    for j, name in enumerate(MODELS):
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as oof:
            np.testing.assert_array_equal(oof["scores"], stored[i][name][GRID])
        extra = heads[name][0][GRID, 2711:-639, MI]
        q = 0 if name in ("ABs", BASE) else 24
        parts[:, j, -2] = blocks[name][:, :q] @ extra[:q]
        parts[:, j, -1] = blocks[name][:, q:] @ extra[q:]
    raw = parts.sum(2) + np.array([heads[k][1][GRID, MI] for k in MODELS])
    parts -= parts[train].mean(0)
    parts -= parts[:, :1].copy()
    err = max(abs(raw[train].mean(0) - y[train, MI].mean()).max(),
              abs(raw[valid] - scores).max(),
              abs(parts.sum(2) - (raw - raw[:, :1])).max())
    if not err < ATOL:
        raise ValueError("AB raw score or centered increments changed")
    return scores, parts[valid], float(err)


def _orders(truth, start, end, parts):
    """Exact average over insertion orders via the subset formula."""
    n = parts.shape[1]
    keys = np.arange(1 << n)
    bits = 1 << np.arange(n)
    table = (keys[:, None] & bits) != 0
    scores = start + table @ parts.T
    np.testing.assert_allclose(scores[-1], end, rtol=0, atol=ATOL)
    active = parts.any(0)
    scores[table[:, active].all(1)] = end
    auc = np.array([_auc(truth, s) for s in scores])
    weights = np.array([1 / (n * comb(n - 1, j)) for j in range(n)])
    increments = []
    for j, bit in enumerate(bits):
        before = keys[~table[:, j]]
        delta = auc[before + bit] - auc[before]
        increments.append(delta @ weights[table[before].sum(1)])
    np.testing.assert_allclose(sum(increments), auc[-1] - auc[0], atol=1e-13, rtol=0)
    return np.array(increments)


def _effects(truth, start, end, a):
    """Net corrected pairs, or half a pair for each tie transition."""
    pairs = int(truth.sum() * (~truth).sum())

    def hits(scores):
        return round(2*pairs*_auc(truth, scores))/2

    q, s = a[:, -2:].T
    full = hits(end)
    fixed = [full-hits(end-v) for v in (q, s, q+s)]
    # Partitions matter for order averages. Repeat with shape and bounded coupled,
    # then couple all old blocks, so no unphysical intermediate is required within them.
    joined = np.column_stack((a[:, 0]+a[:, 2], a[:, 1], a[:, 3:]))
    three = np.column_stack((a[:, :-2].sum(1), q, s))
    ordered = [_orders(truth, start, end, x)*pairs for x in (a, joined, three)]
    return dict(net=full-hits(start), fixed=fixed, seven=ordered[0].round(8).tolist(),
                joined=ordered[1].round(8).tolist(), three=ordered[2].round(8).tolist())


def _patterns(truth, raw, parts):
    """Six published error bits followed by the additive score diagnostic and proximity."""
    if (truth.dtype != bool or truth.ndim != 1 or not 0 < truth.sum() < len(truth)
            or raw.shape != (len(truth), len(MODELS)) or not np.isfinite(raw).all()
            or parts.shape != (*raw.shape, len(TERMS)) or not np.isfinite(parts).all()):
        raise ValueError("Invalid grouped AB margin inputs")
    np.testing.assert_allclose(parts.sum(2), raw-raw[:, :1], atol=ATOL, rtol=0)
    additive = raw[:, 1]+raw[:, 2]-raw[:, 0]
    scores = np.column_stack((raw, additive))
    values = np.column_stack((raw, parts[:, 1:].reshape(len(raw), -1)))
    pos, neg = values[truth], values[~truth]
    totals = np.zeros((256, 1 + values.shape[1]))
    ties = np.zeros(len(MODELS), dtype=np.int64)
    for start, cost in _loss_blocks(truth, scores.T):
        ties += (cost[:-1] == 1).sum((1, 2))
        near = abs(pos[start:start+cost.shape[1], None, 0] - neg[None, :, 0]) <= LIMIT
        # Far unanimously correct pairs contribute only to the pattern checksum.
        i, j = np.nonzero(near | cost.any(0))
        gap = pos[start+i] - neg[j]
        layers = ((0, .5), (1, .5)) if (cost == 1).any() else ((0, 1.),)
        for layer, mass in layers:
            key = near.astype(np.uint8)
            for wrong in cost:
                key = 2*key + (wrong > layer)
            totals[:, 0] += mass*np.bincount(key.ravel(), minlength=len(totals))
            selected = key[i, j]
            for col, v in enumerate(gap.T, 1):
                totals[:, col] += mass*np.bincount(selected, weights=v, minlength=len(totals))
    # A distant tie can put just its second half in the unscored bin.
    totals[0, 1:] = 0
    return totals, ties


def _check(table, ties, truth, pattern):
    idx = [direction_cases.MODELS.index(k) for k in MODELS]
    if (truth.sum(), (~truth).sum()) != (pattern["positive"], pattern["negative"]):
        raise ValueError("Changed MI group")
    counts = np.zeros(64)
    for key, n in pattern["rank2"].items():
        counts[int("".join(key[i] for i in idx), 2)] += n
    np.testing.assert_array_equal(2*table[:, 0].reshape(2, 64, 2).sum((0, 2)), counts)
    np.testing.assert_array_equal(ties, np.asarray(pattern["ties"])[idx])


def _mean(table, mask):
    if mask[0]:
        raise ValueError("Unscored far correct pairs")
    n, *total = table[mask].sum(0)
    return dict(n=float(n), mean=(np.array(total)/n).round(10).tolist() if n else None)


def _interaction(table):
    _, off, q, s, ab, _, _, additive = BITS.astype(int)
    weights = table[:, 0]
    coefficient = additive-ab
    rank = q+s-off-additive
    net = coefficient + rank
    return dict(positive=float(weights @ np.maximum(net, 0)), negative=float(weights @ np.maximum(-net, 0)),
                ranks=float(weights @ rank), coefficient=float(weights @ coefficient),
                fixed_by_refit=float(weights[coefficient > 0].sum()),
                added_by_refit=float(weights[coefficient < 0].sum()))


def _cohorts(table):
    near, off, q, s, ab, pool, absolute, _ = BITS
    masks = dict(near=near, near_correct=near & ~off & ~ab, shared=off & ab,
                 fixed=off & ~ab, introduced=~off & ab, pool_not_AB=off & ab & ~pool,
                 abs_not_AB=off & ab & ~absolute)
    dq, ds = q ^ off, s ^ off
    for key, same in (("neither", ~dq & ~ds), ("q", dq & ~ds), ("s", ~dq & ds), ("both", dq & ds)):
        masks["introduced_" + key] = ~off & ab & same
        masks["fixed_" + key] = off & ~ab & same
    return {key: _mean(table, mask) for key, mask in masks.items()}


def _fold(truth, scores, parts, pattern):
    table, ties = _patterns(truth, scores, parts)
    _check(table, ties, truth, pattern)
    effects = {arm: _effects(truth, scores[:, 0], scores[:, j], parts[:, j])
               for j, arm in enumerate(ARMS, 1)}
    losses = BITS[1:7] @ table[:, 0]
    np.testing.assert_array_equal([effects[k]["net"] for k in ARMS], losses[0] - losses[1:])
    interaction = _interaction(table)
    if interaction["ranks"] + interaction["coefficient"] != losses[1]+losses[2]-losses[3]-losses[0]:
        raise ValueError("Interaction does not close")
    return table, dict(pairs=int(table[:, 0].sum()), arms=effects, interaction=interaction,
                       near=_mean(table, BITS[0]))


def audit():
    locks = direction.locked()
    cases = _read("direction_cases")
    if (cases["models"] != list(direction_cases.MODELS)
            or any(tuple(row["chosen"]) != CELL for k in MODELS for row in locks[k])):
        raise ValueError("Changed AB model order or selected grid")
    y, fold, h = direction_fit._inputs()
    errors, rms = [], []
    rows = {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, parts, err = _replay(i, y, fold, h)
        errors.append(err)
        delta = scores[:, 1:] - scores[:, :1]
        rms.append(np.sqrt(np.mean(np.column_stack((delta, delta[:, 2]-delta[:, 0]-delta[:, 1]))**2,
                                   axis=0)).round(12).tolist())
        labels = y[fold == i].astype(bool)
        masks = direction_cases._masks(labels)
        for key in GROUPS:
            keep = masks[key][1]
            pattern = cases["groups"][key]["patterns"][i]
            rows[key].append(_fold(labels[keep, MI], scores[keep], parts[keep], pattern))
        print("AB MI", i, "replay", err, flush=True)
    groups = {}
    for key, records in rows.items():
        tables, folds = zip(*records, strict=True)
        groups[key] = dict(folds=list(folds), pooled=_cohorts(sum(tables)))
    return dict(split="fit", n=len(y), grid=list(CELL), models=list(MODELS), terms=list(TERMS),
                folds=list(FOLDS), near_limit=LIMIT, score_errors=errors, outer_rms=rms, groups=groups,
                definitions=dict(
                    score="Per outer fold, training-centered MI block changes from ABoff. RMS columns "
                          "follow models without ABoff, then AB - ABq - ABs + ABoff.",
                    effects="Within-fold net repaired pair mass. Fixed = full minus deleting Q, S, both "
                            "without refitting. Seven = all insertion orders over terms. Joined combines "
                            "shape and bounded first. Three = old, Q, S. Use fold denominators for AUROC.",
                    interaction="Same-pair gain of AB less gains of ABq and ABs. Positive/negative are "
                                "unsigned masses. Ranks uses ABq + ABs - ABoff as additive endpoint. "
                                "Coefficient is AB gain over that endpoint. No new model or selection.",
                    margins="Positive minus negative raw gaps in model order, then signed term increments "
                            "in model order excluding ABoff, pooled by pair mass. Aligned half-ties. "
                            "Near uses ABoff. Correct, repaired, introduced and shared refer to ABoff and "
                            "AB. Repair/introduction suffix denotes which single blocks flip with AB. "
                            "Pool_not_AB/abs_not_AB mean repaired by that control while AB stays wrong."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ab_margins", audit())
