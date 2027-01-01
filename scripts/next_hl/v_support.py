"""Fit-only decomposition of the saved V head by same-component posterior support."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, enrichment, enrichment_cases, enrichment_design, k_cases, nested, observe, p_shards
from .c_cube import publish
from .constraint_pairs import _load
from .enrichment_effects import ARMS, changes
from .k_voltage import LIMIT
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS
from .trajectory_pairs import _sum_counts

GROUPS = ("MI_only", "MI_norm", "STTC_MI", "HYP_no_STTC")
PAIR = ("high_high", "high_low", "low_high", "low_low", "missing")
END = ("high", "window_low", "background_low", "both_low", "missing")
FIELDS = ("n", "R", "D", "abs_R", "abs_D")
COHORTS = ("introduced", "fixed", "shared", "near_correct", "near_introduced", "near",
           "011_introduced", "011_fixed", "001_introduced", "001_fixed")
FOLD_FIELDS = ("pairs", "positive_missing", "negative_missing", "both_missing",
               "R_high", "D_high", "abs_R_high", "abs_D_high", "axis_abs_D_high",
               "R_low", "D_low", "abs_R_low", "abs_D_low", "axis_abs_D_low",
               "abs_delta_D_low_low", "abs_delta_D_all")


def _support(window, background, valid):
    """A supported row can still contain a component with no mass on either side."""
    if (window.ndim != 2 or window.shape != background.shape or valid.shape != (len(window),)
            or valid.dtype != bool or any(not np.isfinite(x).all() or (x < 0).any()
                                          for x in (window, background))):
        raise ValueError("Invalid effective grid counts")
    status = (window < 1).astype(np.int8) + 2 * (background < 1)
    status[~valid] = 4
    return status


def _components(code, weights):
    """Use raw units. An absent record contributes exactly zero before taking differences."""
    if (code.ndim != 2 or code.shape[1] != 408 or weights.shape != (408, 5)
            or not np.isfinite(code).all() or not np.isfinite(weights).all()):
        raise ValueError("Unexpected relative columns")
    r = code[:, :24, None] * weights[None, :24]
    d = (code[:, 24:, None] * weights[None, 24:]).reshape(len(code), 24, 16, 5)
    out = np.stack((r, d.sum(2), np.abs(d).sum(2)), axis=-1)
    np.testing.assert_allclose(out[..., :2].sum((1, 3)), code @ weights, atol=2e-12, rtol=0)
    return out


def _replay(i, fold, z, locks):
    strips = p_shards.read((i,), fold, outer_only=True)
    if not np.array_equal(strips.ids, np.flatnonzero(fold == i)):
        raise ValueError("Changed validation order")
    na = strips.ticks[:, None]
    nb = strips.mask.shape[1] - na
    valid = ((na >= 200) & (nb > 0)).ravel()
    status = _support(na * strips.Q[:, 0], nb * p_shards.background(strips)[0], valid)
    code = enrichment_design.encode(strips)["V"]
    if np.any(code[~valid]):
        raise ValueError("Unsupported row is not zero")
    t = nested.t_matrix((i,), fold)[strips.ids]
    x = np.column_stack((t, code))
    head = k_cases._read("V", i, x, z[strips.ids], locks["V"][i])
    w = head["coef"]
    if (t.shape[1] != 1895 or w.shape != (3350, 5)
            or w[-639:][~constraint.specification("K")[0]].any()):
        raise ValueError("Changed V column layout or Irel permissions")
    terms = _components(code[:, 408:], w[2303:2711])
    other = x[:, :2303] @ w[:2303] + z[strips.ids] @ w[2711:]
    # Remove the constant without looking up or refitting an intercept.
    residual = head["scores"] - other - terms[..., :2].sum((1, 3))
    error = float(np.ptp(residual, axis=0).max())
    if not error <= 2e-10:
        raise ValueError("V component decomposition did not replay score differences")
    scores, _ = _load(ARMS, i, head["scores"].shape, locks)
    np.testing.assert_array_equal(scores[-1], head["scores"])
    return status, terms, scores, error, int((~valid).sum())


def _row():
    return dict(n=0., gap=np.zeros(2), missing=np.zeros(3),
                joint=np.zeros((len(PAIR), len(FIELDS))), own=np.zeros((len(END), len(FIELDS) + 1)),
                mixed=np.zeros((2, len(FIELDS))))


def _add(table, status, values, mass):
    ids = status.ravel()
    table[:, 0] += mass * np.bincount(ids, minlength=len(table))
    for j, flat in enumerate(values.reshape(-1, values.shape[-1])[:, :2].T):
        table[:, j + 1] += mass * np.bincount(ids, flat, minlength=len(table))
        table[:, j + 3] += mass * np.bincount(ids, np.abs(flat), minlength=len(table))
    if table.shape[1] > len(FIELDS):
        table[:, -1] += mass * np.bincount(ids, np.abs(values[..., 2]).ravel(), minlength=len(table))


def _accumulate(row, a, b, status, values, raw, mass):
    row["n"] += mass * len(a)
    row["gap"] += mass * (raw[[0, -1]][:, a] - raw[[0, -1]][:, b]).sum(1)
    p, n = status[a], status[b]
    mp, mn = p[:, 0] == 4, n[:, 0] == 4
    row["missing"] += mass * np.array([(mp & ~mn).sum(), (~mp & mn).sum(), (mp & mn).sum()])
    joint = 2 * (p != 0) + (n != 0)
    joint[mp | mn] = 4
    pos, neg = values[a], -values[b]
    _add(row["joint"], joint, pos + neg, mass)
    _add(row["own"], p, pos, mass)
    _add(row["own"], n, neg, mass)
    # A large gap on an H/L component need not come from the low endpoint.
    mixed = (joint == 1) | (joint == 2)
    for state, amount in ((p, pos), (n, neg)):
        _add(row["mixed"], state[mixed] != 0, amount[mixed], mass)


def _pairs(truth, raw, status, values, expected):
    """Recompute all R/D/joint pattern counts, checking both half-tie layers."""
    positive, negative = np.flatnonzero(truth), np.flatnonzero(~truth)
    result = {k: _row() for k in COHORTS}
    counts = np.zeros((8, 2), dtype=np.int64)
    for start, cost in _loss_blocks(truth, raw):
        pos = positive[start:start + cost.shape[1]]
        gap = raw[0, pos, None] - raw[0, negative]
        near = np.abs(gap) <= LIMIT
        layers = ((cost > 0, 1), (cost > 1, 1)) if (cost == 1).any() else ((cost > 0, 2),)
        for (base, r, d, both), units in layers:
            bits = 4 * (base ^ r) + 2 * (base ^ d) + (base ^ both)
            counts += units * np.bincount((2 * bits + ~base).ravel(), minlength=16).reshape(8, 2)
            loss, gain = ~base & both, base & ~both
            masks = dict(introduced=loss, fixed=gain, shared=base & both,
                         near_correct=near & (cost[0] == 0) & (cost[-1] == 0),
                         near_introduced=near & loss, near=near)
            for key in ("011", "001"):
                same = bits == int(key, 2)
                masks[key + "_introduced"] = same & loss
                masks[key + "_fixed"] = same & gain
            for key, mask in masks.items():
                a, b = np.nonzero(mask)
                if len(a):
                    _accumulate(result[key], pos[a], negative[b], status, values, raw, units / 2)
    if counts.tolist() != [expected[format(j, "03b")] for j in range(8)]:
        raise ValueError("Different published R/D/joint patterns")
    for row in result.values():
        joint, own, mixed = row["joint"], row["own"], row["mixed"]
        np.testing.assert_array_equal([joint[:, 0].sum(), own[:, 0].sum(), joint[-1, 0]],
                                      np.array([row["n"], 2 * row["n"], row["missing"].sum()]) * status.shape[1])
        np.testing.assert_allclose(joint[:, 1:3].sum(0), own[:, 1:3].sum(0), rtol=1e-11, atol=1e-9)
        np.testing.assert_array_equal(mixed[:, 0], np.repeat(joint[1:3, 0].sum(), 2))
        np.testing.assert_allclose(joint[1:3, 1:3].sum(0), mixed[:, 1:3].sum(0), rtol=1e-11, atol=1e-9)
    return result


def _fold(i, y, fold, z, locks, cases):
    status, terms, scores, err, missing = _replay(i, fold, z, locks)
    labels = y[fold == i].astype(bool)
    groups = {}
    for key in GROUPS:
        target, keep = enrichment_cases._masks(labels)[key]
        j = CLASSES.index(target)
        pattern = cases["groups"][key]["patterns"][i]
        expected, _ = changes(pattern, cases["models"])
        truth = labels[keep, j]
        if (truth.sum(), (~truth).sum()) != (pattern["positive"], pattern["negative"]):
            raise ValueError("Changed group masks")
        groups[key] = _pairs(truth, scores[:, keep, j], status[keep], terms[keep, :, j], expected)
    return groups, err, missing


def _summary(row):
    n = row["n"]
    means = {k: (row[k] / n).round(10).tolist() if n else None for k in ("gap", "joint", "own", "mixed")}
    return dict(n=n, missing=row["missing"].tolist(), **means)


def _short(row):
    """Retain fold-level high/low contrasts. Detailed cells are pooled only after grouping."""
    n = row["n"]
    if not n:
        return [0] * 4 + [None] * (len(FOLD_FIELDS) - 4)
    own, joint = row["own"], row["joint"]
    means = np.r_[own[0, 1:], own[1:4, 1:].sum(0), joint[3, 4], joint[:, 4].sum()] / n
    return [n, *row["missing"].tolist(), *means.round(10).tolist()]


def analyze():
    z = constraint.audited_inputs(False)
    locks = enrichment.locked()
    cases = _read("enrichment_cases")
    enrichment_cases.check_public(cases, _read("grouped_enrichment")["folds"])
    y, fold = observe.index()
    groups, error, missing = zip(*[_fold(i, y, fold, z, locks, cases) for i in FOLDS], strict=True)
    result = {}
    for k in GROUPS:
        rows = [g[k] for g in groups]
        result[k] = dict(pooled={s: _summary(r) for s, r in _sum_counts(rows).items()},
                         folds=[{s: _short(r) for s, r in row.items()} for row in rows])
    return dict(split="fit", records=len(y), folds=list(FOLDS), arms=list(ARMS), near_limit=LIMIT,
                missing=list(missing), max_margin_error=max(error), joint=list(PAIR), own=list(END),
                mixed=["high", "low"], fields=list(FIELDS), own_fields=[*FIELDS, "axis_abs_D"],
                fold_fields=list(FOLD_FIELDS), groups=result,
                definitions=dict(
                    scope="Within-fold Vfull to V. 011 and 001 are flips in arms[1:] relative to arms[0]. "
                          "Ties cost half on shared layers. shared means both endpoints of this model comparison err.",
                    near="Absolute Vfull gap <= near_limit. near_correct requires two strict wins. "
                         "near_introduced intersects near with introduced.",
                    support="High requires at least one posterior tick in both window and background. "
                            "Missing rows lack a valid window or complement. Missing counts are positive only, "
                            "negative only and both, after group selection.",
                    pooled="n is pair mass. gap is Vfull and V mean positive-minus-negative score. "
                           "Table entries are sums per pair. First column counts components or component ends.",
                    tables="joint splits same-component gaps by positive_negative support. own splits raw "
                           "positive and negated negative endpoints by own support. mixed restricts own to "
                           "high_low or low_high. Absolute values follow 16-axis summation except axis_abs_D."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("v_support", analyze())
