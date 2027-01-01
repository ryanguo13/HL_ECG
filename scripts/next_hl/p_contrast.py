"""Decompose P's saved pair margins about the full strip, without fitting any head."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from policies.candidates.next_p.features import _p_power
from . import occupancy, p_shards
from .c_cube import publish
from .constraint_pairs import _load
from .k_voltage import LIMIT
from .metrics import _groups
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

NORMAL = ("MI_vs_pure_NORM", "single_vs_pure_NORM", "other_vs_pure_NORM")
GROUPS = (*NORMAL, "MI_only", "STTC_MI", "HYP_no_STTC")
CELLS = ("fixed", "introduced", "shared", "near_K")
FIELDS = ("full_Q", "full_S", "delta_Q", "S_mass", "S_conditional", "S_scale",
          "shift_Q", "shift_S_mass", "shift_S_conditional", "shift_S_scale")
ATOL = 2e-10


def _project(s, prior):
    x = s / np.sqrt(prior[:, None])
    u = np.sign(x) * np.sqrt(np.abs(x))
    scale = 1 / np.maximum(np.sqrt((u ** 2).sum((1, 2))), 1e-12) / np.sqrt(2.)
    return u, scale[:, None]


def _relative(strips, grid, coef, full):
    """Attribute a measured S change using the full-strip conditional moment as anchor."""
    q, s = strips.Q[:, grid], strips.S[:, grid]
    fq, fs = strips.Q[:, 1], strips.S[:, 1]
    bq, bs = p_shards.background(strips, grid)
    a = (strips.ticks / strips.mask.shape[1])[:, None]
    if not np.allclose(q - fq, (1 - a) * (q - bq), atol=ATOL, rtol=0):
        raise ValueError("Occupancy complement identity failed")
    # q_local / q_full <= 1/a. No division by a local or background occupancy.
    # Where full mass vanishes, the reference conditional contribution is zero.
    ratio = np.divide(q, fq, out=np.zeros_like(q), where=fq > 0)
    if np.any((ratio * a > 1 + ATOL) & (fq >= np.finfo(float).tiny)):
        raise ValueError("Impossible full-strip mass fraction")
    r = ratio[..., None]
    conditional = s - r * fs
    # Same conditional discrepancy computed using the complementary grid.
    residual = (1 - (a * ratio)[..., None]) * s - (1 - a)[..., None] * r * bs
    if not np.allclose(conditional, residual, atol=ATOL, rtol=ATOL):
        raise ValueError("Conditional complement identity failed")
    full_q, u0, h0, projected0 = full
    q_diff = (_p_power(q, strips.prior) @ coef[:24]) / np.sqrt(2.) - full_q
    u, h = _project(s, strips.prior)
    projected = u.reshape(len(q), -1) @ coef[24:]
    # Signed square root is homogeneous for nonnegative occupancy ratios.
    anchor = (np.sqrt(r) * u0).reshape(len(q), -1) @ coef[24:]
    mass = (h + h0) * (anchor - projected0) / 2
    condition = (h + h0) * (projected - anchor) / 2
    scale = (h - h0) * (projected + projected0) / 2
    return q_diff, mass, condition, scale


def _parts(strips, coef):
    """All contributions use P's original Q/S coefficients, including those on shifted grids."""
    if (coef.shape != (408, 5) or not np.isfinite(coef).all()
            or not np.all(strips.prior > 0) or np.any(strips.ticks == strips.mask.shape[1])):
        raise ValueError("Invalid P head, prior or missing complement")
    prior = strips.prior
    fq = (_p_power(strips.Q[:, 1], prior) @ coef[:24]) / np.sqrt(2.)
    u0, h0 = _project(strips.S[:, 1], prior)
    projected = u0.reshape(len(fq), -1) @ coef[24:]
    full = fq, u0, h0, projected
    parts = np.stack((fq, h0 * projected, *_relative(strips, 0, coef, full),
                      *_relative(strips, 2, coef, full)), axis=-1)
    if not np.isfinite(parts).all() or parts[strips.ticks == 0].any():
        raise ValueError("Non-finite projection or unsupported contribution")
    error = 0.
    for g, offset in ((0, 2), (2, 6)):
        for j, (block, weights) in enumerate(((strips.Q, coef[:24]), (strips.S, coef[24:]))):
            saved = (_p_power(block[:, g], prior) / np.sqrt(2.)) @ weights
            change = parts[:, :, offset] if not j else parts[:, :, offset+1:offset+4].sum(2)
            error = max(error, float(np.max(np.abs(parts[:, :, j] + change - saved))))
    if error > ATOL:
        raise ValueError("Failed to reconstruct P projections")
    return parts, error


def _head(i, raw):
    with (np.load(PRIVATE / "oof" / "P" / f"{i}.npz", allow_pickle=False) as oof,
          np.load(PRIVATE / "grid" / "P" / f"{i}.npz", allow_pickle=False) as grid):
        j = int(oof["best"])
        coef = oof["coef"]
        if (coef.shape != (1895+408+639, 5) or not np.array_equal(coef, grid["coef"][j])
                or not np.array_equal(raw, grid[f"v{i}"][j])):
            raise ValueError("Changed outer P grid or head")
        return coef[1895:1895+408]


def _groups_for(labels):
    norm, mi = labels.T[:2]
    other = labels[:, 2:].any(1)
    pure = norm & ~mi & ~other
    masks = _groups(labels)
    return {**{key: ("MI", pure | pos) for key, pos in zip(
                NORMAL, (mi, mi & ~other, mi & other), strict=True)},
            **{key: masks[key] for key in GROUPS if key not in NORMAL}}


def _accumulate(row, v, weight, both):
    """Positive minus negative. Keep unsupported endpoints in the reconciliation only."""
    row["mass"] += weight.sum()
    row["all_QS"] += weight @ np.column_stack((v[:, 0] + v[:, 2], v[:, 1] + v[:, 3:6].sum(1)))
    w, x = weight[both], v[both]
    row["supported"] += w.sum()
    row["sums"] += w @ x
    full, delta, shift = x[:, :2].sum(1), x[:, 2:6].sum(1), x[:, 6:].sum(1)
    mass, cond = x[:, 3], x[:, 4]
    row["moments"] += w @ np.column_stack((full*full, delta*delta, full*delta, shift*shift,
                                           delta*shift, np.abs(mass), np.abs(cond),
                                           delta > 0, shift > 0, cond > 0, full*delta < 0))


def _pairs(truth, raw, parts, valid):
    if (truth.dtype != bool or valid.dtype != bool or valid.shape != truth.shape
            or not 0 < truth.sum() < len(truth) or raw.shape != (2, len(truth))
            or parts.shape != (len(truth), len(FIELDS)) or not np.isfinite(raw).all()
            or not np.isfinite(parts).all()):
        raise ValueError("Invalid pair inputs")
    cells = {k: dict(mass=0., supported=0., all_QS=np.zeros(2), sums=np.zeros(len(FIELDS)),
                     moments=np.zeros(11)) for k in CELLS}
    pos, neg = parts[truth], parts[~truth]
    ok, nk = valid[truth], valid[~truth]
    a, b = raw[0, truth], raw[0, ~truth]
    for start, cost in _loss_blocks(truth, raw):
        delta = cost[0] - cost[1]
        near = np.abs(a[start:start+len(delta), None] - b[None]) <= LIMIT
        for key, mass in zip(CELLS, (delta, -delta, np.minimum(*cost), near * 2), strict=True):
            i, j = np.nonzero(mass > 0)
            if len(i):
                _accumulate(cells[key], pos[start+i] - neg[j], mass[i, j] / 2, ok[start+i] & nk[j])
    return cells


def _stats(row):
    mass, n = row["mass"], row["supported"]
    result = dict(mass=float(mass), supported=float(n),
                  all_QS=(row["all_QS"] / mass).round(11).tolist() if mass else None)
    if not n:
        return dict(**result, means=None, diagnostics=None)
    means = dict(zip(FIELDS, (row["sums"] / n).round(11).tolist(), strict=True))
    f2, d2, fd, z2, dz, am, ac, pd, pz, pc, opp = row["moments"] / n

    def cosine(x, y, xy):
        return round(float(np.clip(xy / np.sqrt(x * y), -1., 1.)), 10) if x and y else None

    diagnostics = dict(full_delta_cos=cosine(f2, d2, fd), delta_shift_cos=cosine(d2, z2, dz),
                       full_rms=float(np.sqrt(f2)), delta_rms=float(np.sqrt(d2)),
                       S_mass_abs=float(am), S_conditional_abs=float(ac), delta_positive=float(pd),
                       shift_positive=float(pz), conditional_positive=float(pc), opposite=float(opp))
    return dict(**result, means=means, diagnostics=diagnostics)


def _check(row, group, i, source):
    if group in NORMAL:
        keys = ("single_norm_only", "other_norm_only")
        subset = keys if group == NORMAL[0] else (keys[NORMAL.index(group)-1],)
        cells = source["cells"][i]
        for key in CELLS[:3]:
            if row[key]["mass"] != sum(cells[g]["vs"]["K"][key] for g in subset):
                raise ValueError("Pure NORM pair count drift")
    else:
        locked = source["margins"][group]["folds"][i]["margins"]
        for key, cell in row.items():
            ref = locked[key]
            if (cell["mass"] != ref["mass"] or not np.allclose(
                    cell["all_QS"], ref["mean"][3:5], rtol=0, atol=ATOL)):
                raise ValueError("Previously verified P pair margins changed")


def analyze():
    folds = {**occupancy._references(), **occupancy.locked()}
    source = dict(cells=_read("p_cells")["summary"]["folds"], margins=_read("p_margins")["groups"])
    y, fold = index()
    groups = {g: [] for g in GROUPS}
    errors = []
    for i in FOLDS:
        strips = p_shards.read((i,), fold, outer_only=True)
        labels = y[fold == i].astype(bool)
        if not np.array_equal(strips.ids, np.flatnonzero(fold == i)):
            raise ValueError("Mismatched P shard order")
        raw, _ = _load(("K", "P"), i, labels.shape, folds)
        parts, error = _parts(strips, _head(i, raw[1]))
        errors.append(error)
        for g, (target, mask) in _groups_for(labels).items():
            c = CLASSES.index(target)
            cells = _pairs(labels[mask, c], raw[:, mask, c], parts[mask, c], strips.ticks[mask] > 0)
            _check({k: _stats(v) for k, v in cells.items()}, g, i, source)
            groups[g].append(cells)

    def summary(rows):
        return {key: _stats(value) for key, value in _sum_counts(rows).items()}

    return dict(folds=list(FOLDS), max_projection_error=max(errors), near_limit=LIMIT,
                groups={k: dict(folds=[summary([r]) for r in rows], total=summary(rows))
                        for k, rows in groups.items()},
                definitions=dict(
                    source="Grouped fit only, P coefficients fixed. Positive minus negative, within one fold. "
                           "Pure NORM excludes MI, STTC, CD and HYP. Single MI excludes STTC, CD and HYP.",
                    weights="Fixed, introduced and shared are positive parts and minimum of K and P loss, "
                            "ties cost half. Near includes all K gaps within near_limit. Pool pair weights.",
                    support="mass and all_QS include all pairs for reconciliation. Means and diagnostics use "
                            "pairs with complete-window support and nonempty complements at both ends.",
                    terms="full_Q and full_S use whole-strip codes. Delta = delta_Q + S_mass + S_conditional "
                          "+ S_scale. Power change split at full conditionals, scaled by mean reciprocal norm. "
                          "Scale changes use mean powers. Shift repeats the same accounting on cyclic +40.",
                    diagnostic="Cosines of scalar margins across the weighted pairs, without centering. "
                               "Opposite counts strict sign discordance between whole and delta. "
                               "Shift uses P weights, never a separately fitted score."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("p_contrast", analyze())
    print("Verified within-fold full, local and shifted Q/S margins at fixed P weights.")
