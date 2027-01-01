"""Audit old-column substitution in the saved V heads. No regression is fitted here."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, enrichment, enrichment_design, enrichment_fit as fit, nested, observe
from .c_cube import publish


ARMS = ("VnoD", "VnoR", "V", "Vraw")
CELL = (10., 10.)
BLOCKS = ("shape", "fisher", "bounded", "F", "Irel")
FIELDS = ("shared", "change_energy", "rms_change", "mse_gain", *BLOCKS)


def _identity(x, delta, change, scale, mask, penalty):
    """Check X' (h - X delta) = penalty * delta on all free, scaled coordinates."""
    if np.any(delta[~mask]) or np.any(delta[scale == 0]):
        raise ValueError("Nonzero constrained difference")
    scaled = np.divide(delta, scale[:, None], out=np.zeros_like(delta), where=scale[:, None] > 0)
    diff = scale[:, None] * (x.T @ change) - penalty * scaled
    error = float(np.max(np.abs(diff[mask])))
    if not error < 1e-7:
        raise ValueError("Saved heads fail the common-column projection identity")
    return error


def _stats(h, parts, residual):
    """Per-output contractions. Centering is always relative to the training partition."""
    projection = parts.sum(axis=2)
    change = h - projection
    size = (h * h).sum(0)
    if np.any(size <= 0):
        raise ValueError("Undefined fraction for a zero contrast")
    shares = (parts * h[..., None]).sum(0) / size[:, None]
    table = np.column_stack(((h * projection).sum(0) / size, (change * change).sum(0) / size,
                             np.sqrt((change * change).mean(0)),
                             (change * (2 * residual - change)).mean(0), shares))
    if not np.isfinite(table).all():
        raise ValueError("Invalid audited scores")
    np.testing.assert_allclose(shares.sum(1), table[:, 0], atol=1e-11, rtol=0)
    return table


def _partition(held, y, fold, z):
    train = observe.training_indices(fold, held)
    t = nested.t_matrix(held, fold)
    codes = enrichment_design.load(held, fold)
    blocks, layout = fit._basis(codes, len(y))
    stamp = fit._digest(fold, y, t, z, blocks, np.asarray(fit.GRID), *layout.values())
    grids = fit._load(held, train, stamp)
    del blocks
    x = np.column_stack((t, codes["Vfull"], z))
    del t
    x -= x[train].mean(0)
    a, b = 1895 + 408, z.shape[1]
    xtrain = x[train]
    mask, base = constraint.specification("K")
    free = np.vstack((np.ones((a, 5), dtype=bool), mask))
    sd = z[train].std(0)
    active = np.ptp(z[train], axis=0) > 0
    scale = np.r_[np.ones(a), np.divide(.1, sd, out=np.zeros(b), where=active)]
    penalty = np.vstack((np.broadcast_to(CELL[0] * base, (a, 5)), np.full((b, 5), np.prod(CELL))))
    grid = fit.GRID.index(CELL)
    full = grids["Vfull"]["coef"][grid]
    ref = y[train].mean(0) + x @ full
    replay = identity = 0.
    summary = {}
    for name in ARMS:
        w = grids[name]["coef"][grid]
        if not np.array_equal(codes[name][:, :a-1895], codes["Vfull"]):
            raise ValueError("Mismatched full-strip observations")
        delta = full - np.vstack((w[:a], w[-b:]))
        h = codes[name][:, 408:] @ w[a:-b]
        h -= h[train].mean(0)
        parts = np.stack([x[:, j:k] @ delta[j:k] for j, k in
                          ((0, 583), (583, 1351), (1351, 1895), (1895, a), (a, a+b))], axis=2)
        change = h - parts.sum(2)
        identity = max(identity, _identity(xtrain, delta, change[train], scale, free, penalty))
        record = {}
        for key, ids in [("train", train)] + [(str(i), np.flatnonzero(fold == i)) for i in held]:
            if key != "train":
                for arm, values in (("Vfull", ref), (name, ref + change)):
                    err = np.max(np.abs(values[ids] - grids[arm]["v" + key][grid]))
                    if not err < 2e-10:
                        raise ValueError("Held-out endpoint reconstruction failed")
                    replay = max(replay, float(err))
            table = _stats(h[ids], parts[ids], y[ids] - ref[ids])
            if key == "train" and (np.min(table[:, 0]) < -1e-10 or np.max(table[:, :2].sum(1)) > 1+1e-10):
                raise ValueError("Impossible ridge contraction on training rows")
            record[key] = table.round(12).tolist()
        summary[name] = record
    return dict(held=list(held), max_score_error=replay, max_projection_error=identity, arms=summary)


def summarize(rows):
    if [tuple(r["held"]) for r in rows] != list(observe.PARTS):
        raise ValueError("Incomplete grouped-fit projection audit")
    out = {}
    for arm in ARMS:
        buckets = {k: [] for k in ("train", "outer", "inner")}
        for row in rows:
            held = row["held"]
            rec = row["arms"][arm]
            if set(rec) != {"train", *map(str, held)}:
                raise ValueError("Unexpected holdout")
            buckets["train"].append(rec["train"])
            buckets["outer" if len(held) == 1 else "inner"].extend(rec[str(i)] for i in held)
        out[arm] = {}
        for bucket, measurements in buckets.items():
            tables = np.asarray(measurements)
            if tables.shape[1:] != (5, len(FIELDS)) or not np.isfinite(tables).all():
                raise ValueError("Malformed diagnostics")
            np.testing.assert_allclose(tables[:, :, 4:].sum(2), tables[:, :, 0], atol=4e-12, rtol=0)
            out[arm][bucket] = dict(mean=tables.mean(0).round(11).tolist(),
                                     mse_improved=(tables[:, :, 3] > 0).sum(0).tolist())
    return out


def audit():
    y, fold, z = fit._inputs()
    locked = enrichment.locked()
    if any(tuple(r["chosen"]) != CELL for name in (*ARMS, "Vfull") for r in locked[name]):
        raise ValueError("This analysis requires the common selected grid point")
    rows = []
    for held in observe.PARTS:
        rows.append(_partition(held, y, fold, z))
        print(held, "projection", rows[-1]["max_projection_error"], flush=True)
    return dict(classes=list(CLASSES), fields=list(FIELDS), grid=list(CELL), partitions=rows,
                summary=summarize(rows))


if __name__ == "__main__":
    with threadpool_limits(2):
        publish("v_projection", audit())
