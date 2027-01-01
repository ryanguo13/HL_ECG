"""MI score changes in the locked grouped-fit AA heads. No estimation or selection."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import constraint, enrichment, enrichment_fit, nested, observe, subspace
from . import subspace_cases, subspace_fit, subspace_tie, v_projection
from .c_cube import publish
from .k_voltage import LIMIT
from .order_ledger import _read
from .overlap import _loss_blocks
from .subspace_check import H, MI, RANKS, Z


BASE = "AAmi0"
ARMS = ("AA", "AAperm", "AAhalf", "AAlow")
MODELS = (BASE, *ARMS)
CELL = (10., 10.)
GRID = constraint.GRID.index(CELL)
OLD = ("shape", "fisher", "bounded", "F", "H")
BLOCKS = (Z, slice(0, 583), slice(583, 1351), slice(1351, 1895), slice(1895, Z.start), H)
ENERGY = ("z_ms", "old_ms", "net_ms", "z_rms", "net_rms", "shared", "remaining",
          "mse_gain", "alignment", *OLD)
PAIR = (*subspace_tie.ARMS, *(arm + "." + field for arm in ARMS[:2]
                            for field in ("Z", *OLD, "abs_z", "abs_net", "opposed")))
ATOL = 2e-10


def _energy(parts, residual):
    """The first column is the new Z score. Other columns are signed old-score changes."""
    z, old = parts[:, 0], parts[:, 1:].sum(1)
    net = z + old
    size = z @ z
    rms = np.sqrt(np.mean(net**2))
    if not size > 0 or not rms > 0:
        raise ValueError("Undefined normalization for an empty score change")
    shares = -(z @ parts[:, 1:]) / size
    align = np.mean(net * residual) / rms
    gain = np.mean(net * (2 * residual - net))
    return np.array([size / len(z), np.mean(old**2), rms**2, np.sqrt(size / len(z)), rms,
                     shares.sum(), (net @ net) / size, gain, align, *shares])


def _measure(parts, residual):
    values = [_energy(p, residual) for p in parts]
    one, two = parts[:2]

    def cosine(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    return dict(energy=np.round(values, 14).tolist(),
                cosine=np.round([cosine(one[:, 0], two[:, 0]),
                                 cosine(one.sum(1), two.sum(1))], 12).tolist())


def _summary(rows):
    if [tuple(r["held"]) for r in rows] != list(observe.PARTS):
        raise ValueError("Incomplete or reordered AA partitions")
    buckets = {"train": [], "outer": [], "inner": []}
    for row in rows:
        held = row["held"]
        if set(row["values"]) != {"train", *map(str, held)}:
            raise ValueError("Unexpected holdout")
        buckets["train"].append(row["values"]["train"])
        buckets["outer" if len(held) == 1 else "inner"].extend(row["values"][str(i)] for i in held)
    summary = {}
    for key, records in buckets.items():
        a = np.asarray([r["energy"] for r in records])
        c = np.asarray([r["cosine"] for r in records])
        if (a.shape != (len(records), len(ARMS), len(ENERGY)) or not np.isfinite(a).all()
                or c.shape != (len(records), 2) or not (abs(c) <= 1).all()):
            raise ValueError("Invalid AA score table")
        z, old, net, zr, nr, shared, remaining, gain, align, *_ = np.moveaxis(a, 2, 0)
        if np.min(z) <= 0 or np.min(net) <= 0 or np.min(old) < 0:
            raise ValueError("Invalid AA energy")
        if key == "train" and (shared.min() < 0 or (shared + remaining).max() > 1 + 1e-10):
            raise ValueError("Training ridge contraction violated")
        np.testing.assert_allclose([zr**2, nr**2, z + old - 2*shared*z, remaining*z,
                                    nr*(2*align-nr), a[:, :, 9:].sum(2)],
                                   [z, net, net, net, gain, shared], rtol=0, atol=2e-13)
        summary[key] = dict(n=len(records), mean=a.mean(0).round(13).tolist(),
                            mse_improved=(gain > 0).sum(0).tolist(), cosine=c.mean(0).round(11).tolist())
    return summary


def _parts(x, w, train):
    """Check the ridge projection identity block by block in original units."""
    delta = w[:, 1:] - w[:, :1]
    if w[Z, 0].any() or w[H][351:].any():
        raise ValueError("Nonzero forbidden MI coefficient")
    parts = np.stack([x[:, s] @ delta[s] for s in BLOCKS], axis=2)
    parts -= parts[train].mean(0)
    net = parts[train].sum(2)
    error = 0.
    for s in BLOCKS[1:]:
        block = x[train, s]
        block -= block.mean(0)
        scale = np.ones(block.shape[1])
        mask = np.ones_like(delta[s], dtype=bool)
        penalty = CELL[0]
        if s == H:
            mask[351:] = False
            sd = block.std(0)
            scale = np.divide(.1, sd, out=np.zeros_like(sd), where=np.ptp(block, axis=0) > 0)
            penalty *= CELL[1]
        # The projection uses baseline minus joint weights, opposite to the margin change.
        error = max(error, v_projection._identity(block, -delta[s], net, scale, mask, penalty))
    return parts, error


def _gaps(values):
    columns = [values[:, :3]]
    for a in np.split(values[:, 3:], 2, axis=1):
        z, old = a[:, 0], a[:, 1:].sum(1)
        columns.extend((a, abs(z), abs(z + old), z * old < 0))
    return np.column_stack(columns)


def _pairs(truth, scores, parts):
    """Group raw margins by the three error bits, splitting ties into aligned halves."""
    if (truth.dtype != bool or scores.shape != (3, len(truth)) or not 0 < truth.sum() < len(truth)
            or parts.shape != (len(truth), 2, len(BLOCKS)) or not np.isfinite(scores).all()
            or not np.isfinite(parts).all()):
        raise ValueError("Invalid AA pair input")
    np.testing.assert_allclose(scores[1:] - scores[0], parts.sum(2).T, atol=ATOL, rtol=0)
    values = np.column_stack((scores.T, parts.reshape(len(truth), -1)))
    pos, neg = values[truth], values[~truth]
    totals = np.zeros((16, 1 + len(PAIR)))
    ties = np.zeros(3, dtype=np.int64)
    for start, cost in _loss_blocks(truth, scores):
        ties += (cost == 1).sum((1, 2))
        gap = pos[start:start+cost.shape[1], None, 0] - neg[None, :, 0]
        near = abs(gap) <= LIMIT
        # Only the far, unanimously correct pairs need no margin statistics.
        i, j = np.nonzero(near | cost.any(0))
        stats = _gaps(pos[start+i] - neg[j])
        layers = ((0, .5), (1, .5)) if (cost == 1).any() else ((0, 1.),)
        for layer, mass in layers:
            code = near.astype(np.uint8)
            for bad in cost:
                code = 2*code + (bad > layer)
            totals[:, 0] += mass * np.bincount(code.ravel(), minlength=16)
            chosen = code[i, j]
            for col, v in enumerate(stats.T, 1):
                totals[:, col] += mass * np.bincount(chosen, weights=v, minlength=16)
    return totals, ties


def _row(values):
    n, *sums = values
    return dict(n=float(n), mean=(np.asarray(sums)/n).round(10).tolist() if n else None)


def _pair_summary(folds):
    table = sum(folds)
    rows = {key: _row(table[i]+table[8+i]) for i, key in enumerate(subspace_tie.KEYS) if i}
    rows.update(near=_row(table[8:].sum(0)), near_correct=_row(table[8]))
    return dict(pooled=rows, near_folds=[_row(t[8:].sum(0)) for t in folds])


def _partition(held, y, fold, h, cases, groups):
    train = observe.training_indices(fold, held)
    t, f, z, _ = subspace_fit._features(held, fold)
    stamp = enrichment_fit._digest(train, y, fold, t, f, z, h, np.asarray(constraint.GRID))
    heads, bases, _, stored = subspace_fit._load(held, stamp)
    x = np.column_stack((t, f, z, h))
    del t, f, z
    w = np.column_stack([heads[k][0][GRID, :, MI] for k in MODELS])
    b = np.asarray([heads[k][1][GRID, MI] for k in MODELS])
    for j, arm in enumerate(ARMS, 1):
        u = bases[arm]
        np.testing.assert_allclose(u.T @ u, np.eye(RANKS[arm]), atol=1e-7, rtol=0)
        np.testing.assert_allclose(w[Z, j], u @ (u.T @ w[Z, j]), atol=1e-7, rtol=0)
    raw = x @ w + b
    parts, projection = _parts(x, w, train)
    error = max(abs(raw[train].mean(0) - y[train, MI].mean()).max(),
                abs(raw[:, 1:] - raw[:, :1] - parts.sum(2)).max())

    def measure(ids):
        return _measure(parts[ids].transpose(1, 0, 2), y[ids, MI] - raw[ids, 0])

    values = {"train": measure(train)}
    for i in held:
        ids = np.flatnonzero(fold == i)
        scores = np.stack([stored[i][k][GRID, :, MI] for k in MODELS])
        error = max(error, abs(scores.T - raw[ids]).max())
        values[str(i)] = measure(ids)
        if len(held) != 1:
            continue
        for k in MODELS:
            with np.load(nested.OOF / k / f"{i}.npz", allow_pickle=False) as oof:
                np.testing.assert_array_equal(oof["scores"], stored[i][k][GRID])
        labels = y[ids].astype(bool)
        masks = subspace_cases._masks(labels)
        for g in groups:
            keep = masks[g][1]
            truth = labels[keep, MI]
            totals, ties = _pairs(truth, scores[:3, keep], parts[ids[keep], :2])
            pattern = cases["groups"][g]["patterns"][i]
            row, _, _ = subspace_tie.partition(pattern, cases["models"])
            if (truth.sum(), (~truth).sum()) != (pattern["positive"], pattern["negative"]):
                raise ValueError("Changed MI support")
            np.testing.assert_array_equal(totals[:8, 0]+totals[8:, 0], [row[k] for k in subspace_tie.KEYS])
            np.testing.assert_array_equal(ties, [pattern["ties"][cases["models"].index(k)]
                                                 for k in subspace_tie.ARMS])
            groups[g].append(totals)
    if not error < ATOL:
        raise ValueError("MI score replay failed")
    return dict(held=list(held), n_train=len(train), score_error=float(error),
                projection_error=projection, values=values)


def audit():
    y, fold, h = enrichment_fit._inputs()
    enrichment.locked()
    locked = subspace.locked()
    cases = _read("subspace_cases")
    if (cases["models"] != list(subspace_cases.MODELS) or MODELS[:3] != subspace_tie.ARMS
            or any(tuple(r["chosen"]) != CELL for arm in MODELS for r in locked[arm])):
        raise ValueError("Changed AA arms or selected grid")
    rows, groups = [], {g: [] for g in subspace_tie.GROUPS}
    for held in observe.PARTS:
        row = _partition(held, y, fold, h, cases, groups)
        rows.append(row)
        print(held, "MI replay", row["score_error"], row["projection_error"], flush=True)
    return dict(split="fit", n=len(y), reference=BASE, grid=list(CELL), arms=list(ARMS),
                energy_fields=list(ENERGY), cosine_fields=["AA_AAperm_Z", "AA_AAperm_net"],
                summary=_summary(rows), partitions=rows, pair_fields=list(PAIR), near_limit=LIMIT,
                groups={g: _pair_summary(v) for g, v in groups.items()},
                definitions=dict(
                    energy="Training-centered MI scores vs AAmi0. Rows in arms order. MS = mean square. "
                           "shared = -dot(Z,old)/dot(Z,Z), split into signed shares by old block. "
                           "remaining = net_ms/z_ms. alignment = mean(AAmi0 residual * net)/net_rms. "
                           "MSE gain = AAmi0 minus arm. Mean over 15 training, 5 outer or 20 inner roles.",
                    pairs="Within outer folds, positive minus negative MI raw margin. Three scores then "
                          "signed block changes vs AAmi0 for AA and AAperm. Opposed = fraction with "
                          "Z and old total of opposite sign. Fixed/added are exclusive or shared vs AAmi0. "
                          "Ties occupy one of two aligned half-layers. Near uses absolute AAmi0 margin, "
                          "near_correct requires all three correct. Pool by pair mass."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aa_impact", audit())
