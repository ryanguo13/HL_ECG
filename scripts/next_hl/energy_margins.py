"""Replay saved fit-fold K and O margins in original units. No fitting or selection."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import coherence, coherence_fit, constraint, fisher_pairs, k_cases, observe
from .c_cube import publish
from .k_voltage import LIMIT
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC
from .trajectory_pairs import _sum_counts

ARMS = ("O", "Oenergy", "Oshift", "Ocommon")
SUBGROUPS = ("MI_only", "STTC_MI", "HYP_no_STTC")
GROUPS = (*CLASSES, *SUBGROUPS)
CELLS = ("fixed", "introduced", "shared", "near_K")
FIELDS = ("K", "arm", "change", "new", "refit", "first", "second", "other")
ATOL = 2e-10


def _components(old, code, baseline, coef, split, blocks):
    """Columns of coef are ordered [T, new code, Hloop/r/qr] along axis zero."""
    end = split + code.shape[1]
    diff = np.vstack((coef[:split], coef[end:])) - baseline
    return np.stack([code @ coef[split:end], *(old[:, c] @ diff[c] for c in blocks)], axis=-1)


def _replay(i, y, fold, z, rows, blocks):
    """Center on this training partition. The unchanged training prior cancels."""
    train = observe.training_indices(fold, (i,))
    valid = fold == i
    t, codes = coherence_fit._features((i,), fold)
    x, extra = t[valid], z[valid]
    old = np.column_stack((x - t[train].mean(0), extra - z[train].mean(0)))
    del t
    k = k_cases._read("K", i, x, extra, rows["K"][i])
    reference = y[train].mean(0) + old @ k["coef"]
    scores, parts = {"K": k["scores"]}, {}
    errors = {"K": float(np.max(np.abs(reference - scores["K"])))}
    mask, _ = constraint.specification("K")
    for arm in ARMS:
        code = codes.pop(arm)
        current = k_cases._read(arm, i, np.column_stack((x, code[valid])), extra, rows[arm][i])
        if np.any(current["coef"][-len(mask):][~mask]) or np.any(k["coef"][-len(mask):][~mask]):
            raise ValueError("Nonzero forbidden K or O coefficient")
        scores[arm] = current["scores"]
        parts[arm] = _components(old, code[valid] - code[train].mean(0), k["coef"],
                                 current["coef"], x.shape[1], blocks)
        replay = reference + parts[arm].sum(-1)
        errors[arm] = float(np.max(np.abs(replay - scores[arm])))
    if any(not e <= ATOL for e in errors.values()):
        raise ValueError("Failed training-centered raw score replay")
    return scores, parts, errors


def _accumulate(cell, values, weight):
    """Sufficient statistics only. Each row of values is a same-fold margin."""
    new, refit = values[:, 3:5].T
    cell["mass"] += float(weight.sum())
    cell["sums"] += weight @ values
    cell["moments"] += weight @ np.column_stack((new * new, refit * refit, new * refit))
    cell["absolute"] += weight @ np.abs(values[:, 2:5])
    cell["opposite"] += float(weight @ (new * refit < 0))


def _fold(truth, raw, parts):
    """Use the saved scores for ranks. The decomposition never decides a tie."""
    if (truth.ndim != 1 or truth.dtype != bool or raw.shape != (2, len(truth))
            or parts.shape != (len(truth), 4) or not np.isfinite(raw).all()
            or not np.isfinite(parts).all()
            or not np.allclose(parts.sum(1), raw[1] - raw[0], rtol=0, atol=ATOL)):
        raise ValueError("Invalid raw scores or margin decomposition")
    values = np.column_stack((raw.T, raw[1] - raw[0], parts[:, 0], parts[:, 1:].sum(1),
                              parts[:, 1:]))
    pos, neg = values[truth], values[~truth]
    row = dict(positive=len(pos), negative=len(neg), pairs=len(pos) * len(neg),
               loss=np.zeros(2), ties=np.zeros(2, dtype=np.int64), near_net=0.)
    for key in CELLS:
        row[key] = dict(mass=0., sums=np.zeros(len(FIELDS)), moments=np.zeros(3),
                        absolute=np.zeros(3), opposite=0.)
    for start, cost in _loss_blocks(truth, raw):
        row["loss"] += cost.sum((1, 2)) / 2
        row["ties"] += (cost == 1).sum((1, 2))
        delta = cost[0] - cost[1]
        near = np.abs(pos[start:start + len(delta), 0, None] - neg[None, :, 0]) <= LIMIT
        row["near_net"] += float(delta[near].sum() / 2)
        weights = (delta, -delta, np.minimum(*cost), 2 * near)
        for key, mass in zip(CELLS, weights, strict=True):
            a, b = np.nonzero(mass > 0)
            if len(a):
                _accumulate(row[key], pos[start + a] - neg[b], mass[a, b] / 2)
    return row


def _stats(cell):
    mass = cell["mass"]
    if not mass:
        return dict(mass=0., mean=None, correlation=None, opposite=None, cancellation=None)
    mean = cell["sums"] / mass
    k, arm, change, new, refit, *old = mean
    if not np.allclose([arm - k, new + refit, new + sum(old)], change, atol=2 * ATOL, rtol=0):
        raise ValueError("Broken pair margin identity")
    xx, yy, xy = cell["moments"] / mass
    vx, vy = xx - new * new, yy - refit * refit
    corr = None
    if vx > 1e-12 * xx and vy > 1e-12 * yy:
        corr = float(np.clip((xy - new * refit) / np.sqrt(vx * vy), -1., 1.))
    net, a, b = cell["absolute"]
    cancellation = float(1 - net / (a + b)) if a + b else None
    return dict(mass=mass, mean=mean.round(10).tolist(), correlation=corr,
                opposite=cell["opposite"] / mass, cancellation=cancellation)


def _finish(row):
    fixed, introduced, shared = (row[key]["mass"] for key in CELLS[:3])
    if not np.array_equal(row["loss"], [fixed + shared, introduced + shared]):
        raise ValueError("Broken pair loss identity")
    return dict(positive=row["positive"], negative=row["negative"], pairs=row["pairs"],
                loss=row["loss"].tolist(), ties=row["ties"].tolist(),
                net_fixed=fixed - introduced, near_net=row["near_net"],
                **{key: _stats(row[key]) for key in CELLS})


def _check(row, key, arm, i, rows, published):
    table = "classes" if key in CLASSES else "groups"
    for j, name in enumerate(("K", arm)):
        lock = rows[name][i][table][key]
        if (not row["pairs"] or any(row[k] != lock[k] for k in ("positive", "negative", "pairs"))
                or any(row[k][j] != lock[k] for k in ("loss", "ties"))):
            raise ValueError("Different registered ranking or support")
    if key in SUBGROUPS:
        changes = published[key]["folds"][i]["arms"][arm]["vs"]["K"]
        if any(row[k]["mass"] != changes[k] for k in ("fixed", "introduced")):
            raise ValueError("Different registered repairs")


def _summary(rows):
    folds = [_finish(r) for r in rows]
    gain = [r["net_fixed"] / r["pairs"] for r in folds]
    near = [r["near_net"] / r["pairs"] for r in folds]
    return dict(folds=folds, total=_finish(_sum_counts(rows)), delta_auroc=gain,
                mean_delta_auroc=float(np.mean(gain)), near_delta_auroc=float(np.mean(near)))


def analyze():
    z = constraint.audited_inputs(False)
    rows = {"K": constraint.published()["folds"]["K"], **coherence.locked()}
    published = json.loads((PUBLIC / "coherence_pairs.json").read_bytes())["groups"]
    y, fold = observe.index()
    with observe.package() as mod:
        blocks = fisher_pairs._layout(mod.inference)
    data = {arm: {key: [] for key in GROUPS} for arm in ARMS}
    errors = []
    for i in FOLDS:
        scores, parts, drift = _replay(i, y, fold, z, rows, blocks)
        errors.append(drift)
        labels = y[fold == i].astype(bool)
        masks = _groups(labels) | {k: (k, np.ones(len(labels), bool)) for k in CLASSES}
        for key in GROUPS:
            target, keep = masks[key]
            c = CLASSES.index(target)
            for arm in ARMS:
                raw = np.stack([scores[name][keep, c] for name in ("K", arm)])
                row = _fold(labels[keep, c], raw, parts[arm][keep, c])
                _check(row, key, arm, i, rows, published)
                data[arm][key].append(row)
    results = {}
    for arm, groups in data.items():
        summaries = {k: _summary(v) for k, v in groups.items()}
        macro = np.mean([summaries[k]["delta_auroc"] for k in CLASSES], axis=0)
        actual = [rows[arm][i]["macro"]["auroc"] - rows["K"][i]["macro"]["auroc"] for i in FOLDS]
        if not np.allclose(macro, actual, atol=1e-14, rtol=0):
            raise ValueError("Macro-AUROC does not reconcile")
        results[arm] = dict(groups=summaries, macro_deltas=macro.tolist(),
                            mean_macro_delta=float(macro.mean()))
    return dict(held_out_fit_records=len(y), folds=list(FOLDS), max_abs_replay_error=errors,
                fields=list(FIELDS), near_limit=LIMIT, comparisons=results,
                definitions=dict(
                    scope="Fit only. Margins are positive minus negative within outer folds. Loss and "
                          "ties are ordered [K,arm]. Totals pool only within-fold pairs. Groups overlap.",
                    cells="Fixed, introduced and shared weight by the positive parts of K loss minus "
                          "arm loss, its reverse, and their minimum. A tie costs half. near_K overlaps "
                          "these cells and includes every pair with abs(K margin) <= near_limit once.",
                    means="Mass-weighted in fields order. Change equals arm minus K. New is the added "
                          "code at its fitted coefficients. Refit is the change from all old columns, "
                          "split into first and second Fisher orders and all other columns.",
                    cancellation="One minus sum(abs(change)) / sum(abs(new)+abs(refit)). Opposite is "
                                 "the fraction with strictly opposite signs. Correlation is Pearson "
                                 "between new and refit. All use cell weights. Undefined gives null.",
                    gains="Net fixed divided by all eligible pairs within each fold. near_net restricts "
                          "the numerator only. Mean gains and near_delta_auroc average folds equally. "
                          "Only the five whole classes enter macro. No deletion or causal estimate."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("energy_margins", analyze())
