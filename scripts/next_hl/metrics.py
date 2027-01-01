"""Paired, aggregate-only diagnostics for one aligned outer validation fold."""

import numpy as np
from sklearn.metrics import average_precision_score

from harness.metrics import SUPERCLASS_NAMES


def _groups(y):
    """Each mask selects the union of the prescribed positive and negative sets."""
    norm, mi, sttc, cd, hyp = y.T
    other = y[:, 1:].sum(axis=1) > 1
    return {
        "HYP_CD": ("HYP", cd),
        "HYP_no_STTC": ("HYP", ~sttc),
        "STTC_MI": ("STTC", mi),
        "STTC_no_MI": ("STTC", ~mi),
        # For these three comparisons, all target negatives without NORM
        # are eligible. Only the positive side has a multiplicity condition.
        "HYP_other": ("HYP", ~norm & (~hyp | other)),
        "MI_only": ("MI", ~norm & (~mi | ~other)),
        "CD_other": ("CD", ~norm & (~cd | other)),
    }


def _decisions(truth, base_prob, prob):
    before = (base_prob > 0.5) != truth
    after = (prob > 0.5) != truth
    return {
        "base_fp": int((before & ~truth).sum()), "fp": int((after & ~truth).sum()),
        "base_fn": int((before & truth).sum()), "fn": int((after & truth).sum()),
        "wins": int((before & ~after).sum()), "losses": int((~before & after).sum()),
        "both_wrong": int((before & after).sum()),
    }


def _rank_counts(truth, values):
    """Twice the loss is an integer. Count ties and calibration changes exactly."""
    pos, neg = values[:, truth], values[:, ~truth]
    total = np.zeros(4, dtype=np.int64)
    ties = np.zeros(4, dtype=np.int64)
    changed = np.zeros(2, dtype=np.int64)
    shared = 0
    # Compare aligned pairs on the two raw and two calibrated score vectors.
    # Keep at most 64 positives in memory per comparison, even for a full fold.
    for start in range(0, pos.shape[1], 64):
        p = pos[:, start:start + 64, None]
        n = neg[:, None, :]
        cost = (p < n).astype(np.int8)
        cost += p <= n
        total += cost.sum(axis=(1, 2))
        ties += (cost == 1).sum(axis=(1, 2))
        changed += (cost[:2] != cost[2:]).sum(axis=(1, 2))
        shared += int(np.minimum(cost[0], cost[1]).sum())
    return (total / 2).tolist(), ties.tolist(), changed.tolist(), shared / 2


def _row(truth, values):
    positive = int(truth.sum())
    negative = len(truth) - positive
    pairs = positive * negative
    loss, ties, changed, shared = _rank_counts(truth, values)
    row = {
        "positive": positive, "negative": negative, "pairs": pairs,
        "base_loss": loss[0], "loss": loss[1], "shared": shared,
        "fixed": loss[0] - shared, "introduced": loss[1] - shared,
        "base_rate": loss[0] / pairs if pairs else None,
        "rate": loss[1] / pairs if pairs else None,
        "delta_rate": (loss[1] - loss[0]) / pairs if pairs else None,
        **_decisions(truth, values[2], values[3]),
    }
    # Match the harness's average precision convention for constant columns.
    for i, prefix in enumerate(("base_", "", "base_prob_", "prob_")):
        row[prefix + "ties"] = ties[i]
        row[prefix + "auroc"] = 1 - loss[i] / pairs if pairs else None
        row[prefix + "auprc"] = float(average_precision_score(truth, values[i])) if positive else None
    for i, prefix in enumerate(("base_", "")):
        row[prefix + "prob_zero"] = int((values[i + 2] == 0).sum())
        row[prefix + "prob_one"] = int((values[i + 2] == 1).sum())
        row[prefix + "calibration_changed_pairs"] = changed[i]
        row[prefix + "calibration_delta_auroc"] = (loss[i] - loss[i + 2]) / pairs if pairs else None
    for prefix in ("", "prob_"):
        for name in ("auroc", "auprc"):
            key = prefix + name
            row["delta_" + key] = row[key] - row["base_" + key] if row[key] is not None else None
    return row


def compare(y, base_scores, base_prob, scores, prob):
    """Compare a candidate against T, with all deltas defined as candidate minus T.

    Raw scores define the primary ranking. The prob_ fields use calibrated
    probabilities. A group lacking positive or negative support has no AUROC
    or inversion rate. Only the five full class rows contribute to the macro.
    """
    y = np.asarray(y)
    if (y.ndim != 2 or not len(y) or y.shape[1] != len(SUPERCLASS_NAMES)
            or y.dtype.kind not in "buif" or not np.isin(y, (0, 1)).all()
            or not y.any(axis=1).all()):
        raise ValueError("Expected nonempty binary diagnostic labels (n, 5)")
    y = y.astype(bool, copy=False)
    arrays = tuple(np.asarray(a) for a in (base_scores, scores, base_prob, prob))
    if any(a.shape != y.shape or a.dtype.kind not in "buif" or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected aligned finite scores and probabilities")
    values = np.stack(arrays)
    if np.any((values[2:] < 0) | (values[2:] > 1)):
        raise ValueError("Probabilities must lie in [0, 1]")
    classes = {name: _row(y[:, j], values[:, :, j]) for j, name in enumerate(SUPERCLASS_NAMES)}
    groups = {}
    for key, (name, mask) in _groups(y).items():
        j = SUPERCLASS_NAMES.index(name)
        groups[key] = _row(y[mask, j], values[:, :, j][:, mask])
    valid = [r for r in classes.values() if r["pairs"]]
    macro = {}
    for metric in ("auroc", "auprc", "prob_auroc", "prob_auprc", "calibration_delta_auroc"):
        for prefix in ("base_", "", "delta_"):
            if metric == "calibration_delta_auroc" and prefix == "delta_":
                continue
            key = prefix + metric
            macro[key] = float(np.mean([r[key] for r in valid])) if valid else None
    return {
        "n": len(y), "classes": classes, "groups": groups, "macro": macro,
        "decisions": _decisions(y, values[2], values[3]),
    }
