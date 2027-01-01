"""Paired 2×2×2 contrasts for C, computed from existing outer-fold summaries."""

from itertools import permutations

import numpy as np


# t = early negative timing (60), p = precordial transition (16),
# s = adjacent-lead synchrony (16). C0 is common to all eight designs.
_FACTORS = "tps"
_ARMS = {"": "C0", "t": "Ct", "p": "Cp", "s": "Cs", "tp": "Ctp", "ts": "Cts",
         "ps": "Cps", "tps": "C"}


def _stats(values):
    return {"mean": float(values.mean()), "positive_folds": int((values > 0).sum()),
            "folds": values.tolist()}


def _contrast(cells, factors):
    # Difference on each specified axis, then weight the remaining settings
    # equally. The last array dimension retains the five paired outer folds.
    for f in factors:
        cells = {state: cells[state | {f}] - value
                 for state, value in cells.items() if f not in state}
    return np.mean(list(cells.values()), axis=0)


def _effects(cells):
    increments = {f: [] for f in _FACTORS}
    for order in permutations(_FACTORS):
        state = frozenset()
        for f in order:
            after = state | {f}
            increments[f].append(cells[after] - cells[state])
            state = after
    shapley = {f: np.mean(steps, axis=0) for f, steps in increments.items()}
    total = cells[frozenset(_FACTORS)] - cells[frozenset()]
    if not np.allclose(sum(shapley.values()), total, atol=1e-14, rtol=0):
        raise ArithmeticError("C Shapley contributions do not sum to C minus C0")
    return {
        "total": _stats(total),
        "main": {f: _stats(_contrast(cells, f)) for f in _FACTORS},
        "interaction": {k: _stats(_contrast(cells, k)) for k in ("tp", "ts", "ps", "tps")},
        "shapley": {f: _stats(value) for f, value in shapley.items()},
    }


def effect_tables(rows):
    """Report macro AUROC, MI AUROC and negative MI_only inversion rate.

    Positive effects favor the enabled factors for all three outcomes.
    The interaction terms are unscaled differences of differences.
    """
    by_metric = {"macro": {}, "MI": {}, "MI_only": {}}
    for factors, name in _ARMS.items():
        if name not in rows or len(rows[name]) != 5:
            raise ValueError(f"{name} requires five paired folds")
        arm = rows[name]
        if any(row.get("fold", i) != i for i, row in enumerate(arm)):
            raise ValueError(f"Fold order mismatch in {name}")
        data = np.array([(r["macro"]["auroc"], r["classes"]["MI"]["auroc"],
                          r["groups"]["MI_only"]["rate"]) for r in arm], dtype=float)
        if not np.isfinite(data).all() or (data < 0).any() or (data > 1).any():
            raise ValueError(f"Invalid or undefined metrics in {name}")
        data[:, 2] *= -1
        for cells, values in zip(by_metric.values(), data.T, strict=True):
            cells[frozenset(factors)] = values
    return {metric: _effects(cells) for metric, cells in by_metric.items()}
