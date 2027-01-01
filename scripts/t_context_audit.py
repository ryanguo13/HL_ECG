"""Describe full T ranking and errors within each companion-label stratum.

True companion labels are available for retrospective grouping only. No
features, threshold fitting, patient identifiers or test assets are used.
"""

import json

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from harness.metrics import SUPERCLASS_NAMES
from scripts.tournament import ROOT, checked_run


def _counts(y, p, threshold):
    positive = p > threshold
    return {"fn": int((y & ~positive).sum()), "fp": int((~y & positive).sum())}


def _row(y, p):
    positives = int(y.sum())
    return {
        "n_pos": positives,
        "n_neg": len(y) - positives,
        "auroc": float(roc_auc_score(y, p)) if 0 < positives < len(y) else None,
        "fixed_05": _counts(y, p, .5),
        "positive_le_01": int((y & (p <= .1)).sum()),
        "negative_ge_09": int((~y & (p >= .9)).sum()),
    }


def strata(y, p):
    if (y.ndim != 2 or y.shape != p.shape or y.shape[1] != len(SUPERCLASS_NAMES)
            or not np.isin(y, (0, 1)).all() or not y.any(axis=1).all()
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        raise ValueError("Expected aligned five-label targets and probabilities")
    labels = y.astype(bool)
    result = {}
    for c, name in enumerate(SUPERCLASS_NAMES):
        truth, prob = labels[:, c], p[:, c]
        result[name] = {"all": _row(truth, prob)}
        for j, other in enumerate(SUPERCLASS_NAMES):
            if j == c:
                continue
            group = labels[:, j]
            result[name][other] = {
                "absent": _row(truth[~group], prob[~group]),
                "present": _row(truth[group], prob[group]),
            }
    return result


def analyze():
    t = checked_run(ROOT, "T")
    cache = ROOT / "results/cache/T"
    with (np.load(cache / "fit_diagnostics.npz", allow_pickle=False) as fit,
          np.load(cache / "weights.npz", allow_pickle=False) as w):
        if not np.all(w["slope"] > 0):
            raise ValueError("Expected strictly increasing T calibration")
        # Diagnostic only: the calibration parameters used the entire fit LOO
        # table, so probability-based fit counts are not nested OOF estimates.
        fit_p = expit(fit["loo_scores"] * w["slope"] + w["offset"])
        fit_rows = strata(fit["fit_y"], fit_p)
    dev_rows = strata(t.y, t.p)
    for rows, ref in ((fit_rows, t.report["fit_loo"]), (dev_rows, t.report["metrics"]["threshold_free"])):
        for name, data in rows.items():
            if not np.isclose(data["all"]["auroc"], ref["per_class_auroc"][name], rtol=0, atol=1e-14):
                raise ValueError(f"{name} ranking differs from registration")
    return {"fit_conditional_loo": fit_rows, "dev": dev_rows}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
