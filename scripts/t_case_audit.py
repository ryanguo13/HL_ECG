"""Replay full T's registered development predictions and audit ten matched errors."""

from __future__ import annotations

from hashlib import sha256
import json
import math

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from harness.metrics import SUPERCLASS_NAMES
from scripts.seed_diagnostics import _load_run
from scripts.tournament import ROOT, checked_run
from scripts.transfer_appendix import load_t_features

OUTPUT = ROOT / "arena/next/cases.json"
WIDTHS = {"wave": 108, "spectrum": 120, "correlation": 66, "morphology": 289,
          "fv_mean": 384, "fv_variance": 384, "odd": 272, "even": 272}
OBSERVATIONS = (
    "f3.anchor_missing", "f3.anchors_per_10", "f3.rr_s", "f3.qrs_100ms",
    "f3.cornell_2mv", "f3.sokolow_lyon_3mv", "f3.voltage_strain",
    "f3.poor_r_progression", "f3.inferior.q_pair", "f3.anterior.q_pair",
    "f3.lateral.st_down_pair", "f3.lateral.t_inv_pair", "f3.qrst_angle_90deg",
)


def _blocks(names):
    groups = {name: [] for name in WIDTHS}
    prefixes = {"f3.": "morphology", "fv.mean.": "fv_mean", "fv.variance.": "fv_variance",
                "t.odd.": "odd", "t.even.": "even", "corr.": "correlation"}
    for j, key in enumerate(names):
        group = next((label for prefix, label in prefixes.items() if key.startswith(prefix)), None)
        if group is None:
            lead, field = key.split(".", 1)
            if lead not in ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3",
                            "V4", "V5", "V6"):
                raise ValueError("Unexpected T lead")
            group = "spectrum" if field.startswith("log_power_") else "wave"
        groups[group].append(j)
    if len(set(names)) != len(names) or {k: len(v) for k, v in groups.items()} != WIDTHS:
        raise ValueError("Expected the eight disjoint full T blocks")
    return groups


def _representative(y, p, threshold, kind):
    error = (p > threshold) != y
    indices = np.flatnonzero(error & (y == (kind == "FN")))
    if not len(indices):
        raise ValueError("No errors in this category")
    margins = np.abs(p[indices] - threshold)
    median = float(np.median(margins))
    return int(indices[np.argmin(np.abs(margins - median))]), len(indices), median


def _nearest(z, i, allowed):
    candidates = np.flatnonzero(allowed)
    if not len(candidates) or allowed[i]:
        raise ValueError("Expected a nonempty comparator pool excluding the error")
    distances = np.sqrt(np.square(z[candidates] - z[i]).mean(axis=1))
    k = int(np.argmin(distances))
    return int(candidates[k]), float(distances[k])


def _contributions(difference, coef, blocks, expected):
    terms = difference * coef
    result = {k: float(terms[indices].sum()) for k, indices in blocks.items()}
    if not math.isclose(math.fsum(result.values()), expected, rel_tol=0., abs_tol=1e-10):
        raise ValueError("Block contributions do not reconstruct the raw score gap")
    return result


def _replay(x, w, p, thresholds):
    if (not np.all(w["slope"] > 0) or not np.all((0 < thresholds) & (thresholds < 1))):
        raise ValueError("Calibration must be invertible for every threshold")
    raw = np.stack([row @ w["coef"] + w["bias"] for row in x])
    cutoff = (logit(thresholds) - w["offset"]) / w["slope"]
    if (not np.array_equal(expit(raw * w["slope"] + w["offset"]), p)
            or not np.array_equal(raw > cutoff, p > thresholds)):
        raise ValueError("T replay or inverse threshold mismatch")
    return raw, cutoff


def audit():
    run = checked_run(ROOT, "T")
    x, y = load_t_features("dev")
    _, code, w, _, _, _, mean, scale = _load_run("T")
    if not np.array_equal(y, run.y):
        raise ValueError("Dev truth differs from registered T")
    with evaluator._modules(code) as package:
        names = tuple(package.inference.FEATURE_NAMES)
    blocks = _blocks(names)
    observed = {name: names.index(name) for name in OBSERVATIONS}
    p, thresholds = run.p, run.thresholds
    raw, cutoff = _replay(x, w, p, thresholds)
    baseline = mean @ w["coef"] + w["bias"]
    z = (np.asarray(x) - mean) / scale
    records, cases = {}, []

    def remember(i):
        records[str(i)] = {
            "truth": y[i].astype(int).tolist(), "raw": raw[i].tolist(), "probability": p[i].tolist(),
            "predicted": (p[i] > thresholds).astype(int).tolist(),
            "observations": {key: float(x[i, j]) for key, j in observed.items()},
        }

    for c, label in enumerate(SUPERCLASS_NAMES):
        correct = (p[:, c] > thresholds[c]) == y[:, c]
        coef = w["coef"][:, c]
        for kind in ("FN", "FP"):
            i, size, median = _representative(y[:, c], p[:, c], thresholds[c], kind)
            remember(i)
            center = float(baseline[c] - cutoff[c])
            margin = float(raw[i, c] - cutoff[c])
            case = {
                "class": label, "kind": kind, "error_index": i, "error_pool": size,
                "median_abs_probability_margin": median,
                "probability_margin": float(p[i, c] - thresholds[c]),
                "raw_margin": margin, "fit_mean_minus_cutoff": center,
                "centered_blocks": _contributions(x[i] - mean, coef, blocks, margin - center),
            }
            for role, same in (("same_truth", True), ("opposite_truth", False)):
                pool = correct & ((y[:, c] == y[i, c]) == same)
                j, distance = _nearest(z, i, pool)
                remember(j)
                gap = float(raw[i, c] - raw[j, c])
                case[role] = {
                    "dev_index": j, "pool": int(pool.sum()), "distance": distance,
                    "probability_gap": float(p[i, c] - p[j, c]), "raw_gap": gap,
                    "blocks": _contributions(x[i] - x[j], coef, blocks, gap),
                }
            cases.append(case)
    return {
        "run": "T", "split": "dev", "fold": 9, "index_base": 0, "n": len(x),
        "classes": list(SUPERCLASS_NAMES),
        "source": {k: run.report[k] for k in (
            "inference_sha256", "weights_sha256", "dev_probability_sha256")},
        "features_sha256": sha256(x).hexdigest(), "widths": WIDTHS,
        "thresholds": thresholds.tolist(), "raw_cutoffs": cutoff.tolist(),
        "slope": w["slope"].tolist(), "offset": w["offset"].tolist(),
        "selection": "Closest |p-threshold| to the median for each class and error type.",
        "neighbors": "Correct for this label. RMS over all T columns standardized with fit statistics.",
        "ties": "Smallest zero-based dev index.",
        "direction": "Error minus neighbor. Centered blocks use error minus the fit feature mean.",
        "cases": cases, "records": records,
    }


def main():
    with threadpool_limits(limits=1):
        result = audit()
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    if OUTPUT.exists():
        if OUTPUT.read_text(encoding="utf-8") != text:
            raise ValueError("Registered T case ledger did not replay")
    else:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
    print(len(result["cases"]), "cases,", len(result["records"]), "distinct dev rows")


if __name__ == "__main__":
    main()
