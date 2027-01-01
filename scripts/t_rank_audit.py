"""Partition registered T AUROC losses on fit conditional LOO and dev only."""

from __future__ import annotations

from hashlib import sha256
import json
from math import ceil

import numpy as np

from harness.metrics import SUPERCLASS_NAMES, compute_threshold_free_metrics
from scripts.record_run import ROOT, _check_labels
from scripts.tournament import checked_run


def counts(positive, negative):
    """Return P, N, strict inversions and ties without forming a P-by-N matrix."""
    neg = np.sort(negative)
    left = np.searchsorted(neg, positive, side="left")
    right = np.searchsorted(neg, positive, side="right")
    return len(positive), len(negative), int((len(neg) - right).sum()), int((right - left).sum())


def _stats(values, total):
    p, n, wrong, tied = values
    mass2 = wrong * 2 + tied
    all_mass2 = total[2] * 2 + total[3]
    return {
        "p": p, "n": n, "pairs": p * n, "inversions": wrong, "ties": tied,
        "rate": mass2 / (2 * p * n),
        "auc_loss": mass2 / (2 * total[0] * total[1]),
        "loss_share": mass2 / all_mass2 if all_mass2 else None,
    }


def _partition(scores, positive, negative, total):
    result = {}
    for a, av in positive.items():
        for b, bv in negative.items():
            if av.any() and bv.any():
                result[a + " vs " + b] = _stats(counts(scores[av], scores[bv]), total)
    sums = tuple(sum(row[k] for row in result.values()) for k in ("pairs", "inversions", "ties"))
    if sums != (total[0] * total[1], total[2], total[3]):
        raise ValueError("Pair partition failed to reproduce denominators, inversions or ties")
    return result


def _clinical_groups(y, c):
    """Separate mixed NORM codes from true multiple-abnormality positives."""
    positive, norm = y[:, c], y[:, 0]
    multi = y.sum(axis=1) > 1
    if c == 0:
        return ({"only": positive & ~multi, "mixed": positive & multi},
                {"one": ~positive & ~multi, "multiple": ~positive & multi})
    return ({"only": positive & ~multi, "comorbid": positive & ~norm & multi,
             "with_NORM": positive & norm},
            {"has_NORM": ~positive & norm, "no_NORM": ~positive & ~norm})


def audit_class(y, scores, c):
    if (y.ndim != 2 or y.shape[1] != len(SUPERCLASS_NAMES) or not np.isin(y, (0, 1)).all()
            or not y.any(axis=1).all() or scores.shape != (len(y),) or not np.isfinite(scores).all()):
        raise ValueError("Expected aligned diagnostic labels and finite scores")
    y = y.astype(bool, copy=False)
    positive = y[:, c]
    total = counts(scores[positive], scores[~positive])
    if not total[0] or not total[1]:
        raise ValueError("AUROC requires both classes")
    clinical = _partition(scores, *_clinical_groups(y, c), total)
    # Bottom tenth of positives and top tenth of negatives. Keep entire tie
    # groups at the boundary, then split the intersection out exactly once.
    low = np.sort(scores[positive])[ceil(total[0] / 10) - 1]
    high = np.sort(scores[~positive])[-ceil(total[1] / 10)]
    tails = _partition(scores,
                       {"low": positive & (scores <= low), "rest": positive & (scores > low)},
                       {"high": ~positive & (scores >= high), "rest": ~positive & (scores < high)},
                       total)
    tags, group = np.unique(y, axis=0, return_inverse=True)
    groups = [{}, {}]
    for i, pattern in enumerate(tags):
        label = "+".join(np.array(SUPERCLASS_NAMES)[pattern])
        groups[int(pattern[c])][label] = group == i
    exact = _partition(scores, groups[1], groups[0], total)
    return {"total": _stats(total, total), "strata": clinical, "tails": tails}, exact


def _stable(exact, totals, limit=4):
    # Exploratory display rule. No changes to scores, thresholds or models.
    def adequate(split, key):
        item = exact[split][key]
        return min(item["p"], item["n"]) >= 20 and item["rate"] > totals[split]["rate"]
    common = set(exact["fit"]) & set(exact["dev"])
    eligible = [k for k in common if all(adequate(s, k) for s in exact)]
    eligible.sort(key=lambda k: (-min(exact[s][k]["loss_share"] for s in exact), k))
    return {k: {s: exact[s][k] for s in exact} for k in eligible[:limit]}


def _verified():
    run = checked_run(ROOT, "T")
    with np.load(ROOT / "results/cache/T/fit_diagnostics.npz", allow_pickle=False) as fit:
        data = {"fit": (fit["fit_y"], fit["loo_scores"]), "dev": (run.y, run.p)}
    registered = {"fit": run.report["fit_loo"], "dev": run.report["metrics"]["threshold_free"]}
    checks = {}
    for split, (y, scores) in data.items():
        labels = _check_labels(y, 17_072 if split == "fit" else 2_146)
        if (labels != run.report["label_order_sha256"][split] or y.shape != scores.shape
                or not np.isfinite(scores).all()
                or compute_threshold_free_metrics(y, scores) != registered[split]):
            raise ValueError("Registration mismatch")
        checks[split] = {"label_sha256": labels,
                         "scores_f64_sha256": sha256(scores.astype("<f8").tobytes()).hexdigest()}
    if checks["dev"]["scores_f64_sha256"] != run.report["dev_probability_sha256"]:
        raise ValueError("Dev probability digest mismatch")
    return data, registered, checks


def audit():
    data, registered, checks = _verified()
    report = {
        "policy": "T", "fit": "conditional LOO raw scores", "dev": "Fold 9 probabilities",
        "checks": checks,
        "definitions": {
            "p_n": "Positive and negative counts. Each cell is a Cartesian product.",
            "rate": "(inversions + ties/2) / cell pairs",
            "auc_loss": "(inversions + ties/2) / all class pairs",
            "loss_share": "(inversions + ties/2) / all class (inversions + ties/2)",
            "views": "Strata and tails separately sum to the total. Never add across views.",
            "strata": "Positive only, comorbid without NORM, or with NORM vs negative by NORM flag. "
                      "For NORM, single or mixed positive vs one or multiple negative diagnoses.",
            "tails": "Low positive and high negative deciles, ceil counts, including boundary ties.",
            "exact": "Selected exact label sets only. At least 20 on each side and above class "
                     "rate in both splits. Top four by descending minimum split loss share.",
        },
        "classes": {},
    }
    for c, name in enumerate(SUPERCLASS_NAMES):
        result, exact = {}, {}
        for s, (y, scores) in data.items():
            result[s], exact[s] = audit_class(y, scores[:, c], c)
            target = registered[s]["per_class_auroc"][name]
            if abs(result[s]["total"]["auc_loss"] - (1 - target)) > 1e-12:
                raise ValueError("Loss reconstruction disagrees with T AUROC")
        result["exact"] = _stable(exact, {s: result[s]["total"] for s in data})
        report["classes"][name] = result
    return report


if __name__ == "__main__":
    path = ROOT / "arena/next/ranking.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    report = audit()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError("Ranking audit differs from the existing report")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
