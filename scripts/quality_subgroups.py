"""Compare registered dev predictions by seed lead quality, without refitting."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import roc_auc_score

from harness.data_vault import DataVault
from harness.metrics import SUPERCLASS_NAMES
from policies.seed_v0 import inference as seed
from scripts.compare_runs import compare
from scripts.family_summary import SEED, Run, _load
from scripts.record_run import ROOT


# Zero-based dev position of the prespecified STTC miss in the seed ledger.
PROBE = 647


def _group(a: Run, b: Run, keep: np.ndarray) -> dict:
    y = a.y[keep]
    paired = compare(y, a.p[keep], b.p[keep], a.thresholds, b.thresholds)
    group = {"n": len(y), "classes": {}}
    for i, label in enumerate(SUPERCLASS_NAMES):
        positives = int(y[:, i].sum())
        counts = {"positive": positives, "negative": len(y) - positives}
        for mode, comparison in paired.items():
            row = comparison[label]
            counts[mode] = {
                "wins": len(row["wins"]), "losses": len(row["losses"]),
                "both_wrong": len(row["both_wrong"]), "both_correct": row["both_correct_count"],
            }
        group["classes"][label] = counts
    return group


def _sttc(a: Run, b: Run, keep: np.ndarray) -> dict:
    col = SUPERCLASS_NAMES.index("STTC")
    y = a.y[keep, col]
    positive = int(y.sum())
    pairs = positive * (len(y) - positive)
    before = after = delta = direction = None
    if pairs:
        before, after = (float(roc_auc_score(y, r.p[keep, col])) for r in (a, b))
        delta = after - before
        # AUC counts concordant pairs plus half the ties. Equally ranked
        # predictors can differ by one rounding bit in the ROC integration.
        direction = int(np.sign(round(2 * pairs * delta)))
    return {
        "n": len(y), "positive": positive, "negative": len(y) - positive,
        "positive_negative_pairs": pairs, "baseline": before, "challenger": after,
        "delta": delta, "direction": direction,
    }


def summarize(root: Path, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name.casefold() == SEED:
        raise ValueError("Expected a simple challenger name")
    # Replay registered class order, digests, full-dev thresholds and metrics
    # before opening the vault. No decisions are retuned within a subgroup.
    a, b = _load(root, SEED), _load(root, name)
    if sha256(Path(seed.__file__).read_bytes()).hexdigest() != a.report["inference_sha256"]:
        raise ValueError("Seed quality source differs from registered inference")
    if not np.array_equal(a.y, b.y) or not 0 <= PROBE < len(a.y):
        raise ValueError("Unaligned cached labels or missing probe")
    x, y = DataVault().load("dev")
    if not np.array_equal(y, a.y) or x.shape != (len(y), 12, 5000):
        raise ValueError("Official dev data disagree with cached label order or ECG shape")
    down = np.fromiter(((seed.quality(row)["weight"] < 1).any() for row in x), bool, len(x))
    positions = np.arange(len(y))
    full = _sttc(a, b, np.ones(len(y), dtype=bool))
    reduced = _sttc(a, b, positions != PROBE)
    directions = full["direction"], reduced["direction"]
    result = {
        "split": "dev", "n": len(y), "baseline": SEED, "challenger": name,
        "label_order_sha256": a.report["label_order_sha256"]["dev"],
        "baseline_sha256": a.report["dev_probability_sha256"],
        "challenger_sha256": b.report["dev_probability_sha256"],
        "downweighted_if": "any seed lead weight < 1",
        "threshold_rule": "p > threshold, tuned separately on full dev or fixed at 0.5",
        "groups": {"downweighted": _group(a, b, down), "full_weight": _group(a, b, ~down)},
        "sttc_auroc": {
            "all": full, "without_probe": reduced, "excluded_dev_row_zero_based": PROBE,
            "direction_changed": None if None in directions else directions[0] != directions[1],
        },
    }
    path = root / "arena" / name / "quality_groups.json"
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Conflicting quality subgroup ledger")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(content)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenger")
    print(summarize(ROOT, parser.parse_args().challenger))


if __name__ == "__main__":
    main()
