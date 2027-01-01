"""Print the preregistered aggregate analysis after the single T evaluation.

Run with python -B -m scripts.phase5_analysis. No training, vault access,
claim creation, or file writes are available through this command.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from harness import metrics, seal
from scripts import frozen_run
from scripts.reference_pairs import HYBRID, LATE_CLASS, LATE_SCALAR, OPT12, OPT24, OPT36, reference_pairs
from scripts.tournament import ROOT, checked_run


_MYCAD = Path(r"C:\Users\jguo121\Documents\MyCAD")
_ARCHIVE = "results/cache/master_eval_probs.npz"
_SUMMARY = "results/logs/master_12_24_36_comparison.json"
# Reviewed read-only sources. Both metadata paths preserve native HDF5 key
# order. The official split appends in that order, filters empty rows in
# place, then indexes the RAM store by name with shuffle=False.
_REVIEWED = {
    "scripts/Benchmark_12_24_36/evaluation/evaluate_12_24_36_suite.py":
        "fdb495d08185af2995b6dac497f0a8db26b1478fda41a9946ac015e0e4bb1385",
    "utils/ptbxl_data.py":
        "0a4663c6d352ea69fd12578c5b4a82f17935bc14b12e7c0afbe56d86abf38ea8",
}
_SPLIT = "ptbxl_strat_fold"
_COUNTS = {"train": 17072, "val": 2146, "test": 2155}
_DEPLOYMENT = ("inference_sha256", "weights_sha256", "inference_bytes",
               "weights_bytes", "thresholds_bytes", "deployment_bytes")


def _read(path):
    if not path.is_file() or path.resolve() != path or path.is_symlink():
        raise ValueError(f"Missing or redirected file: {path}")
    return path.read_bytes()


def _verified_t():
    policy = seal.sealed_policy()
    if _read(seal.SELECTED / "fold10.claim") != (policy.digest + "\n").encode("ascii"):
        raise PermissionError("Claim does not match the current seal")
    result = frozen_run.load_result(expected_digest=policy.digest)
    dev = checked_run(ROOT, "T")
    cache = ROOT / "results/cache/T"
    for name, payload in (("inference.py", policy.source), ("weights.npz", policy.weights),
                          ("thresholds.npy", policy.thresholds)):
        if payload != _read(cache / name):
            raise ValueError(f"Sealed {name} differs from the registered T cache")
    if (any(result.summary[k] != dev.report[k] for k in _DEPLOYMENT)
            or result.summary["inference_sha256"] != sha256(policy.source).hexdigest()
            or result.summary["weights_sha256"] != sha256(policy.weights).hexdigest()
            or result.thresholds.dtype != dev.thresholds.dtype
            or not np.array_equal(result.thresholds, dev.thresholds)):
        raise ValueError("Frozen result does not match the registered T deployment")
    return policy.digest, dev, result


def _check_summary(summary):
    if (summary["splits"][_SPLIT] != _COUNTS
            or summary["class_names"] != list(metrics.SUPERCLASS_NAMES)):
        raise ValueError("Unexpected official split counts or class order")
    models = summary["models"]
    for key, mode, family, channels in (
        (OPT12, "12", "opt", 12), (OPT24, "24", "opt", 24), (OPT36, "36", "opt", 36),
        (HYBRID, "36+12+24_hybrid", "opt_hybrid_fusion", 36),
        (LATE_SCALAR, "12+24_late_scalar", "opt_late_fusion", 36),
        (LATE_CLASS, "12+24_late_per_class", "opt_late_fusion", 36),
    ):
        if key in (HYBRID, LATE_SCALAR, LATE_CLASS) and key not in models:
            continue
        model = models[key]
        if (model["key"] != key or model["split_mode"] != _SPLIT
                or model["lead_mode"] != mode or model["mask_mode"] != "beat_aligned"
                or model["family"] != family or model["enc_in"] != channels):
            raise ValueError(f"Unexpected MyCAD model or split for {key}")
    return models


def _check_points(models, references):
    verified = {}
    for key, scores in references.items():
        historical = metrics.extract_point_map(models[key]["test"])
        if len(historical) != 28 or historical.keys() != scores.keys():
            raise ValueError(f"Missing historical point estimates for {key}")
        for name, point in historical.items():
            if scores[name]["point"] != point:
                raise ValueError(f"Historical point estimate mismatch for {key} {name}")
        verified[key] = len(historical)
    return verified


def analyze():
    digest, dev, result = _verified_t()
    hashes = {"seal.sha256": digest}
    for name, expected in _REVIEWED.items():
        hashes[name] = sha256(_read(_MYCAD / name)).hexdigest()
        if hashes[name] != expected:
            raise ValueError(f"Recheck record order before using changed MyCAD source: {name}")
    raw = _read(_MYCAD / _SUMMARY)
    hashes[_SUMMARY] = sha256(raw).hexdigest()
    summary = json.loads(raw)
    models = _check_summary(summary)
    payload = _read(_MYCAD / _ARCHIVE)
    hashes[_ARCHIVE] = sha256(payload).hexdigest()
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate MyCAD archive members")
        # Let reference_pairs fetch only the official fold members by name.
        report = reference_pairs(
            archive, dev.y, dev.p, result.targets, result.probabilities, result.thresholds,
            class_names=summary["class_names"], include_b3=True,
            hybrid_weights=models.get(HYBRID, {}).get("fusion_weights_per_class"),
            late_weights={
                k: models[k].get(field) for k, field in (
                    (LATE_SCALAR, "fusion_weights"), (LATE_CLASS, "fusion_weights_per_class")
                ) if k in models
            },
        )
    report["historical_points_verified"] = _check_points(models, report["track_a"]["references"])
    fields = ("split", "n", "classes", "metrics", "cpu_p95_ms", "seal_digest", *_DEPLOYMENT)
    report["frozen_summary"] = {k: result.summary[k] for k in fields}
    report["sha256"] = hashes
    report["alignment"] = {
        "split": _SPLIT, "counts": _COUNTS,
        "order": "Native HDF5 order, empty labels filtered, no shuffle. Dev and test targets match.",
        "limitation": "No record IDs in MyCAD archive. Swaps of identically labelled rows cannot be ruled out.",
    }
    return report


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(json.dumps(analyze(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
