"""Replay seed error/control pairs under a new audited, jointly fitted feature block."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from harness.data_vault import DataVault
from policies.interface import CLASSES
from scripts.seed_diagnostics import ROOT, _load_run


def explain_difference(names, coef, a, b, start):
    """Account for the raw score gap in disjoint blocks, before calibration."""
    contributions = (a - b) * coef
    if len(contributions) != len(names) or not 0 < start < len(names):
        raise ValueError("Unexpected feature dimensions")
    ranking = start + np.argsort(-np.abs(contributions[start:]), kind="stable")[:5]
    return {
        "seed_block_gap": float(contributions[:start].sum()),
        "added_block_gap": float(contributions[start:].sum()),
        "largest_added_terms": [
            {"feature": names[k], "error": float(a[k]), "control": float(b[k]),
             "contribution": float(contributions[k])} for k in ranking
        ],
    }


def replay(name, x, labels, seed):
    report, code, weights, y, p, t, mean, _ = _load_run(name)
    if not np.array_equal(labels, y):
        raise ValueError("Dev label order differs from the cache")
    observations = {}
    vectors = {}
    with threadpool_limits(limits=1), evaluator._modules(code) as package:
        model = package.inference.Predictor(weights)
        names = package.inference.FEATURE_NAMES
        if len(names) != len(mean):
            raise ValueError("Feature names and diagnostics disagree")
        for key, row in seed["records"].items():
            i = int(key)
            prob, _ = evaluator._predict_one(model, x[i])
            if not np.array_equal(prob, p[i]) or not np.array_equal(y[i], row["truth"]):
                raise ValueError(f"Dev order or prediction mismatch at {i}")
            sample = x[i].copy()
            sample.flags.writeable = False
            z, raw, _ = model.observe(sample)
            vectors[i] = z.copy()
            observations[key] = {
                "raw_scores": raw.tolist(), "probabilities": prob.tolist(),
                "predicted": (prob > t).astype(int).tolist(),
                "truth": row["truth"],
            }
    pairs = []
    for case in seed["cases"]:
        i, j = case["error_index"], case["control"]["dev_index"]
        c = CLASSES.index(case["class"])
        delta = explain_difference(names, weights["coef"][:, c], vectors[i], vectors[j],
                                   seed["feature_count"])
        raw_gap = observations[str(i)]["raw_scores"][c] - observations[str(j)]["raw_scores"][c]
        if not np.isclose(raw_gap, delta["seed_block_gap"] + delta["added_block_gap"], atol=1e-9, rtol=1e-9):
            raise ValueError("Linear contributions do not add up")
        pairs.append({
            "class": CLASSES[c], "kind": case["kind"], "error_index": i, "control_index": j,
            "error_fixed": bool((p[i, c] > t[c]) == y[i, c]),
            "control_lost": bool((p[j, c] > t[c]) != y[j, c]),
            "raw_gap": raw_gap, **delta,
        })
    return {
        "run": name, "weights_sha256": report["weights_sha256"], "split": "dev",
        "index_base": 0, "classes": list(CLASSES), "thresholds": t.tolist(),
        "feature_count": len(names), "pairs": pairs, "records": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    arena = ROOT / "arena"
    seed = json.loads((arena / "seed_v0/program_ledger.json").read_text(encoding="utf-8"))
    x, y = DataVault().load("dev")
    for name in args.names:
        ledger = replay(name, x, y, seed)
        folder = arena / name
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if metrics["weights_sha256"] != ledger["weights_sha256"]:
            raise ValueError("The cached run is not the registered run")
        data = json.dumps(ledger, indent=2, allow_nan=False)
        with (folder / "program_ledger.json").open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(data + "\n")
        print(name, "fixed", [p["error_index"] for p in ledger["pairs"] if p["error_fixed"]],
              "lost controls", [p["control_index"] for p in ledger["pairs"] if p["control_lost"]])


if __name__ == "__main__":
    main()
