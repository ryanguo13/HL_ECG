"""Check an evaluator cache and record compact, reproducible dev results."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

import numpy as np

from harness.metrics import (
    SUPERCLASS_NAMES, compute_threshold_free_metrics,
    evaluate_multilabel_predictions, tune_thresholds_f1,
)

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "name", "parent", "stage", "fit_loo_auroc", "dev_auroc", "dev_auprc",
    "dev_f1_05", "dev_f1_tuned", "deployment_bytes", "cpu_p95_ms", "weights_sha256",
)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _check_labels(y, n):
    if y.shape != (n, 5) or not np.isin(y, [0, 1]).all() or not y.any(axis=1).all():
        raise ValueError("Unexpected filtered label matrix")
    return sha256(y.astype("uint8").tobytes()).hexdigest()


def verify(run: Path, policy: Path) -> dict:
    report = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if (report["split"] != "dev" or report["n"] != 2146
            or report["classes"] != list(SUPERCLASS_NAMES)):
        raise ValueError("Expected the official Track A dev evaluation")
    for file, key in (("training.py", "training"), ("inference.py", "inference")):
        if _digest(policy / file) != report[key + "_sha256"]:
            raise ValueError(f"{file} changed since evaluation")
    for file, key in (("weights.npz", "weights"), ("inference.py", "inference")):
        if _digest(run / file) != report[key + "_sha256"]:
            raise ValueError(f"Cached {file} does not match the report")
    if sum((run / file).stat().st_size for file in (
        "inference.py", "weights.npz", "thresholds.npy"
    )) != report["deployment_bytes"]:
        raise ValueError("Deployment size mismatch")
    with np.load(run / "dev.npz", allow_pickle=False) as data:
        y, p = data["y"], data["p"]
    dev_digest = _check_labels(y, 2146)
    if dev_digest != "97bc65cce1ced8223066b89251d24e4cf6e7d62bb929f25db74c20777d396511":
        raise ValueError("Unexpected dev order")
    thresholds = np.load(run / "thresholds.npy", allow_pickle=False)
    if not np.array_equal(thresholds, tune_thresholds_f1(y, p)):
        raise ValueError("Dev thresholds do not replay")
    if evaluate_multilabel_predictions(y, p, thresholds) != report["metrics"]:
        raise ValueError("Dev metrics do not replay")
    with np.load(run / "fit_diagnostics.npz", allow_pickle=False) as data:
        target, scores = data["fit_y"], data["loo_scores"]
        fit_digest = _check_labels(target, 17072)
        if fit_digest != "6aa29f80d67ce9307bc33500aceadeb7124d35482331476f6ece27f62ef0e764":
            raise ValueError("Unexpected fit order")
        report["fit_loo"] = compute_threshold_free_metrics(target, scores)
        report["fit_selection"] = {
            name: data[name].tolist()
            for name in ("lambdas", "ratios", "losses", "best_lambda", "best_ratio", "review_lambda")
            if name in data
        }
        with np.load(run / "weights.npz", allow_pickle=False) as weights:
            has_dictionary = {"pca_whitening", "gmm_means", "gmm_vars"} <= set(weights.files)
        if has_dictionary:
            report["fit_loo_scope"] = "Ridge LOOCV conditional on the fixed fit-only PCA/GMM dictionary"
        if "review_lambda" in data:
            report["fit_loo_scope"] = "Nested leave-one-record-out with fixed ridge penalties"
    report["label_order_sha256"] = {"fit": fit_digest, "dev": dev_digest}
    report["dev_probability_sha256"] = sha256(p.astype("<f8").tobytes()).hexdigest()
    return report


def register(arena: Path, name: str, parent: str, stage: str, report: dict):
    for value in (name, parent, stage):
        if value and not re.fullmatch("[A-Za-z0-9_-]+", value):
            raise ValueError("Use simple policy and stage names")
    if not name or not stage:
        raise ValueError("A policy and stage are required")
    history = arena / "lineage.csv"
    rows = []
    if history.exists():
        with history.open(encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            if reader.fieldnames != list(FIELDS):
                raise ValueError("Unexpected lineage schema")
            rows = list(reader)
    existing = {row["name"] for row in rows}
    if name in existing or (parent and parent not in existing):
        raise ValueError("Duplicate experiment or missing parent")
    metrics = report["metrics"]
    free = metrics["threshold_free"]
    row = (name, parent, stage, report["fit_loo"]["macro_auroc"], free["macro_auroc"],
           free["macro_auprc"], metrics["at_0_5"]["f1_macro"], metrics["at_val_tuned"]["f1_macro"],
           report["deployment_bytes"], report["cpu_p95_ms"], report["weights_sha256"])
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    writer.writerow(dict(zip(FIELDS, row, strict=True)))
    output = arena / name
    output.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with (output / "metrics.json").open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(content)
    history.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Directory name in results/cache")
    parser.add_argument("policy", type=Path)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--parent", default="")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        parser.error("Invalid cache name")
    report = verify(ROOT / "results" / "cache" / args.run, args.policy)
    print(register(ROOT / "arena", args.policy.name, args.parent, args.stage, report))


if __name__ == "__main__":
    main()
