"""Track B1/B2. Reproduce the development appendix without opening any test group."""

from __future__ import annotations

import argparse
import ast
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from harness import data_vault as vault
from harness.metrics import (SUPERCLASS_NAMES, compute_threshold_free_metrics,
                             evaluate_multilabel_predictions, tune_thresholds_f1)
from policies.track_b import beat_aligned, mask_features, ridge
from scripts.compare_runs import compare
from scripts.family_summary import FIT_SHA, DEV_SHA
from scripts.record_run import ROOT, _check_labels
from scripts.tournament import checked_run

CACHE = ROOT / "results/cache/mask_appendix"
REFERENCE = Path(r"C:\Users\jguo121\Documents\MyCAD\utils\ptbxl_data.py")
REFERENCE_SHA = "0a4663c6d352ea69fd12578c5b4a82f17935bc14b12e7c0afbe56d86abf38ea8"
SPLITS = {"fit": (17072, FIT_SHA), "dev": (2146, DEV_SHA)}


def _oracle():
    """Compile only three hash-pinned pure mask functions, never the MyCAD loader."""
    source = REFERENCE.read_bytes()
    if sha256(source).hexdigest() != REFERENCE_SHA:
        raise ValueError("Review the changed MyCAD mask source before comparing")
    tree = ast.parse(source.decode("utf-8-sig"))
    leads = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.AnnAssign) and n.target.id == "LEAD_NAMES")
    if leads != vault.LEAD_NAMES or leads != mask_features._LEADS:
        raise ValueError("Lead order differs from MyCAD")
    names = {"_clean_sorted_keypoints", "extract_lead_intervals", "build_24ch_binary_masks"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(np=np, bisect_right=bisect_right, LEAD_NAMES=leads,
                     VALID_MASK_MODES=("legacy", "beat_aligned"))
    exec(compile(tree, str(REFERENCE), "exec"), namespace)
    return namespace["build_24ch_binary_masks"]


def _validate_split(split):
    if type(split) is not str or split not in SPLITS:
        raise PermissionError("Track B masks are limited to fit and dev")


def _records(split):
    """Preserve the harness order and filtering. No user-specified record keys or files."""
    _validate_split(split)
    assets = vault._ASSETS
    vault._check_version(assets)
    codes = vault._codebook(assets)
    with h5py.File(assets.h5, "r") as h5:
        order = tuple(h5.keys())
        groups = vault._groups(assets, order)
        allowed = range(1, 9) if split == "fit" else (9,)
        for name in order:
            pid, fold = groups[name]
            if fold not in allowed:
                continue
            group = h5[name]
            y = vault._label(group, pid, codes)
            if not any(y):
                continue
            points = group["keypoints"]
            row = {}
            for lead in vault.LEAD_NAMES:
                data = points[lead]
                row[lead] = tuple(data[k][:].ravel() for k in ("QRS_on", "QRS_off", "T_off"))
            yield row, y
    vault._check_version(assets)


def _audit_row(points, reference, counts):
    mask, (n_qrs, n_stt) = beat_aligned.render(points)
    expected = reference(points, seq_len=5000, fs=500, mask_mode="beat_aligned", dtype=np.uint8)
    if not np.array_equal(mask, expected) or np.any(mask[:12] & mask[12:]):
        raise ValueError("Mask disagreement or overlap")
    counts["checked_records"] += 1
    counts["qrs"] += n_qrs
    counts["stt"] += n_stt
    for on, off, tail in points.values():
        counts["raw_t_off"] += len(tail)
        counts["mismatched_counts_leads"] += int(not len(on) == len(off) == len(tail))
    return mask


def _extract(split, reference):
    n, label_sha = SPLITS[split]
    x = np.empty((n, len(mask_features.FEATURE_NAMES)), dtype=np.float64)
    y = np.empty((n, 5), dtype=np.uint8)
    counts = dict(checked_records=0, qrs=0, stt=0, raw_t_off=0, mismatched_counts_leads=0)
    digest = sha256()
    for i, (points, target) in enumerate(_records(split)):
        mask = _audit_row(points, reference, counts)
        digest.update(mask)
        x[i] = mask_features.features(mask)
        y[i] = target
        if (i + 1) % 2000 == 0:
            print(split, i + 1, "/", n, flush=True)
    if counts["checked_records"] != n or _check_labels(y, n) != label_sha:
        raise ValueError("Unexpected label sequence or count")
    return x, y, dict(counts, mask_sha256=digest.hexdigest())


def _mask_data(split):
    _validate_split(split)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / (split + ".npz")
    n, label_sha = SPLITS[split]
    sources = {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
               for m in (beat_aligned, mask_features)}
    if not path.exists():
        x, y, audit = _extract(split, _oracle())
        audit.update(source_sha256=sources, reference_sha256=REFERENCE_SHA,
                     features_sha256=sha256(x).hexdigest(), label_sha256=label_sha)
        with path.open("xb") as fp:
            np.savez(fp, features=x, labels=y, audit=json.dumps(audit))
    with np.load(path, allow_pickle=False) as data:
        x, y, audit = data["features"], data["labels"], json.loads(data["audit"].item())
    if (x.shape != (n, len(mask_features.FEATURE_NAMES)) or x.dtype != np.float64
            or not np.isfinite(x).all() or _check_labels(y, n) != label_sha
            or audit["checked_records"] != n or audit["source_sha256"] != sources
            or audit["reference_sha256"] != REFERENCE_SHA or audit["label_sha256"] != label_sha
            or audit["features_sha256"] != sha256(x).hexdigest()):
        raise ValueError("Invalid masks cache")
    return x, y, audit


def _check_observations(split, mask_y, x, y):
    n, digest = SPLITS[split]
    if (x.shape != (n, 1895) or _check_labels(y, n) != digest
            or not np.array_equal(y, mask_y)):
        raise ValueError("T and mask splits differ")


def _local_arrays(name, **arrays):
    """Keep head parameters and row-level diagnostics local, replay on rerun."""
    path = CACHE / (name + ".npz")
    if not path.exists():
        with path.open("xb") as fp:
            np.savez(fp, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved) != set(arrays) or not all(np.array_equal(saved[k], v)
                                                for k, v in arrays.items()):
            raise ValueError(f"Cached {name} results do not reproduce")


def _score(fit, dev, y, labels, width, predictions, models):
    heads = ridge.fit_heads(fit, y, ecg_width=width)
    for name, (head, loo, selection) in heads.items():
        p = np.stack([head.probabilities(row) for row in dev])
        reverse = np.stack([head.probabilities(row) for row in dev[::-1]])
        if not np.isfinite(p).all() or not np.array_equal(p, reverse[::-1]):
            raise ValueError("Non-finite or non-reproducible predictions")
        thresholds = tune_thresholds_f1(labels, p)
        predictions[name] = p, thresholds
        _local_arrays(name, coef=head.coef, bias=head.bias, slope=head.slope, offset=head.offset,
                      loo=loo, probabilities=p, thresholds=thresholds)
        models[name] = {
            "width": fit.shape[1],
            "fit_loo": compute_threshold_free_metrics(y, loo),
            "fit_selection": selection,
            "dev_probability_sha256": sha256(p.astype("<f8").tobytes()).hexdigest(),
            "dev": evaluate_multilabel_predictions(labels, p, thresholds),
        }
        print(name, models[name]["dev"]["threshold_free"]["macro_auroc"], flush=True)


def _pair_counts(labels, before, after):
    a, threshold_a = before
    b, threshold_b = after
    raw = compare(labels, a, b, threshold_a, threshold_b)
    return {mode: {cls: {key: len(value) if isinstance(value, list) else value
                         for key, value in row.items()} for cls, row in by_class.items()}
            for mode, by_class in raw.items()}


def run():
    from scripts.transfer_appendix import load_t_features

    fit, y, fit_audit = _mask_data("fit")
    dev, labels, dev_audit = _mask_data("dev")
    baseline = checked_run(ROOT, "T")
    if not np.array_equal(labels, baseline.y):
        raise ValueError("Mask and T labels differ")
    predictions, models = {"T": (baseline.p, baseline.thresholds)}, {}
    _score(fit, dev, y, labels, 0, predictions, models)

    ecg_fit, fit_y = load_t_features("fit")
    ecg_dev, dev_y = load_t_features("dev")
    _check_observations("fit", y, ecg_fit, fit_y)
    _check_observations("dev", labels, ecg_dev, dev_y)
    _score(np.column_stack((ecg_fit, fit)), np.column_stack((ecg_dev, dev)), y, labels,
           ecg_fit.shape[1], predictions, models)
    pairs = [(a, b) for a in ("T", "B1") for b in ("B2", "B2_block")]
    pairs.append(("B2", "B2_block"))
    result = {
        "classes": SUPERCLASS_NAMES,
        "scope": "fit Folds 1-8 / dev Fold 9 only",
        "alignment": {"fit": fit_audit, "dev": dev_audit},
        "T": {key: baseline.report[key] for key in (
            "weights_sha256", "inference_sha256", "dev_probability_sha256")},
        "models": models,
        "dev_decisions": {f"{a}_to_{b}": _pair_counts(labels, predictions[a], predictions[b])
                          for a, b in pairs},
    }
    path = ROOT / "results/reports/masks.json"
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
    elif path.read_text(encoding="utf-8") != text:
        raise ValueError("Summary differs from registered appendix")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", action="store_true", help="prepare mask observations only")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.features:
            for split in SPLITS:
                print(split, _mask_data(split)[2], flush=True)
        else:
            run()
