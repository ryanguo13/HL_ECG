"""Development-only T representation, diagnostic subclass and sampling-rate checks."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import PurePosixPath

import h5py
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.audit_rules import runtime_guard
from harness import data_vault as vault
from harness import evaluate_policy as evaluator
from harness import metrics
from policies.transfer.ridge import fit_features, predict_features
from scripts.compare_runs import compare
from scripts.record_run import ROOT, _check_labels
from scripts.seed_diagnostics import _load_run
from scripts.tournament import checked_run

CACHE = ROOT / "results/cache/transfer_appendix"
SPLITS = {"fit": 17_072, "dev": 2_146}
WIDTH = 1_895
IDENTITY = {
    "weights_sha256": "d89d62afe92516c41f7fdab64d7415d02329b889552df29d25ee224cc7d0ba45",
    "inference_sha256": "14582fd0dd6f7e1f419cb486ce47979f140ba2ad3e0dca756a03c688f5d616e0",
}


def _original():
    registered = checked_run(ROOT, "T")
    summary, code, weights, y, p, t, mean, scale = _load_run("T")
    if (any(summary[k] != v or registered.report[k] != v for k, v in IDENTITY.items())
            or not all(np.array_equal(a, b) for a, b in zip((y, p, t), registered[1:]))
            or mean.shape != (WIDTH,)):
        raise ValueError("Expected the registered full T")
    return registered, code, weights, mean, scale


def _verify_matrix(split, x, y, original):
    registered, _, weights, mean, scale = original
    n = SPLITS[split]
    label_order = _check_labels(y, n)
    if (label_order != registered.report["label_order_sha256"][split]
            or x.shape != (n, WIDTH) or x.dtype != np.float64
            or not x.flags.c_contiguous or not np.isfinite(x).all()):
        raise ValueError("T observation or label order mismatch")
    if split == "fit":
        std = x.std(axis=0)
        std[np.ptp(x, axis=0) == 0] = 1
        if (not np.allclose(x.mean(axis=0), mean, rtol=1e-12, atol=1e-12)
                or not np.allclose(std, scale, rtol=1e-10, atol=1e-12)):
            raise ValueError("T fit feature summary mismatch")
    else:
        # Match T's single-record dot products, including the reduction order.
        raw = np.stack([row @ weights["coef"] + weights["bias"] for row in x])
        p = expit(raw * weights["slope"] + weights["offset"])
        if not np.array_equal(p, registered.p) or not np.array_equal(y, registered.y):
            raise ValueError("T dev probability replay mismatch")
    return {"x_sha256": sha256(x).hexdigest(), "label_order_sha256": label_order}


def _read_features(split, original):
    info = json.loads((CACHE / "t_features.json").read_text(encoding="utf-8"))
    x, y = (np.load(CACHE / f"{split}{s}.npy", mmap_mode="r", allow_pickle=False)
            for s in ("", "_y"))
    if (info["T"] != IDENTITY
            or _verify_matrix(split, np.asarray(x), y, original) != info[split]):
        raise ValueError("T feature cache integrity check failed")
    return x, y


def load_t_features(split):
    """Return verified, read-only T observations and five labels for fit or dev."""
    if type(split) is not str or split not in SPLITS:
        raise ValueError("Expected fit or dev")
    with threadpool_limits(limits=1):
        return _read_features(split, _original())


def _extract(source, split, original):
    _, code, weights, _, _ = original
    x = np.empty((SPLITS[split], WIDTH), dtype=np.float64)
    y = np.empty((len(x), 5), dtype=np.int64)
    i = 0
    for ecgs, labels in source.iter_batches(split, batch_size=128):
        evaluator._validate_split(ecgs, labels)
        j = i + len(ecgs)
        with evaluator._modules(code) as package:
            if split == "fit":
                dictionary = package.inference.check_dictionary(weights)
                x[i:j] = package.inference.features_batch(ecgs, dictionary)
            else:
                model = package.inference.Predictor(weights)
                for k, row in enumerate(ecgs, i):
                    single = row.copy(order="C")
                    single.flags.writeable = False
                    x[k] = model.observe(single)[0]
        y[i:j] = labels
        i = j
        if i % 2048 == 0 or i == len(x):
            print(f"T {split} {i}/{len(x)}", flush=True)
    if i != len(x):
        raise ValueError("Unexpected T feature count")
    return x, y


def _prepare(original):
    manifest = CACHE / "t_features.json"
    if manifest.exists():
        return
    source = vault.DataVault()
    CACHE.mkdir(exist_ok=True, parents=True)
    info = {"T": IDENTITY}
    for split in SPLITS:
        x, y = _extract(source, split, original)
        info[split] = _verify_matrix(split, x, y, original)
        for suffix, a in (("", x), ("_y", y)):
            with (CACHE / f"{split}{suffix}.npy").open("xb") as out:
                np.save(out, a, allow_pickle=False)
    with manifest.open("x", encoding="utf-8") as out:
        json.dump(info, out, indent=2)


def _taxonomy(assets):
    super_codes = vault._codebook(assets)  # verifies the SCP dictionary digest
    sub_codes, parents = {}, {}
    with assets.scp.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            code = row[""].upper()
            if code not in super_codes:
                continue
            sub, parent = row["diagnostic_subclass"], super_codes[code]
            if not sub or code in sub_codes or parents.setdefault(sub, parent) != parent:
                raise ValueError("Ambiguous diagnostic subclass")
            sub_codes[code] = sub
    if sub_codes.keys() != super_codes.keys() or len(parents) != 23:
        raise ValueError("Expected the complete 23-subclass taxonomy")
    names = tuple(sorted(parents, key=lambda s: (metrics.SUPERCLASS_NAMES.index(parents[s]), s)))
    return super_codes, sub_codes, parents, names


def _targets(h5, groups, order, taxonomy):
    """Filter by the verified grouping projection before dereferencing a record."""
    super_codes, sub_codes, parents, names = taxonomy
    result = {k: [] for k in SPLITS}
    dev_names = []
    for name in order:
        pid, fold = groups[name]
        if not 1 <= fold <= 9:
            continue
        group = h5[name]
        truth = vault._label(group, pid, super_codes)
        if not any(truth):
            continue
        subclasses = set()
        for raw in np.atleast_1d(group.attrs["label"]):
            code = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            if code.strip() in sub_codes:
                subclasses.add(sub_codes[code.strip()])
        classes = {parents[s] for s in subclasses}
        if tuple(int(c in classes) for c in metrics.SUPERCLASS_NAMES) != truth:
            raise ValueError("Diagnostic subclass projection mismatch")
        result["dev" if fold == 9 else "fit"].append([s in subclasses for s in names])
        if fold == 9:
            dev_names.append(name)
    return {k: np.asarray(rows, dtype=np.uint8) for k, rows in result.items()}, dev_names


def _dev_paths(database, dev_names):
    # Project only the file join and official fold. Independently enforce the
    # PTB-XL directory/record convention before passing paths to the WFDB reader.
    cols = ["filename_hr", "filename_lr", "strat_fold"]
    frame = pd.read_csv(database, usecols=cols, engine="c")[cols]
    files = {}
    for hr, lr, fold in frame.itertuples(index=False, name=None):
        if fold != 9:
            continue
        name = PurePosixPath(hr).name
        ecg = int(name.removesuffix("_hr"))
        target = f"records100/{ecg // 1000 * 1000:05d}/{ecg:05d}_lr"
        if name in files or name != f"{ecg:05d}_hr" or lr != target:
            raise ValueError("Unexpected 100 Hz record mapping")
        files[name] = database.parent / target
    if len(set(dev_names)) != len(dev_names) or not set(dev_names) <= files.keys():
        raise ValueError("Missing or duplicate dev record")
    return [files[name] for name in dev_names]


def _labels_and_paths(data):
    assets = vault._ASSETS
    vault._check_version(assets)
    taxonomy = _taxonomy(assets)
    with h5py.File(assets.h5, "r") as h5:
        order = tuple(h5.keys())
        groups = vault._groups(assets, order)
        labels, dev_names = _targets(h5, groups, order, taxonomy)
    vault._check_version(assets)
    _, _, parents, names = taxonomy
    projection = np.array([[parents[s] == c for c in metrics.SUPERCLASS_NAMES] for s in names])
    for split, y in labels.items():
        if (y.shape != (SPLITS[split], len(names))
                or not np.array_equal((y @ projection) > 0, data[split][1])):
            raise ValueError("Subclass order differs from T")
    return labels, names, parents, _dev_paths(assets.database, dev_names)


def _validate_header(header, basename):
    if (header.record_name != basename or header.file_name != [basename + ".dat"] * 12
            or header.fs != 100 or header.sig_len != 1000 or header.n_sig != 12
            or header.units != ["mV"] * 12
            or tuple(s.upper() for s in header.sig_name) != tuple(s.upper() for s in vault.LEAD_NAMES)):
        raise ValueError("Unexpected 100 Hz WFDB identity, rate, units, length or leads")


def _upsample(signal):
    if (signal.shape != (1000, 12) or signal.dtype.kind != "f"
            or not np.isfinite(signal).all()):
        raise ValueError("Expected one finite physical 100 Hz ECG")
    up = resample_poly(signal.astype(np.float64).T, 5, 1, axis=1, padtype="line")
    return np.ascontiguousarray(up, dtype=np.float32)


def _read_mv(path):
    import wfdb

    _validate_header(wfdb.rdheader(str(path)), path.name)
    record = wfdb.rdrecord(str(path), physical=True)
    _validate_header(record, path.name)
    return np.ascontiguousarray(record.p_signal, dtype="<f8")


def _low_rate(paths, original):
    registered, code, weights, _, _ = original
    if len(paths) != len(registered.y):
        raise ValueError("Expected a matched 100 Hz dev set")
    probs = np.empty_like(registered.p)
    digest = sha256()
    for start in range(0, len(paths), 64):
        blocks = []
        for path in paths[start:start + 64]:
            mv = _read_mv(path)
            blocks.append(_upsample(mv))
            digest.update(mv)
        with evaluator._modules(code) as package:
            model = package.inference.Predictor(weights)
            for i, row in enumerate(blocks, start):
                probs[i] = evaluator._predict_one(model, row)[0]
    return probs, digest.hexdigest()


def _pair_quality(high, low):
    # Data QA only. Use the H5 values at the nominal WFDB timestamps, without
    # filtering, re-alignment, or any change to the actual prediction inputs.
    x = high[:, ::5].astype(np.float64)
    y = low.T.astype(np.float64)
    if x.shape != (12, 1000) or y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("Invalid paired waveforms")
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    def correlation(a, b):
        rms = np.linalg.norm(a) * np.linalg.norm(b)
        if rms == 0:
            raise ValueError("Flat paired ECG")
        return float(np.sum(a * b) / rms)
    lags = (0, -1, 1, -2, 2)
    scores = [correlation(x[:, 2:-2], y[:, 2 + k:998 + k]) for k in lags]
    return (correlation(x, y), float(np.linalg.norm(y) / np.linalg.norm(x)),
            lags[int(np.argmax(scores))])


def _alignment(data):
    _, _, _, paths = _labels_and_paths(data)
    digest = sha256()
    rows = []
    for high, truth in vault.DataVault().iter_batches("dev", batch_size=64):
        i = len(rows)
        if not np.array_equal(truth, data["dev"][1][i:i + len(high)]):
            raise ValueError("Unexpected dev order for paired waveforms")
        for ecg in high:
            low = _read_mv(paths[len(rows)])
            digest.update(low)
            rows.append(_pair_quality(ecg, low))
    if len(rows) != SPLITS["dev"]:
        raise ValueError("Missing dev recordings")
    source = digest.hexdigest()
    report = ROOT / "results/reports/transfer.json"
    if report.exists():
        saved = json.loads(report.read_text(encoding="utf-8"))
        if source != saved["sampling_rate"]["input_mv_sha256"]:
            raise ValueError("WFDB input differs from the sampling-rate experiment")
    def distribution(values):
        levels = (0, 1, 5, 50, 95, 99, 100)
        return dict(zip(map(str, levels), np.percentile(values, levels).tolist()))
    corr, ratio, lags = np.asarray(rows).T
    return {"n_dev": len(rows), "input_mv_sha256": source,
            "zero_lag_correlation_percentiles": distribution(corr),
            "rms_low_over_decimated_high_percentiles": distribution(ratio),
            "best_lag_10ms_counts": {str(k): int((lags == k).sum()) for k in range(-2, 3)}}


def _subclass_report(data, labels, names, parents):
    with runtime_guard():
        model, loo, grid = fit_features(data["fit"][0], labels["fit"])
        p = predict_features(model, data["dev"][0])
    if not np.isfinite(p).all() or not np.isfinite(loo).all():
        raise ArithmeticError("Invalid subclass outputs")
    thresholds = metrics.tune_thresholds_f1(labels["dev"], p)
    return {
        "names": names, "parents": parents, "fit_selection": grid,
        "support": {k: dict(zip(names, y.sum(axis=0).tolist())) for k, y in labels.items()},
        "target_sha256": {k: sha256(y).hexdigest() for k, y in labels.items()},
        "constant_calibrations": [s for s, slope in zip(names, model["slope"]) if slope == 0],
        "fit_conditional_loo": metrics.compute_threshold_free_metrics(labels["fit"], loo, names),
        "dev": metrics.evaluate_multilabel_predictions(labels["dev"], p, thresholds, names),
        "dev_probability_sha256": sha256(p).hexdigest(),
    }


def _rate_report(registered, probs, source_digest):
    y, baseline, t = registered.y, registered.p, registered.thresholds
    paired = metrics.paired_bootstrap(y, probs, baseline, t, t, n_bootstrap=1000, boot_seed=2026)
    decisions = compare(y, baseline, probs, t, t)
    counts = {
        mode: {name: {key: len(value) if isinstance(value, list) else value
                      for key, value in row.items()} for name, row in rows.items()}
        for mode, rows in decisions.items()
    }
    keys = ("macro_auroc", "macro_auprc", "f1_macro_at_0_5", "f1_macro_at_val_tuned")
    return {
        "input_mv_sha256": source_digest, "dev_probability_sha256": sha256(probs).hexdigest(),
        "dev_100hz": metrics.evaluate_multilabel_predictions(y, probs, t),
        "dev_500hz": registered.report["metrics"],
        "paired_100_minus_500": {
            "n_bootstrap": paired["n_bootstrap"], "boot_seed": paired["boot_seed"],
            "metrics": {k: {**paired["metrics"][k], "n_valid": paired["n_valid_pairs"][k]}
                        for k in keys},
        },
        "changes_from_500hz": counts,
    }


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and np.isnan(value):
        return None  # no positive or no negative example in a class
    return value


def _report(data, original):
    labels, names, parents, paths = _labels_and_paths(data)
    print("Validated matched diagnostic targets and 100 Hz dev paths", flush=True)
    sub = _subclass_report(data, labels, names, parents)
    print("Subclass dev AUROC", sub["dev"]["threshold_free"]["macro_auroc"], flush=True)
    probs, source_digest = _low_rate(paths, original)
    print("Evaluated 100 Hz dev, pairing with original T", flush=True)
    rate = _rate_report(original[0], probs, source_digest)
    print("100 Hz dev AUROC", rate["dev_100hz"]["threshold_free"]["macro_auroc"], flush=True)
    report = {
        "split_sizes": SPLITS, "T_observations": json.loads(
            (CACHE / "t_features.json").read_text(encoding="utf-8")),
        "subclasses": sub, "sampling_rate": rate,
    }
    return _json_safe(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--features", action="store_true", help="Only prepare/verify T features")
    mode.add_argument("--alignment", action="store_true", help="Check dev waveform pairing only")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        original = _original()
        _prepare(original)
        data = {split: _read_features(split, original) for split in SPLITS}
        if args.features:
            return
        report = _alignment(data) if args.alignment else _report(data, original)
        name = "transfer_alignment.json" if args.alignment else "transfer.json"
        path = ROOT / "results/reports" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        content = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError("Transfer report does not reproduce")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as out:
                out.write(content)


if __name__ == "__main__":
    main()
