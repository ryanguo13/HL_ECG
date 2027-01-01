"""Isolated fit-only replay of registered T. Run as a separate Python process.

This command does not fit a model, read fold observations, or export a
dictionary. Only the aggregate compatibility checks leave the process.
"""

from hashlib import sha256
import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules, _predict, _unpack
from harness.metrics import SUPERCLASS_NAMES, compute_threshold_free_metrics
from scripts.record_run import _check_labels
from .observe import assemble, encode, raw_data, t_sources
from .split import EXPECTED, PUBLIC, ROOT


def _error(name, actual, expected):
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-11, rtol=1e-11):
        raise ValueError(f"Historical T {name} mismatch")
    return float(np.max(np.abs(actual - expected)))


def _registered_fit(report, diagnostics, n, expected_digest):
    y, loo = diagnostics["fit_y"], diagnostics["loo_scores"]
    digest = _check_labels(y, n)
    if (digest != expected_digest or digest != report["label_order_sha256"]["fit"]
            or report["classes"] != list(SUPERCLASS_NAMES)):
        raise ValueError("Unexpected fit label order")
    if loo.shape != y.shape or not np.isfinite(loo).all():
        raise ValueError("Invalid fit leave-one-out scores")
    metrics = compute_threshold_free_metrics(y, loo)
    if metrics != report["fit_loo"]:
        raise ValueError("Fit leave-one-out metrics drift")
    selection = {key: diagnostics[key].tolist() for key in ("lambdas", "losses", "best_lambda")}
    if selection != report["fit_selection"]:
        raise ValueError("Historical T regularization grid drift")
    losses = diagnostics["losses"]
    best = np.flatnonzero(losses == losses.min())[-1]
    if (diagnostics["lambdas"][best] != selection["best_lambda"]
            or abs(float(np.square(y - loo).mean()) - losses[best]) > 1e-14):
        raise ValueError("Historical T selected loss mismatch")
    return {
        "n": n, "classes": list(SUPERCLASS_NAMES), "labels_sha256": digest,
        "loo_scores_sha256": sha256(loo.astype("<f8").tobytes()).hexdigest(),
        "fit_loo": metrics, "fit_loo_scope": report["fit_loo_scope"],
        "best_lambda": selection["best_lambda"], "best_loss": float(losses[best]),
    }


def _shared_leverage_error(y, loo, fitted, n):
    """Infer one h per record from its largest residual and check all outputs.

    The archive lacks hat diagonals. This tests compatibility with a shared
    ridge head without claiming to recompute h from the full design matrix.
    """
    residual = y - loo
    pivot = np.arange(len(y)), np.abs(residual).argmax(axis=1)
    if np.any(np.abs(residual[pivot]) < 1e-12):
        raise ValueError("Cannot recover shared leverage")
    h = (fitted - loo)[pivot] / residual[pivot]
    if np.any((h < 1 / n - 1e-11) | (h >= 1)):
        raise ValueError("Invalid shared leverage")
    rebuilt = y - (y - fitted) / (1 - h[:, None])
    return _error("shared leverage", rebuilt, loo)


def _compatibility(inference, training, packed, diagnostics):
    y, loo = diagnostics["fit_y"], diagnostics["loo_scores"]
    ids = np.linspace(0, len(y) - 1, 12, dtype=int)
    x = raw_data()[ids]
    x.flags.writeable = False
    weights = _unpack(packed)
    mean = diagnostics["feature_mean"]
    if mean.shape != (1895,) or weights["coef"].shape != (1895, 5):
        raise ValueError("Expected all 1,895 registered T columns")

    # The harness restores a fresh predictor for the reverse-order pass and
    # requires bitwise equality of the two single-record probability vectors.
    predicted, _ = _predict(inference, packed, x)
    with _modules(inference, training) as package:
        inf = package.inference
        predictor = inf.Predictor(weights)
        observed = [predictor.observe(row.copy()) for row in x]
        slope, offset = package.training._calibrate(loo, y)
        local = encode(inf, x, {"historical": inf.check_dictionary(weights)})
        columns = assemble(local["fixed"], local["historical"])

    # Reconstruct the original centered score without reading any archived
    # observation matrix or applying an outer-fold dictionary.
    fitted = (columns - mean) @ weights["coef"] + y.mean(axis=0)
    errors = {
        "feature": _error("feature", columns, np.stack([r[0] for r in observed])),
        "bias": _error("bias", y.mean(axis=0) - mean @ weights["coef"], weights["bias"]),
        "slope": _error("slope", slope, weights["slope"]),
        "offset": _error("offset", offset, weights["offset"]),
        "raw_score": _error("raw score", fitted, np.stack([r[1] for r in observed])),
        "probability": _error("probability", expit(fitted * slope + offset), predicted),
        "shared_leverage_loo": _shared_leverage_error(y[ids], loo[ids], fitted, len(y)),
    }
    return {
        "n": len(ids), "selection": "Equally spaced fit rows including both endpoints",
        "features": columns.shape[1], "reverse_order_bitwise_equal": True,
        "leverage_scope": "Inferred from one output per row and checked on the other four",
        "max_absolute_error": errors,
    }


def replay():
    report = json.loads((PUBLIC.parent / "T/metrics.json").read_bytes())
    cache = ROOT / "results/cache/T"
    source, trainer = t_sources()
    packed = (cache / "weights.npz").read_bytes()
    hashes = {name + "_sha256": sha256(data).hexdigest() for name, data in
              (("inference", source), ("training", trainer), ("weights", packed))}
    if any(report[key] != digest for key, digest in hashes.items()):
        raise ValueError("Historical T source or weights drift")
    diagnostics = _unpack((cache / "fit_diagnostics.npz").read_bytes())
    summary = _registered_fit(report, diagnostics, 17072, EXPECTED)
    with threadpool_limits(1):
        sample = _compatibility(_compile("inference.py", source), _compile("training.py", trainer),
                                packed, diagnostics)
    return {"policy": "T", "split": "fit", **hashes, **summary, "compatibility": sample}


if __name__ == "__main__":
    result = replay()
    target = PUBLIC / "historical.json"
    encoded = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if target.exists():
        if target.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing historical summary differs")
    else:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    print(target)
