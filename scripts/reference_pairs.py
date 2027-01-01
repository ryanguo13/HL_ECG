"""In-memory Phase 5 comparisons with the MyCAD A4b suite. No vault or file access.

The suite stores common labels in HDF5 iteration order, without record IDs.
Exact target equality is necessary but cannot detect exchanges of rows with
identical labels. Callers must establish common source order independently.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from harness import metrics


OPT12, OPT24, OPT36 = ("opt_fold10_12", "opt_fold10_24", "opt_fold10_36")
HYBRID = "opt_fold10_hybrid_3way_fusion"
LATE_SCALAR = "opt_fold10_late_fusion_scalar"
LATE_CLASS = "opt_fold10_late_fusion_per_class"
_CLASSES = metrics.SUPERCLASS_NAMES
_SEED = 2026


def _array(value, key, shape, *, labels=False, dtype=None):
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise ValueError(f"{key} must be an array of shape {shape}")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{key} must have dtype {np.dtype(dtype)}")
    if labels:
        if (value.dtype.kind not in "biuf" or not ((value == 0) | (value == 1)).all()
                or not value.any(axis=1).all()):
            raise ValueError(f"{key} must contain binary targets with no empty rows")
    elif (value.dtype.kind != "f" or not np.isfinite(value).all()
          or (value < 0).any() or (value > 1).any()):
        raise ValueError(f"{key} must contain finite probabilities in [0, 1]")
    return value


def _cached(reference, key, shape, *, labels=False):
    if key not in reference:
        raise ValueError(f"Missing reference array {key}")
    return _array(reference[key], key, shape, labels=labels, dtype=np.int8 if labels else np.float32)


def _hybrid_matrix(weights):
    # MyCAD evaluate_12_24_36_suite.py uses this order in the broadcast sum.
    if weights is None:
        raise ValueError("Missing original Hybrid weights for float64 replay")
    if not isinstance(weights, Mapping) or set(weights) != set(_CLASSES):
        raise ValueError("Invalid Hybrid weight classes")
    try:
        w = np.array([[weights[c][k] for k in ("w_36", "w_12", "w_24")] for c in _CLASSES])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid Hybrid weight fields") from exc
    if (w.shape != (len(_CLASSES), 3) or w.dtype.kind not in "fiu"
            or not np.isfinite(w).all() or (w < 0).any() or (w > 1).any()):
        raise ValueError("Invalid Hybrid weights")
    w = w.astype(np.float64)
    units = np.rint(w * 50)
    if not np.array_equal(w, units / 50) or not (units.sum(axis=1) == 50).all():
        raise ValueError("Hybrid weights must lie on the original 0.02 simplex")
    return w


def _late_weight(key, weights):
    """Retain the suite's Python scalar vs float64 vector promotion semantics."""
    try:
        pairs = [weights] if key == LATE_SCALAR else [weights[c] for c in _CLASSES]
        w = np.array([[a["w_12"], a["w_24"]] for a in pairs])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid two-way fusion weights") from exc
    if (w.shape != (len(pairs), 2) or w.dtype.kind not in "fiu" or not np.isfinite(w).all()
            or (w < 0).any() or (w > 1).any() or not np.array_equal(w, np.rint(w * 200) / 200)
            or not (np.rint(w * 200).sum(axis=1) == 200).all()):
        raise ValueError("Expected complementary weights on the 0.005 grid")
    return float(w[0, 0]) if key == LATE_SCALAR else w[:, 0].astype(np.float64)


def _baseline(reference, key, dev_y, test_y, *, components=None, hybrid_weights=None,
              late_weights=None):
    dev = _cached(reference, key + "__y_val_prob", dev_y.shape)
    test = _cached(reference, key + "__y_test_prob", test_y.shape)
    cached_thr = _cached(reference, key + "__val_tuned_thr", (len(_CLASSES),))
    if key == HYBRID:
        w = _hybrid_matrix(hybrid_weights)

        def replay(i, stored, part):
            p = (components[OPT36][i] * w[None, :, 0]
                 + components[OPT12][i] * w[None, :, 1]
                 + components[OPT24][i] * w[None, :, 2])
            if not np.array_equal(p.astype(np.float32), stored):
                raise ValueError(f"Hybrid {part} probabilities do not replay at float32 precision")
            return p

        dev, test = replay(0, dev, "dev"), replay(1, test, "test")
    elif key in (LATE_SCALAR, LATE_CLASS):
        w = _late_weight(key, late_weights)
        mixed = [w * components[OPT12][i] + (1. - w) * components[OPT24][i] for i in (0, 1)]
        for p, stored in zip(mixed, (dev, test), strict=True):
            if not np.array_equal(p.astype(np.float32), stored):
                raise ValueError("Two-way fusion probabilities do not replay at float32 precision")
        dev, test = mixed
    # Compare the stored rounding, but use the original float64 grid for >.
    thresholds = metrics.tune_thresholds_f1(dev_y, dev)
    if not np.array_equal(thresholds.astype(np.float32), cached_thr):
        raise ValueError(f"{key} dev thresholds do not replay at float32 precision")
    return dev, test, thresholds


def _summarize(y, p, thresholds, indices):
    scores = metrics.evaluate_multilabel_predictions(y, p, thresholds)
    points = metrics.extract_point_map(scores)
    draws = metrics.compute_bootstrap_draws(y, p, thresholds, indices)
    marginal = {k: metrics.summarize_marginal_ci(v, draws[k]) for k, v in points.items()}
    return marginal, draws


def _difference(a, b):
    lhs, x = a
    rhs, y = b
    return {
        "metrics": {
            k: metrics.summarize_paired_diff(lhs[k]["point"], rhs[k]["point"], x[k], y[k])
            for k in x
        },
        "n_valid_pairs": {k: int((np.isfinite(x[k]) & np.isfinite(y[k])).sum()) for k in x},
    }


def _json_safe(value):
    # Keep the harness's undefined intervals and full draw denominator.
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return None if isinstance(value, float) and not np.isfinite(value) else value


def reference_pairs(
    reference: Mapping[str, np.ndarray],
    dev_y: np.ndarray,
    dev_p: np.ndarray,
    test_y: np.ndarray,
    test_p: np.ndarray,
    thresholds: np.ndarray,
    *,
    class_names: Sequence[str],
    hybrid_weights: Mapping | None = None,
    late_weights: Mapping | None = None,
    include_b3: bool = False,
    n_bootstrap: int = 1000,
    expected_rows: tuple[int, int] = (2146, 2155),
) -> dict:
    """Compare frozen HL against A4b on shared record resamples, returning aggregates.

    Provide class_names from the MyCAD master summary and hybrid_weights from
    models[HYBRID]["fusion_weights_per_class"]. A Hybrid replay failure is
    reported separately and excludes its comparisons. Optional two-way
    fusions use the original suite weights keyed by model. Smaller expected_rows
    and n_bootstrap are for synthetic rehearsals. B3 is opt-in and separate.
    """
    if tuple(class_names) != _CLASSES:
        raise ValueError("Unexpected MyCAD class order")
    if len(expected_rows) != 2 or any(type(n) is not int or n < 1 for n in expected_rows):
        raise ValueError("Expected positive dev and test row counts")
    if type(include_b3) is not bool or type(n_bootstrap) is not int or n_bootstrap < 2:
        raise ValueError("Expected a boolean B3 option and at least two resamples")
    for name, y, p, n in (("val", dev_y, dev_p, expected_rows[0]),
                          ("test", test_y, test_p, expected_rows[1])):
        shape = (n, len(_CLASSES))
        _array(y, f"HL {name} targets", shape, labels=True)
        _array(p, f"HL {name} probabilities", shape)
        truth = _cached(reference, f"fold10__y_{name}_true", shape, labels=True)
        if not np.array_equal(y, truth):
            raise ValueError(f"{name} labels or row/column order differ")
    _array(thresholds, "HL thresholds", (len(_CLASSES),), dtype=np.float64)
    if not np.array_equal(metrics.tune_thresholds_f1(dev_y, dev_p), thresholds):
        raise ValueError("Frozen HL thresholds do not replay on dev")

    baselines = {k: _baseline(reference, k, dev_y, test_y) for k in (OPT12, OPT24, OPT36)}
    unavailable = {}
    try:
        baselines[HYBRID] = _baseline(reference, HYBRID, dev_y, test_y,
                                      components=baselines, hybrid_weights=hybrid_weights)
    except ValueError as exc:
        unavailable[HYBRID] = str(exc)
    for key, weights in (late_weights or {}).items():
        if key not in (LATE_SCALAR, LATE_CLASS):
            raise ValueError("Unknown two-way fusion")
        try:
            baselines[key] = _baseline(reference, key, dev_y, test_y,
                                       components=baselines, late_weights=weights)
        except ValueError as exc:
            unavailable[key] = str(exc)

    indices = metrics.bootstrap_indices(len(test_y), n_bootstrap, _SEED)
    hl = _summarize(test_y, test_p, thresholds, indices)
    refs = {k: _summarize(test_y, p, t, indices) for k, (_, p, t) in baselines.items()}
    result = {
        "class_names": list(_CLASSES), "n_dev": len(dev_y), "n_test": len(test_y),
        "boot_seed": _SEED, "n_bootstrap": n_bootstrap,
        "track_a": {
            "hl": hl[0], "references": {k: ref[0] for k, ref in refs.items()},
            "hl_minus_reference": {k: _difference(hl, ref) for k, ref in refs.items()},
            "unavailable": unavailable,
        },
    }
    if include_b3:
        val12, test12, _ = baselines[OPT12]
        mixed_dev = (dev_p.astype(np.float64, copy=False) + val12) / 2
        mixed_test = (test_p.astype(np.float64, copy=False) + test12) / 2
        mixed_thr = metrics.tune_thresholds_f1(dev_y, mixed_dev)
        b3 = _summarize(test_y, mixed_test, mixed_thr, indices)
        result["track_b3"] = {
            "weights": {"hl": 0.5, OPT12: 0.5}, "b3": b3[0],
            "dev_thresholds": dict(zip(_CLASSES, mixed_thr.tolist(), strict=True)),
            "b3_minus_opt_fold10_12": _difference(b3, refs[OPT12]),
            "b3_minus_hl": _difference(b3, hl),
        }
        if HYBRID in refs:
            result["track_b3"]["b3_minus_hybrid"] = _difference(b3, refs[HYBRID])
    return _json_safe(result)
