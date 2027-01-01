"""Audited, waveform-only Track A evaluator. The CLI evaluates fit -> dev only."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from types import ModuleType

import numpy as np
from threadpoolctl import threadpool_limits

from policies.interface import CLASSES, ECG_SHAPE, Predictor
from .audit_rules import PolicyViolation, audit_source, runtime_guard
from .data_vault import DataVault
from .metrics import evaluate_multilabel_predictions, tune_thresholds_f1
from .seal import sealed_policy

_PACKAGE = "_hl_candidate"


@dataclass(frozen=True)
class Evaluation:
    summary: dict
    probabilities: np.ndarray
    targets: np.ndarray
    thresholds: np.ndarray
    source: bytes
    weights: bytes
    fit_diagnostics: dict[str, np.ndarray]


def _numeric_arrays(values) -> dict[str, np.ndarray]:
    """Only plain numeric parameters can cross the train/inference boundary."""
    if type(values) is not dict:
        raise PolicyViolation("Expected a plain dict of numeric arrays")
    out = {}
    for key, value in values.items():
        if type(key) is not str or not re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", key):
            raise PolicyViolation("Invalid array name")
        if key in {"file", "allow_pickle"} or type(value) is not np.ndarray:
            raise PolicyViolation("Invalid parameter or unsupported array type")
        if value.dtype.kind not in "buif" or not np.isfinite(value).all():
            raise PolicyViolation("Non-finite or non-numeric array")
        a = value.astype(value.dtype.newbyteorder("<"), order="C", copy=True)
        a.flags.writeable = False
        out[key] = a
    return out


def _pack(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = BytesIO()
    np.savez_compressed(buffer, **dict(sorted(arrays.items())))
    return buffer.getvalue()


def _unpack(data: bytes) -> dict[str, np.ndarray]:
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return _numeric_arrays(dict(archive))


def _npy(a: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.save(buffer, a, allow_pickle=False)
    return buffer.getvalue()


def _compile(name: str, content: bytes):
    # The audit, execution, byte count and report all refer to one snapshot.
    source = content.decode("utf-8")
    audit_source(source, name)
    return compile(source, name, "exec", dont_inherit=True)


@contextmanager
def _modules(inference, training=None):
    """Execute only in-memory audited sources, with no package initialization."""
    if _PACKAGE in sys.modules:
        raise RuntimeError("Evaluate one candidate at a time per process")
    package = ModuleType(_PACKAGE)
    package.__path__ = []
    sys.modules[_PACKAGE] = package
    loaded = []
    try:
        with runtime_guard():
            for name, code in (("inference", inference), ("training", training)):
                if code is None:
                    continue
                module = ModuleType(f"{_PACKAGE}.{name}")
                module.__package__ = _PACKAGE
                sys.modules[module.__name__] = module
                loaded.append(module.__name__)
                setattr(package, name, module)
                exec(code, module.__dict__)
            yield package
    finally:
        for name in loaded:
            sys.modules.pop(name, None)
        sys.modules.pop(_PACKAGE, None)


def _validate_split(x, y):
    if (x.ndim != 3 or x.shape[1:] != ECG_SHAPE or not len(x)
            or x.dtype.kind != "f" or y.shape != (len(x), len(CLASSES))
            or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected floating (N,12,5000) ECGs and binary (N,5) labels")
    # Bound temporary memory even for the full fit split.
    if any(not np.isfinite(x[i:i + 128]).all() for i in range(0, len(x), 128)):
        raise ValueError("Non-finite ECG")


def _fit(vault, inference, training):
    x, y = vault.load("fit")
    _validate_split(x, y)
    x.flags.writeable = y.flags.writeable = False
    with _modules(inference, training) as package:
        params = _numeric_arrays(package.training.fit(x, y))
        diagnostics = getattr(package.training, "fit_diagnostics", None)
        observations = {} if diagnostics is None else _numeric_arrays(diagnostics())
    return _pack(params), observations


def _predict_one(model: Predictor, row):
    # No view of another record, even via ndarray.base.
    sample = row.copy(order="C")
    sample.flags.writeable = False
    start = perf_counter_ns()
    p = model.predict_proba(sample)
    elapsed = perf_counter_ns() - start
    if (type(p) is not np.ndarray or p.shape != (len(CLASSES),)
            or p.dtype.kind != "f" or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()):
        raise PolicyViolation("Expected five finite floating probabilities in [0,1]")
    return p.copy(), elapsed


def _predict(inference, weights, x):
    probabilities = np.empty((len(x), len(CLASSES)), dtype=np.float64)
    durations = np.empty(len(x), dtype=np.int64)
    for repeat in (False, True):
        params = _unpack(weights)
        with _modules(inference) as package:
            model = package.inference.Predictor(params)
            if not repeat:
                _predict_one(model, x[0])  # exclude warmup from timing
            for i in (reversed(range(len(x))) if repeat else range(len(x))):
                p, elapsed = _predict_one(model, x[i])
                if repeat:
                    if not np.array_equal(probabilities[i], p):
                        raise PolicyViolation("Inference is non-deterministic or order-dependent")
                else:
                    probabilities[i], durations[i] = p, elapsed
    return probabilities, float(np.percentile(durations, 95) / 1e6)


def _score(x, y, source, inference, weights, diagnostics, *, frozen=None):
    _validate_split(x, y)
    probabilities, p95 = _predict(inference, weights, x)
    thresholds = (tune_thresholds_f1(y, probabilities) if frozen is None
                  else np.load(BytesIO(frozen.thresholds), allow_pickle=False))
    summary = {
        "split": "dev" if frozen is None else "test",
        "n": len(y),
        "classes": list(CLASSES),
        "metrics": evaluate_multilabel_predictions(y, probabilities, thresholds),
        "cpu_p95_ms": p95,
        "inference_bytes": len(source),
        "weights_bytes": len(weights),
        "thresholds_bytes": len(_npy(thresholds) if frozen is None else frozen.thresholds),
        "inference_sha256": sha256(source).hexdigest(),
        "weights_sha256": sha256(weights).hexdigest(),
    }
    summary["deployment_bytes"] = sum(summary[k] for k in (
        "inference_bytes", "weights_bytes", "thresholds_bytes"
    ))
    if frozen is not None:
        summary["seal_digest"] = frozen.digest
    return Evaluation(summary, probabilities, y, thresholds, source, weights, diagnostics)


def evaluate_dev(policy_dir: Path, *, vault=None) -> Evaluation:
    """Train, reload from a numeric artifact and evaluate in fresh inference modules."""
    root = Path(policy_dir).resolve(strict=True)
    files = [root / name for name in ("inference.py", "training.py")]
    if any(not p.is_file() or p.resolve() != p for p in files):
        raise PolicyViolation("Expected regular training.py and inference.py")
    source, trainer = (p.read_bytes() for p in files)
    inference = _compile("inference.py", source)
    training = _compile("training.py", trainer)
    if vault is None:
        vault = DataVault()
    with threadpool_limits(limits=1):
        weights, diagnostics = _fit(vault, inference, training)
        result = _score(*vault.load("dev"), source, inference, weights, diagnostics)
    result.summary["training_sha256"] = sha256(trainer).hexdigest()
    return result


def evaluate_frozen() -> Evaluation:
    """The sole final evaluation path. No training or threshold search is possible."""
    frozen = sealed_policy()
    inference = _compile("inference.py", frozen.source)
    thresholds = np.load(BytesIO(frozen.thresholds), allow_pickle=False)
    if (not isinstance(thresholds, np.ndarray) or thresholds.shape != (len(CLASSES),)
            or thresholds.dtype.kind != "f" or not np.isfinite(thresholds).all()
            or (thresholds < 0).any() or (thresholds > 1).any()):
        raise ValueError("Invalid frozen thresholds")
    with threadpool_limits(limits=1):
        # A broken deployment must fail before consuming the one-time claim.
        _predict(inference, frozen.weights, np.zeros((1, *ECG_SHAPE), dtype=np.float32))
        x, y = DataVault().load_test_once(expected_digest=frozen.digest)
        return _score(x, y, frozen.source, inference, frozen.weights, {}, frozen=frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--save", help="New run name under results/cache/")
    args = parser.parse_args()
    if args.save and not re.fullmatch(r"[A-Za-z0-9_-]+", args.save):
        parser.error("Expected a plain run name")
    result = evaluate_dev(args.policy)
    report = json.dumps(result.summary, indent=2, allow_nan=False)
    if args.save:
        root = Path(__file__).resolve().parents[1] / "results" / "cache" / args.save
        root.mkdir(parents=True, exist_ok=False)
        (root / "summary.json").write_text(report + "\n", encoding="utf-8")
        (root / "inference.py").write_bytes(result.source)
        (root / "weights.npz").write_bytes(result.weights)
        (root / "thresholds.npy").write_bytes(_npy(result.thresholds))
        (root / "fit_diagnostics.npz").write_bytes(_pack(result.fit_diagnostics))
        np.savez_compressed(root / "dev.npz", y=result.targets, p=result.probabilities)
    print(report)


if __name__ == "__main__":
    main()
