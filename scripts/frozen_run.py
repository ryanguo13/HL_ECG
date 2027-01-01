"""Rehearse locally with python -B -m scripts.frozen_run.

Only --execute followed by the exact SHA-256 of seal.sha256 requests the
one-shot evaluation. Never retry a consumed claim. Preserve any partial file
for recovery if the process fails between evaluation and publication.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from harness import evaluate_policy, seal
from harness.metrics import SUPERCLASS_NAMES, evaluate_multilabel_predictions


ROOT = Path(__file__).resolve().parents[1]
_SHAPE = (2155, len(SUPERCLASS_NAMES))
_HEX = re.compile("[0-9a-f]{64}")
_REHEARSAL = sha256(b"synthetic persistence rehearsal").hexdigest()


@dataclass(frozen=True)
class FrozenResult:
    targets: np.ndarray
    probabilities: np.ndarray
    thresholds: np.ndarray
    summary: dict


def _destination() -> Path:
    return ROOT / "results" / "cache" / "frozen_run" / "result.npz"


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _checksum(summary, *arrays) -> str:
    # Even a joint permutation of labels and probabilities preserves scores.
    digest = sha256(_json(summary).encode("utf-8"))
    for a in arrays:
        digest.update(f"{a.dtype.str} {a.shape}\n".encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def _validate(result: FrozenResult, expected_digest: str | None) -> None:
    y, p, t = result.targets, result.probabilities, result.thresholds
    if (y.shape != _SHAPE or y.dtype.kind not in "bui" or not np.isin(y, [0, 1]).all()
            or not y.any(axis=1).all()):
        raise ValueError("Invalid frozen targets")
    if p.shape != _SHAPE or t.shape != (_SHAPE[1],):
        raise ValueError("Unexpected probability or threshold shape")
    for a in (p, t):
        if a.dtype.kind != "f" or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError("Invalid frozen probabilities or thresholds")
    s = result.summary
    if (s.get("split") != "test" or type(s.get("n")) is not int or s["n"] != len(y)
            or s.get("classes") != list(SUPERCLASS_NAMES)):
        raise ValueError("Invalid split, record count or class order")
    for name in ("seal_digest", "inference_sha256", "weights_sha256"):
        if not isinstance(s.get(name), str) or not _HEX.fullmatch(s[name]):
            raise ValueError(f"Invalid {name}")
    if expected_digest is not None and s["seal_digest"] != expected_digest:
        raise ValueError("Unexpected result seal digest")
    sizes = [s.get(k + "_bytes") for k in ("inference", "weights", "thresholds", "deployment")]
    if any(type(v) is not int or v <= 0 for v in sizes) or sum(sizes[:3]) != sizes[3]:
        raise ValueError("Invalid deployment byte counts")
    latency = s.get("cpu_p95_ms")
    if type(latency) not in (int, float) or not np.isfinite(latency) or latency < 0:
        raise ValueError("Invalid latency")
    if _json(s.get("metrics")) != _json(evaluate_multilabel_predictions(y, p, t)):
        raise ValueError("Frozen metrics disagree with the stored arrays")


def load_result(path: Path | None = None, *, expected_digest: str | None = None) -> FrozenResult:
    """Read an existing archive without acquiring the test claim or loading a policy."""
    path = _destination() if path is None else Path(path)
    if path.is_symlink() or path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("Missing or redirected frozen result")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != ["p", "summary_json", "thresholds", "y"]:
            raise ValueError("Invalid result archive members")
        y, p, t, raw = (archive[k] for k in ("y", "p", "thresholds", "summary_json"))
    if raw.ndim or raw.dtype.kind != "U":
        raise ValueError("Expected scalar JSON text")
    summary = json.loads(raw.item())
    if not isinstance(summary, dict) or summary.pop("archive_sha256", None) != _checksum(summary, y, p, t):
        raise ValueError("Frozen archive checksum mismatch")
    result = FrozenResult(y, p, t, summary)
    _validate(result, expected_digest)
    for array in (y, p, t):
        array.flags.writeable = False
    return result


def _publish(partial: Path, path: Path) -> None:
    if os.name == "nt":
        partial.rename(path)  # Windows rename fails if the destination exists.
    else:
        # POSIX rename would replace an existing file. Link atomically instead.
        os.link(partial, path)
        partial.unlink()
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _capture(path: Path, expected_digest: str, produce) -> FrozenResult:
    if os.path.lexists(path):
        raise FileExistsError(path)
    partial = path.with_suffix(".partial")
    # Reserve the actual output handle before the producer can consume a claim.
    with partial.open("xb") as stream:
        result = produce()
        y, p, t = result.targets, result.probabilities, result.thresholds
        # Preserve even a non-finite metric as diagnostic text. Only reject it
        # on readback, after the one-shot arrays are durably published.
        summary = json.loads(json.dumps(result.summary), parse_constant=str)
        summary["archive_sha256"] = _checksum(summary, y, p, t)
        np.savez(stream, y=y, p=p, thresholds=t, summary_json=_json(summary), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    _publish(partial, path)
    return load_result(path, expected_digest=expected_digest)


def _synthetic() -> FrozenResult:
    rng = np.random.default_rng(2026)
    y = rng.integers(0, 2, size=_SHAPE, dtype=np.int64)
    y[~y.any(axis=1), 0] = 1
    p = rng.random(_SHAPE)
    t = rng.uniform(0.25, 0.75, size=_SHAPE[1])
    summary = {
        "split": "test", "n": len(y), "classes": list(SUPERCLASS_NAMES),
        "seal_digest": _REHEARSAL, "cpu_p95_ms": 0.0,
        "inference_sha256": sha256(b"x").hexdigest(), "weights_sha256": sha256(b"y").hexdigest(),
        "inference_bytes": 1, "weights_bytes": 1, "thresholds_bytes": t.nbytes + 128,
        "deployment_bytes": t.nbytes + 130, "metrics": evaluate_multilabel_predictions(y, p, t),
    }
    return FrozenResult(y, p, t, summary)


def _rehearse(directory: Path | None = None) -> None:
    with TemporaryDirectory(dir=directory, prefix="hl-ecg-probe-") as tmp:
        _capture(Path(tmp) / "probe.npz", _REHEARSAL, _synthetic)


def _require_digest(expected: str) -> None:
    if not _HEX.fullmatch(expected) or seal.require_seal() != expected:
        raise PermissionError("Expected the exact SHA-256 digest of seal.sha256")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", metavar="SHA256", help="Consume the single frozen evaluation")
    expected = parser.parse_args(argv).execute
    if expected is None:
        _rehearse()
        print("Synthetic persistence rehearsal passed. No frozen evaluation requested.")
        return

    _require_digest(expected)
    path = _destination()
    for directory in (path.parents[2], path.parents[1]):
        if directory.is_symlink() or directory.resolve() != directory:
            raise PermissionError("Redirected results or cache directory")
        directory.mkdir(exist_ok=True)
    if shutil.disk_usage(path.parents[1]).free < 4 * 1024 * 1024:
        raise OSError("Insufficient free space for frozen result and rehearsal")
    path.parent.mkdir(exist_ok=False)
    try:
        _rehearse(path.parent)
    except Exception:
        # No claim was possible. Release only our own empty reservation.
        with suppress(OSError):
            path.parent.rmdir()
        raise

    def evaluate_once():
        _require_digest(expected)
        return evaluate_policy.evaluate_frozen()

    _capture(path, expected, evaluate_once)
    print(f"Frozen result persisted and verified at {path}")


if __name__ == "__main__":
    main()
