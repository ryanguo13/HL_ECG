"""Round 1 Z. Append quality-weighted wavelet features to the complete F3."""

from pathlib import Path

from harness.audit_rules import audit_source
from scripts.build_candidate import _once, sources as family_sources


_F4 = Path(__file__).resolve().parents[1] / "F4" / "extension.py"
_JOIN = """

FEATURE_NAMES += F4_NAMES


def _kernel(x):
    parent, checks = _f3_kernel(x)
    wavelet = np.stack([_f4_features(row, weight=w) for row, w in zip(x, checks["weight"])])
    if wavelet.shape != (len(x), len(F4_NAMES)) or not np.isfinite(wavelet).all():
        raise ValueError("Invalid F4 feature block")
    return np.concatenate((parent, wavelet), axis=1), checks
"""


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    """Keep the parent ridge and calibration intact. Prune only F4 modulation."""
    parent, training = family_sources("F3")
    parent = _once(parent.decode("utf-8"), "def _kernel(x):", "def _f3_kernel(x):")
    wavelet = _F4.read_text(encoding="utf-8")
    if prune:
        wavelet = _once(wavelet, "INCLUDE_SECOND_ORDER = True", "INCLUDE_SECOND_ORDER = False")
    # F3 resolves both identifiers at call time, including on missing beats.
    wavelet = wavelet.replace("EXTRA_NAMES", "F4_NAMES")
    wavelet = _once(wavelet, "def extra_features(", "def _f4_features(")
    inference = (parent.rstrip() + "\n\n\n" + wavelet.rstrip() + _JOIN).encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
