"""Round 2 S. Append Z's six gated log-covariances to the complete Y code."""

from pathlib import Path

from harness.audit_rules import audit_source
from policies.candidates.Y.builder import sources as y_sources
from scripts.build_candidate import _once


_F4 = Path(__file__).resolve().parents[1] / "F4" / "extension.py"
_JOIN = """

FEATURE_NAMES += tuple(f"f4.logcov.{f}Hz.{F4_LEADS[i]}.{F4_LEADS[j]}"
                       for f in F4_HZ for i, j in zip(F4_I, F4_J))


def _s_logcov(row, weight):
    # As in Z, clip the raw strip before weighting. The bank rejects DC.
    clean = np.clip(np.asarray(row, dtype=np.float64, order="C"), -8, 8)
    clean *= weight[:, None]
    spec = rfft(clean, norm="forward", workers=1)
    return _f4_logcov(spec[:, :451] * F4_FIRST)


def _kernel(x, dictionary):
    parent, checks = _y_kernel(x, dictionary)
    block = np.stack([_s_logcov(row, w) for row, w in zip(x, checks["weight"])])
    if not np.isfinite(block).all():
        raise ValueError("Invalid log-covariance block")
    return np.concatenate((parent, block), axis=1), checks
"""


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    """Pruning changes only the triangle read out after the matrix logarithm."""
    parent, training = y_sources()
    parent = _once(parent.decode("utf-8"), "def _kernel(x, dictionary):",
                   "def _y_kernel(x, dictionary):")
    parent = _once(parent, "Y. Joint ridge on complete F3 features",
                   "S. Joint ridge on gated log-covariances, complete F3 features")
    parent = _once(parent, "Incompatible Y parameter shapes", "Incompatible S parameter shapes")

    # Use the same F4 fragments as Z, omitting both envelope stages and the
    # standalone quality fallback. Y already computes the seed gate once.
    f4 = _F4.read_text(encoding="utf-8")
    bank = f4[f4.index("F4_LEADS = "):f4.index("EXTRA_NAMES:")]
    logcov = f4[f4.index("def _f4_logcov("):f4.index("def _f4_quality(")]
    if prune:
        bank = _once(bank, "np.triu_indices(12)", "np.triu_indices(12, k=1)")
    inference = (parent.rstrip() + "\n\n\n" + bank + "\n\n" + logcov.rstrip() + _JOIN).encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
