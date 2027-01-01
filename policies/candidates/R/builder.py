"""Round 2 R. Add X's synchronized beat features to the complete Y design."""

from harness.audit_rules import audit_source
from policies.candidates.X.builder import _beat_block, _omit
from policies.candidates.Y.builder import sources as y_sources
from scripts.build_candidate import _once


def _summary_only(block):
    """Keep X's peak detector, RR statistics and two median-QRS measurements."""
    block = _omit(block, "F2_LEADS = ", "F2_RHYTHM = ")
    block = _omit(block, "F2_P = ", "F2_NAMES = ")
    block = _omit(block, ' + tuple(\n    f"f2.{lead}.{key}"', "\n\n\ndef _f2_detect")
    # Preserve the exact QRS window and span calculation, skipping P/ST/T
    # resampling, fine QRS alignment and all per-lead summaries.
    block = _omit(block, "    # Use the dominant multilead", "    core = q[:, 64 + start:")
    block = _omit(block, "    area = core.mean(axis=1)", "    result = [np.array(")
    block = _once(block, "    result = [np.array(", "    return np.array(")
    return _omit(block, ", shape.ravel()]", "\n\n\ndef _f2_features")


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    """Return two audited sources with Y's dictionary, ridge and calibration."""
    parent, training = y_sources()
    beats = _beat_block(prune=False)
    if prune:
        beats = _summary_only(beats)
    inference = _once(parent.decode("utf-8"), "Y. Joint ridge on complete F3 features",
                      "R. Joint ridge on synchronized beats, complete F3 features")
    marker = "def _kernel(x, dictionary):"
    inference = _once(inference, marker, beats.rstrip() + "\n\n\nFEATURE_NAMES += F2_NAMES\n\n\n" + marker)
    # Like X, operate on raw rows so clipping and centering cannot change
    # which leads pass the beat detector's quality checks.
    inference = _once(inference, "    return np.concatenate((base, codes), axis=1), checks",
                      "    beats = np.stack([_f2_features(row) for row in x])\n"
                      "    return np.concatenate((base, codes, beats), axis=1), checks")
    inference = _once(inference, "Incompatible Y parameter shapes",
                      "Incompatible R parameter shapes").encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
