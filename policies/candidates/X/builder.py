"""Round 1 X. Fit one ridge head on full F3 and the F2 median-beat stream."""

from harness.audit_rules import audit_source
from scripts.build_candidate import _JOIN, _once, sources as family_sources


_COMBINE = """

EXTRA_NAMES = F3_NAMES + F2_NAMES


def extra_features(x):
    return np.concatenate((_f3_features(x), _f2_features(x)))
"""


def _omit(source, start, stop):
    """Remove a block of the registered source, failing if its markers drift."""
    left = source.index(start)
    right = source.index(stop, left + len(start))
    return _once(source, source[left:right], "")


def _beat_block(prune):
    inference, _ = family_sources("F2", prune=True)
    source = inference.decode("utf-8")
    # Share the seed and the checked batch kernel with F3. Keep only the F2
    # imports and extractor, dropping both disabled outlier branches.
    start = source.index("from scipy.ndimage import uniform_filter1d as _f2_smooth")
    block = _once(source[start:], _JOIN, "")
    block = _once(block, "INCLUDE_OUTLIER = False\n", "")
    block = _omit(block, "\nif INCLUDE_OUTLIER:", "\n\n\ndef _f2_detect")
    block = _omit(block, "    if INCLUDE_OUTLIER:", "    return np.concatenate(result)")
    if prune:
        # Remove 12 summaries *per lead* while retaining the two global QRS
        # measurements (including span RMS) and all 33 phase measurements.
        block = _omit(block, '    + ("r", "s", "early_min"', ")\nF2_RESIDUAL")
        block = _omit(block, "    area = core.mean(axis=1)", "    shape = np.column_stack")
        block = _once(block, "mt / 0.3, summary))", "mt / 0.3))")
    block = _omit(block, "F2_RESIDUAL = ", "EXTRA_NAMES = ")
    return block.replace("EXTRA_NAMES", "F2_NAMES").replace("extra_features", "_f2_features")


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    """Return the complete audited inference and fit sources without writing files."""
    parent, training = family_sources("F3")
    base = _once(parent.decode("utf-8"), _JOIN, "")
    base = base.replace("EXTRA_NAMES", "F3_NAMES").replace("extra_features", "_f3_features")
    inference = (base + "\n\n\n" + _beat_block(prune) + _COMBINE + _JOIN).encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
