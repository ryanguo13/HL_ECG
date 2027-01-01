"""Assemble the audited standalone F5 sources without writing to the cache."""

from pathlib import Path

from harness.audit_rules import audit_source


HERE = Path(__file__).resolve().parent
SEED = HERE.parents[1] / "seed_v0"


def _split(source, marker):
    if source.count(marker) != 1:
        raise ValueError(f"Expected one occurrence of {marker!r}")
    return source.split(marker)


def sources(prune=False) -> tuple[bytes, bytes]:
    seed = (SEED / "inference.py").read_text(encoding="utf-8")
    core, _ = _split(seed, "\ndef features(x):")
    review = (HERE / "review.py").read_text(encoding="utf-8")
    header, body = _split(review, "from policies.seed_v0.inference import FEATURE_NAMES, _kernel, _single")
    # Keep one module docstring and one copy of each import.
    _, core = _split(core, "import numpy as np\n")
    header, _ = _split(header, "from scipy.special import expit\n")
    if prune:
        before, after = _split(body, "INCLUDE_SCORE_PAIRS = True")
        body = before + "INCLUDE_SCORE_PAIRS = False" + after
    inference = header + core.rstrip() + body

    seed = (SEED / "training.py").read_text(encoding="utf-8")
    _, calibrator = _split(seed, "\ndef _calibrate(")
    calibrator, _ = _split(calibrator, "\ndef fit(")
    trainer = (HERE / "fit_review.py").read_text(encoding="utf-8")
    header, body = _split(trainer, "from policies.seed_v0.training import _calibrate\n")
    before, after = _split(body, "from .review import ")
    training = header + before + "from .inference import " + after
    training += "\n\n\ndef _calibrate(" + calibrator.rstrip() + "\n"

    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference.encode("utf-8"), training.encode("utf-8")
