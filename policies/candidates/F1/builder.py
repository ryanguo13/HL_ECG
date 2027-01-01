"""Assemble F1's two audited sources in memory, retaining the seed ridge solver."""

from pathlib import Path

from harness.audit_rules import audit_source


HERE = Path(__file__).resolve().parent
SEED = HERE.parents[1] / "seed_v0"


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r} in the F1 template")
    return source.replace(old, new)


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    """The pruned control refits the same dictionary and omits variance scores."""
    encoder = (HERE / "encoding.py").read_text(encoding="utf-8")
    if prune:
        encoder = _once(encoder, "SECOND_ORDER = True", "SECOND_ORDER = False")
    inference = (SEED / "inference.py").read_text(encoding="utf-8")
    inference = _once(inference, "Waveform-only seed. All scales are fixed in mV or Hz, independent of fit.",
                      "F1. Joint ridge on seed features and a fit-only multiscale Fisher code.")
    inference = _once(inference, "def _kernel(x):\n    x, checks = _inspect(x)",
                      "def _seed_kernel(x, checks):")
    inference = _once(inference, "def features(x):\n    return _kernel(_single(x))[0][0]",
                      encoder.rstrip() + "\n\n\ndef features(x, dictionary):\n"
                      "    return _kernel(_single(x), dictionary)[0][0]")
    inference = _once(inference, "def features_batch(X):", "def features_batch(X, dictionary):")
    inference = _once(inference, "_kernel(X[i:i + 4])", "_kernel(X[i:i + 4], dictionary)")
    inference = _once(inference, 'self._coef = artifact["coef"]',
                      'self._dictionary = check_dictionary(artifact)\n        self._coef = artifact["coef"]')
    inference = _once(inference, "matrix, checks = _kernel(_single(x))",
                      "matrix, checks = _kernel(_single(x), self._dictionary)")
    inference = _once(inference, "Incompatible seed parameter shapes", "Incompatible F1 parameter shapes")

    training = (SEED / "training.py").read_text(encoding="utf-8")
    learner = (HERE / "dictionary.py").read_text(encoding="utf-8")
    training = _once(training, "from .inference import features_batch", learner.rstrip())
    training = _once(training, "x = np.asarray(features_batch(X_fit), dtype=np.float64)",
                     "dictionary = fit_dictionary(X_fit)\n    x = features_batch(X_fit, dictionary)")
    training = _once(training, '"coef": best_coef,', '**dictionary,\n        "coef": best_coef,')
    training = _once(training, "Features have fixed physical scales.",
                     "Leave-one-out conditions on the unsupervised fit dictionary.")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference.encode("utf-8"), training.encode("utf-8")
