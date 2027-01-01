"""Round 2 U. Reuse Y's fit dictionary and F3 anchors for phase-specific pooling."""

from pathlib import Path

from harness.audit_rules import audit_source
from policies.candidates.Y.builder import sources as parent_sources
from scripts.build_candidate import _once


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    parent, training = parent_sources()
    inference = _once(parent.decode("utf-8"),
                      "Y. Joint ridge on complete F3 features and a fit-only multiscale Fisher code.",
                      "U. Joint ridge on Y features and phase-specific first moments.")
    inference = _once(inference, "Incompatible Y parameter shapes", "Incompatible U parameter shapes")

    # Return the original detector centers only when F3 accepted its template.
    # Keep F3's float64 conversion and avoid detecting twice on each strip.
    inference = _once(inference, "def extra_features(x: np.ndarray) -> np.ndarray:\n"
                      '    """One finite vector. Timing and vector flags distinguish missing from zero."""',
                      "def _morphology_and_anchors(x):")
    inference = _once(inference, "        return out\n", "        return out, None\n")
    inference = _once(inference, "return np.clip(np.concatenate(values), -6., 6.)",
                      "return np.clip(np.concatenate(values), -6., 6.), centers")
    inference = _once(inference, "extra = np.stack([extra_features(row) for row in x])",
                      "extra, anchors = zip(*(_morphology_and_anchors(row) for row in x))\n"
                      "    extra = np.stack(extra)")
    inference = _once(inference, "return np.concatenate((base, extra), axis=1), checks",
                      "return np.concatenate((base, extra), axis=1), anchors")

    # Split Y's projection from its pooling so the global code retains both
    # moments and each window pools the same projected rows and posteriors.
    inference = _once(inference, "def fisher(patches, dictionary):",
                      "def _project(patches, dictionary):")
    inference = _once(inference, "    q = posterior(z, priors, means, variances).T",
                      "    return z, posterior(z, priors, means, variances).T\n\n\n"
                      "def _pool(z, q, dictionary, second_order):\n"
                      '    priors = dictionary["gmm_priors"]\n'
                      '    means, variances = dictionary["gmm_means"], dictionary["gmm_vars"]')
    inference = _once(inference, "if SECOND_ORDER:", "if second_order:")
    extension = Path(__file__).with_name("extension.py").read_text(encoding="utf-8")
    if prune:
        extension = _once(extension, ', ("repol", 50, 200)', ",")
    marker = "def _kernel(x, dictionary):"
    inference = _once(inference, marker, extension.rstrip() + "\n\n\n" + marker)
    inference = _once(inference, "base, _ = _f3_kernel", "base, anchors = _f3_kernel")
    inference = _once(inference, "fisher(_descriptors(row, w, CENTERS), dictionary)\n"
                      '                      for row, w in zip(centered, checks["weight"])',
                      "fisher(_descriptors(row, w, CENTERS), dictionary, peaks)\n"
                      '                      for row, w, peaks in zip(centered, checks["weight"], anchors)')
    inference = inference.encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
