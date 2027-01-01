"""Round 1 Y. Append F1's Fisher code to the complete F3 feature vector."""

from harness.audit_rules import audit_source
from scripts.build_candidate import _once, sources as candidate_sources


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    """Refit one joint ridge, conditioning leave-one-out on the fit dictionary."""
    parent, _ = candidate_sources("F3")
    fisher, training = candidate_sources("F1", prune=prune)

    # Both families share the seed. Inspect each strip once as in F1, but
    # preserve the raw (uncentered, unclipped) input for F3's morphology.
    parent = parent.decode("utf-8")
    morphology = parent[parent.index('"""F3. '):]
    morphology = _once(morphology,
                       "def _kernel(x):\n    base, checks = _seed_kernel(x)",
                       "def _f3_kernel(x, centered, checks):\n"
                       "    base, _ = _seed_kernel(centered, checks)")
    inference = _once(fisher.decode("utf-8"),
                      "F1. Joint ridge on seed features",
                      "Y. Joint ridge on complete F3 features")
    inference = _once(inference, "base, _ = _seed_kernel(centered, checks)",
                      "base, _ = _f3_kernel(x, centered, checks)")
    # Module initialization appends feature names in the same order as values.
    marker = '"""F1 inference fragment'
    inference = _once(inference, marker, morphology.rstrip() + "\n\n\n" + marker)
    inference = _once(inference, "Incompatible F1 parameter shapes",
                      "Incompatible Y parameter shapes")
    inference = inference.encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
