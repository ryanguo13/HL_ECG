"""W adds one interaction to the full, unmodified F3 feature matrix."""

from harness.audit_rules import audit_source
from scripts.build_candidate import _once, sources as family_sources


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    inference, training = family_sources("F3")
    if prune:
        return inference, training
    body = _once(inference.decode(), "FEATURE_NAMES += EXTRA_NAMES",
                 'FEATURE_NAMES += EXTRA_NAMES + ("w.discordance_x_paired_mv",)')
    body = _once(body, "return np.concatenate((base, extra), axis=1), checks",
                 '''a = EXTRA_NAMES.index("f3.wide_discordance")
    b = EXTRA_NAMES.index("f3.paired_mv")
    interaction = extra[:, a] * extra[:, b]
    return np.column_stack((base, extra, interaction)), checks''')
    output = body.encode()
    audit_source(output, "inference.py")
    return output, training
