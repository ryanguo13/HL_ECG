"""Bounded odd and even responses to Y's fixed-scale F3 measurements."""

from harness.audit_rules import audit_source
from policies.candidates.Y.builder import sources as parent_sources
from scripts.build_candidate import _once


def sources(prune: bool = False) -> tuple[bytes, bytes]:
    parent, training = parent_sources()
    # Column order is fixed by the deployed Y. F3 lives wholly inside base.
    extra = '''
_T_COLUMNS = np.array([i for i, key in enumerate(FEATURE_NAMES)
                       if key.startswith("f3.") and not key.endswith("missing")])
_T_NAMES = tuple(FEATURE_NAMES[i] for i in _T_COLUMNS)
FEATURE_NAMES += tuple("t.odd." + key for key in _T_NAMES)
'''
    if not prune:
        extra += 'FEATURE_NAMES += tuple("t.even." + key for key in _T_NAMES)\n'
    terms = "bounded" if prune else "bounded, bounded ** 2"
    src = _once(parent.decode("utf-8"), "return np.concatenate((base, codes), axis=1), checks",
                "bounded = np.tanh(base[:, _T_COLUMNS])\n"
                f"    return np.concatenate((base, codes, {terms}), axis=1), checks")
    inference = (src.rstrip() + "\n\n" + extra).encode("utf-8")
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training
