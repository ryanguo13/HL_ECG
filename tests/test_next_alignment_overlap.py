"""Same-pair diagnostics across generations, including ties."""

import numpy as np
import pytest

from scripts.next_hl import alignment_overlap as audit


def test_same_half_threshold_for_affected_arms():
    scores = np.zeros((8, 2))
    scores[1:3, 0] = [-1, 1]
    hist = audit._counts(np.array([True, False]), scores)
    assert hist == {"01000000": 1, "11011111": 1}
    row = audit.describe([hist])["AE"]
    assert row["net"] == [1]
    assert row["transitions"]["AF_only"] == [.5, 0.]
    assert row["transitions"]["control_only"] == [0., .5]


def test_rank_ties_and_fold_weights():
    x = audit.describe([{"01000000": 2}, {"10111111": 6}])["AE"]
    assert x["mean"] == 0 and x["net"] == [1, -3]
    with pytest.raises(ValueError):
        audit._project({"011": 1}, audit.ARMS, ("AC", "AE"))


def test_real_marginals_and_transition_counts():
    report = audit._read("alignment_overlap")
    audit.check_public(report)
    report["groups"]["STTC"]["vs"]["AE"]["net"][1] += .5
    with pytest.raises(ValueError, match="Transition"):
        audit.check_public(report)
