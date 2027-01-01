from fractions import Fraction

import pytest

from scripts.next_hl.enrichment_effects import ARMS, _read, analyze, changes


def test_shared_tie_split_and_order():
    # Half of pair one is repaired only by the joint arm. Both layers of
    # pair two go wrong for R and joint. The other half is unchanged.
    counts, delta = changes(dict(positive=1, negative=2, rank2={"1110": 1, "0000": 1, "0101": 2}), ARMS)
    assert counts["001"] == [1, 0]
    assert counts["101"] == [0, 2]
    assert delta["joint"] == Fraction(-1, 4)
    assert delta["interaction"] == Fraction(1, 4)
    assert delta["R_average"] + delta["D_average"] == delta["joint"]


def test_inconsistent_loss_support_rejected():
    with pytest.raises(ValueError, match="Missing"):
        changes(dict(positive=1, negative=2, rank2={"1111": 1}), ARMS)


def test_public_comparison_regenerates_and_detects_bit_drift():
    cases = _read("enrichment_cases")
    assert analyze(cases) == _read("enrichment_effects")
    cases["groups"]["MI"]["folds"][0]["arms"]["V"]["loss"] += 1
    with pytest.raises(ValueError, match="mismatch"):
        analyze(cases)
