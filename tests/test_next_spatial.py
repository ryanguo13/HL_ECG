"""Registered direction of the contrasts and the local-sharing decision."""

import numpy as np
import pytest

from scripts.next_hl import spatial as sp


def test_permission_map_only_shrinks_repolarization():
    for name in sp.NAMES:
        mask, d = sp.c.specification(name)
        assert mask.shape == ((603 if name in ("Lprod", "Lwave") else 567), 5)
        assert mask[:351].all() and mask[351:, [2, 4]].all()
        assert not mask[351:, [0, 1, 3]].any()
        np.testing.assert_array_equal(d, [1, 1, 10, 1, 10])


def _inputs():
    vals = dict(K=.91, Kpruned=.88, Lprod=.9, Lwave=.89, Lboth=.905, Lfar=.899)
    selected = {k: dict(auroc=v, by_class={"STTC": v-.8},
                        groups={g: dict(rate=1-v) for g in ("MI_only", "STTC_MI")}) for k, v in vals.items()}
    fixed = {k: dict(macro=v, STTC=v, STTC_MI=1-v, MI_only=1-v) for k, v in vals.items()}
    arm = {"vs": {"K": {"retained_over_T_fraction": .9}}}
    return (dict(summary=selected, matched_grid={"mean": fixed}),
            {"groups": {"STTC_MI": {"total": {"arms": {"Lboth": arm}}}}})


def test_spatial_interaction_and_direction():
    data, pairs = _inputs()
    c = sp.comparisons(data, pairs)
    assert c["local_supported"] and c["main_benefit_retained"]
    for mode in ("selected", "fixed"):
        for cell in c[mode].values():
            assert cell["interaction"] == pytest.approx(.025)
            assert cell["local_minus_far"] == pytest.approx(.006)
    data["matched_grid"]["mean"]["Lfar"]["STTC_MI"] = .02
    assert not sp.comparisons(data, pairs)["local_supported"]
    data["summary"]["Lboth"]["groups"]["STTC_MI"]["rate"] = None
    with pytest.raises(ValueError, match="support"):
        sp.comparisons(data, pairs)


def test_preservation_gate_is_independent():
    data, pairs = _inputs()
    pairs["groups"]["STTC_MI"]["total"]["arms"]["Lboth"]["vs"]["K"]["retained_over_T_fraction"] = .899
    result = sp.comparisons(data, pairs)
    assert result["local_supported"] and not result["main_benefit_retained"]


def test_pair_comparison_against_k():
    y = np.array([1, 0, 0], bool)
    p = np.array([[.1,.3,.4],[.5,.4,.3],[.4,.5,.1]])
    row = sp.constraint_pairs._fold(y, p, p, ("T", "K", "Lboth"), ("T", "K"))
    sp.constraint_pairs._finish(row)
    d = row["arms"]["Lboth"]["vs"]["K"]
    assert d["introduced"] == 1 and d["retained_over_T_fraction"] == .5
