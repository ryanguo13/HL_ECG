"""Test the T case rules and verify published sums without needing local ECGs."""

import json
import math

import numpy as np
import pytest
from scipy.special import expit

from scripts import t_case_audit as cases


def test_median_margin_and_equality_at_threshold():
    y = np.array([1, 1, 1, 0, 0, 0, 1])
    p = np.array([.5, 0., .375, .75, .625, .875, .98])
    assert cases._representative(y, p, .5, "FN") == (2, 3, .125)
    assert cases._representative(y, p, .5, "FP") == (3, 3, .25)
    assert cases._representative(y[:2], p[:2], .5, "FN") == (0, 2, .25)
    with pytest.raises(ValueError, match="No errors"):
        cases._representative(y[:2], p[:2], .5, "FP")


def test_rms_nearest_keeps_first_tie_and_excludes_self():
    z = np.array([[1, 1], [0, 0], [-1, -1], [.1, 0]])
    valid = np.array([True, False, True, False])
    assert cases._nearest(z, 1, valid) == (0, 1.)
    with pytest.raises(ValueError):
        cases._nearest(z, 0, valid)


def test_replay_inverts_monotone_calibration_and_rejects_changes():
    x = np.array([[0., 1.], [1., 1.]])
    thresholds = np.array([.5, .4])
    w = dict(coef=np.eye(2), bias=np.array([0., .2]),
             slope=np.array([1., 2.]), offset=np.array([0., -.5]))
    p = expit((x + w["bias"]) * w["slope"] + w["offset"])
    raw, cut = cases._replay(x, w, p, thresholds)
    np.testing.assert_array_equal(raw > cut, p > thresholds)
    np.testing.assert_allclose(expit(cut * w["slope"] + w["offset"]), thresholds)
    with pytest.raises(ValueError, match="replay"):
        cases._replay(x, w, p[::-1], thresholds)
    w["slope"][0] = 0.
    with pytest.raises(ValueError, match="invertible"):
        cases._replay(x, w, p, thresholds)


def test_decimal_spectral_names_and_block_sums(monkeypatch):
    monkeypatch.setattr(cases, "WIDTHS", {"wave": 1, "spectrum": 1, "odd": 1})
    names = ["I.rms", "t.odd.f3.V1.q_ratio", "V3.log_power_0.5_2.5Hz"]
    blocks = cases._blocks(names)
    assert blocks == {"wave": [0], "spectrum": [2], "odd": [1]}
    gap, coef = np.array([1., 3., 2.]), np.array([1., -1., 1.])
    assert cases._contributions(gap, coef, blocks, 0.) == {"wave": 1., "spectrum": 2., "odd": -3.}
    with pytest.raises(ValueError, match="reconstruct"):
        cases._contributions(gap, coef, blocks, .1)
    with pytest.raises(ValueError):
        cases._blocks(names + names[:1])


def test_published_cases_are_calibrated_matched_and_additive():
    data = json.loads(cases.OUTPUT.read_text(encoding="utf-8"))
    assert (data["split"], data["fold"], data["index_base"], data["n"]) == ("dev", 9, 0, 2146)
    assert data["widths"] == cases.WIDTHS and sum(cases.WIDTHS.values()) == 1895
    records = data["records"]
    assert len(data["cases"]) == 10
    assert {(c["class"], c["kind"]) for c in data["cases"]} == {
        (label, kind) for label in cases.SUPERCLASS_NAMES for kind in ("FP", "FN")}
    for i, row in records.items():
        assert 0 <= int(i) < data["n"]
        p = expit(np.array(row["raw"]) * data["slope"] + data["offset"])
        np.testing.assert_allclose(p, row["probability"], atol=1e-14, rtol=0.)
        np.testing.assert_array_equal(p > data["thresholds"], row["predicted"])
    for c in data["cases"]:
        j = data["classes"].index(c["class"])
        err = records[str(c["error_index"])]
        assert err["truth"][j] == (c["kind"] == "FN")
        assert err["truth"][j] != err["predicted"][j]
        assert c["raw_margin"] == pytest.approx(err["raw"][j] - data["raw_cutoffs"][j])
        assert set(c["centered_blocks"]) == set(cases.WIDTHS)
        assert math.isclose(c["fit_mean_minus_cutoff"] + math.fsum(c["centered_blocks"].values()),
                            c["raw_margin"], abs_tol=1e-10, rel_tol=0.)
        for key, same in (("same_truth", True), ("opposite_truth", False)):
            pair = c[key]
            ref = records[str(pair["dev_index"])]
            assert ref["truth"][j] == ref["predicted"][j]
            assert (ref["truth"][j] == err["truth"][j]) == same
            assert set(pair["blocks"]) == set(cases.WIDTHS)
            assert math.isclose(math.fsum(pair["blocks"].values()), err["raw"][j] - ref["raw"][j],
                                rel_tol=0., abs_tol=1e-10)
            assert pair["probability_gap"] == pytest.approx(err["probability"][j] - ref["probability"][j])
