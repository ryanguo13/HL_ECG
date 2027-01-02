"""AM descriptive replay tests use only synthetic strips and public summaries."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl.am_beats import _contrast, _describe, _profile
from scripts.next_hl.am_beats_summary import FIELDS, _panel


def _wave(power):
    a = np.sqrt(np.asarray(power, float))
    return np.tile(np.vstack((np.zeros(12), np.cumsum(a, axis=0))), (5, 1, 1))


def test_identical_location_is_not_identical_distribution():
    p = np.zeros((5, 12))
    p[2, :6] = 1
    p[[0, 4], 6:] = .5
    obs, x = _profile(_wave(p))
    a = _contrast(x, x)
    assert a["pairs"] == a["eligible"] == 66
    assert a["gap"] < 1e-14 and a["tv"] == pytest.approx(36/66)
    assert a["crossing"] == pytest.approx(.4*36/66)
    assert a["direction"] == pytest.approx(1.)
    assert obs["valley"] == pytest.approx(.25)
    assert np.max(abs(x[0])) < 1e-14


def test_selection_on_first_half_only():
    p = np.eye(5)[:, [1]*6+[3]*6]
    q = p[:, [0, 6]*6]
    a = _contrast(_profile(_wave(p))[1], _profile(_wave(q))[1])
    assert a["pairs"] == 30
    assert a["gap"] == 0 and a["hold_gap"] > .2
    assert np.isnan(a["direction"])


def test_dead_or_weak_leads_are_not_normalized_for_matching():
    p = np.ones((7, 12))
    p[:, 0] = 0.
    p[:, 1] = 1e-6
    obs, x = _profile(_wave(p))
    assert obs["weak"] == pytest.approx(2/12)
    assert _contrast(x, x)["pairs"] == 45
    assert x[0][0] == 0.
    _, missing = _profile(_wave(0*p))
    assert _contrast(missing, missing)["pairs"] == 0


@pytest.mark.parametrize("k", [5, 8, 13])
def test_product_parity_and_lengths(k):
    a = np.arange(k*16*12).reshape(k, 16, 12)
    q = np.sin(a/31.)
    r = np.cos(a[:, :12]/26.)
    obs, p, code, stats = _describe(q, r)
    for i, s in enumerate("QR"):
        np.testing.assert_allclose(p[i][0], stats[0, 1-i, 7:], atol=1e-14)
        np.testing.assert_allclose(stats[:, i, 5], obs[s+"_length"]**2, atol=1e-14)
    invert = _describe(-q, -r)
    np.testing.assert_allclose(invert[2], -code, atol=1e-13)


def test_one_positive_two_sides_equal_distance_counts_half():
    rows = np.array([[0, 1, 2]])
    values = np.repeat(np.array([[1.], [0.], [2.]]), len(FIELDS), axis=1)
    report = _panel(rows, values, np.array([.24, .22, .26]))
    assert report["negatives"] == 2
    assert report[FIELDS[0]] == [1., 0., 2., .5, 1.]


def test_grouped_fit_release():
    data = json.loads(Path("arena/next/am_beats.json").read_bytes())
    assert data["error"] < 2e-10 and data["clean"] == 3288
    for side in "QR":
        for split in ("odd", "half"):
            d = data["splits"][split+"_"+side]
            n, mean = d["all"]["direction"][:2]
            assert n == sum(v[0] for v in d["by_fold"])
            assert mean == pytest.approx(sum(v[0]*v[1] for v in d["by_fold"])/n)
            assert 0 < d["clean"]["direction"][0] <= data["clean"]
            assert d["all"]["gap"][1] <= .03
            assert d["all"]["main"][0] == 13309
        assert data["full"][side+"_length"][0] == 17033
    assert [sum(r["n"] for r in rows) for rows in data["matches"]["groups"].values()] == [677, 597, 175]
