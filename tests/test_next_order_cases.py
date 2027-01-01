"""Synthetic checks for the fit-only review, without reading any private data."""

import json

import numpy as np
import pytest

from scripts.next_hl import order_cases as cases


def test_first_longest_strict_depth_early_stop_and_half_open_end():
    lead = [-.05] * 6
    assert cases._longest(lead[:-1]) == (-1, -1)
    assert cases._longest(lead + [-.025] + lead) == (0, 6)
    assert cases._longest(lead + [.035] + lead + [-.03]) == (7, 14)
    assert cases._longest(lead + [.036] + lead + [-.03]) == (0, 6)
    assert cases._longest([0.] * 24 + lead * 2) == (24, 30)
    assert cases._longest([0.] * 25 + lead) == (-1, -1)


def test_empty_strip_and_invalid_beat_do_not_count_as_absence_on_valid_beats(monkeypatch):
    x = np.zeros((12, 5000))
    assert cases._intervals(x).shape == (0, 12, 2)
    ok = np.ones(12, dtype=bool)
    ok[1] = False
    monkeypatch.setattr(cases, "_a_detect", lambda x: (ok, np.array([200, 400])))
    monkeypatch.setattr(cases, "_a_smooth", lambda x, *args, **kw: x)
    monkeypatch.setattr(cases, "_a_bounds", lambda x, ok: np.array([[-1, -1], [70, 85]]))
    x[:, 399:408] = -.1
    spans = cases._intervals(x)
    assert spans.shape == (1, 12, 2)
    np.testing.assert_array_equal(spans[0, 0], [9, 15])
    np.testing.assert_array_equal(spans[0, 1], [-1, -1])


def test_right_shift_keeps_missing_beats_and_right_minus_left_units():
    spans = np.full((3, 12, 2), -1)
    spans[:, 6] = [[2, 8], [5, 15], [7, 17]]
    spans[:, 7] = [[8, 14], [-1, -1], [1, 10]]
    real, shifted = cases._lags(spans), cases._lags(spans, True)
    np.testing.assert_array_equal(real[0], [[12, 12], [-12, -14]])
    np.testing.assert_array_equal(shifted[0], [[-2, 4], [6, -2]])
    assert len(real) == 8 and all(a.shape == (0, 2) for a in real[1:])
    assert cases._coverage([real])["entry_all_strictly_same_direction"] == 0
    assert cases._coverage([cases._lags(spans[:0], True)])["supported_slots"] == 0
    assert cases._coverage([cases._lags(spans[:1])])["repeated_slots"] == 0


def test_change_uses_common_repeated_slots_and_distinguishes_signs_from_medians():
    a = np.array([[-2, 2], [0, 2], [2, 2]])
    b = np.array([[0, 4], [0, 4], [0, 4]])
    before = [[a, a[:1], b, b], [a, b, a, b]]
    after = [[b, b, b[:1], b], [a, b, a, b]]
    change = cases._change(before, after, np.ones((2, 4), bool))
    assert change == dict(both_repeated=6, changed_slots=1, comparisons_with_change=1,
                          entry_median_changed=0, exit_median_changed=1,
                          entry_direction_changed=1, exit_direction_changed=0,
                          c_sync_equal=6, changed_despite_equal_sync=1)
    coverage = cases._coverage(before)
    assert coverage["repeated_slots"] == 7 and coverage["exit_all_strictly_same_direction"] == 7
    assert coverage["entry_all_strictly_same_direction"] == 0


def test_outer_scale_excludes_constant_columns_and_never_fabricates_distance():
    z = np.array([[1., 1., 1.], [2., 3., -99.], [3., 5., 300.]])
    np.testing.assert_array_equal(cases._distance(z, np.array([1., 2., 0.])), [1., 2.])
    with pytest.raises(ValueError, match="No variable"):
        cases._distance(z, np.zeros(3))


def test_measure_rejects_mismatched_folds_and_returns_aggregates_only(monkeypatch):
    fold = np.repeat(cases.FOLDS, 3)
    z = np.tile(np.arange(3.), len(cases.FOLDS))[:, None] * np.ones((1, 93))
    monkeypatch.setattr(cases, "c_features", lambda x: (x, None))
    monkeypatch.setattr(cases, "_intervals", lambda x: np.empty((0, 12, 2), int))
    samples = [
        {key: dict(fit_index=outer * 3 + i, distance=float(i),
                   prob={"T": [.5, .8, .2][i], "C": [.4, .5, .45][i]})
         for i, key in enumerate(cases.ROLES)}
        for outer in cases.FOLDS
    ]
    report = cases._measure(samples, z, z, fold)
    assert report["roles"]["tp"]["mi_positive"] == {"T": 5, "C": 0}
    assert report["roles"]["fn"]["mi_positive"] == {"T": 0, "C": 0}
    assert report["fn_vs_control"]["tn"]["fn_ranked_higher"] == {"T": 5, "C": 0}
    assert report["fn_vs_control"]["tp"]["both_repeated"] == 0
    assert report["distances"]["C93"]["closer_tp"] == 5
    assert not any(key in json.dumps(report) for key in ('"fit_index"', '"prob"', '"outer"'))
    samples[0]["tn"]["fit_index"] = 5
    with pytest.raises(ValueError, match="held-out"):
        cases._measure(samples, z, z, fold)
