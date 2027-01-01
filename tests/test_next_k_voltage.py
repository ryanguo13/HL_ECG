"""Synthetic bracketing, F3 clipping, and the public fit-only aggregates."""

import json

import numpy as np
import pytest

from scripts.next_hl import k_voltage as kv


def test_voltage_product_precedes_clipping_and_flags_require_one_lateral_lead():
    x = np.zeros((5, len(kv.COLS)))
    x[:, :4] = [[1., 2., .3, .6], [6., 2., .5, 4.], [1., 6., .9, 6.],
                [1., 1., 0., 0.], [1., 6., 0., 0.]]
    x[0, -1] = 1
    x[1, -2:] = 1
    x[2, 6] = 1
    values, strain, valid, bounded = kv._measurements(x)
    np.testing.assert_array_equal(values[0], [3., 4.])
    np.testing.assert_array_equal(strain, [True, True, True, False, False])
    np.testing.assert_array_equal(valid, [True, False, False, True, True])
    assert bounded == 2
    for i, bad in ((0, .7), (1, 2.9), (4, .01)):
        wrong = x.copy()
        wrong[i, 3] = bad
        with pytest.raises(ValueError, match="voltage_strain"):
            kv._measurements(wrong)


def test_nearest_strict_neighbors_are_in_fold_eligible_and_within_both_limits():
    scores = np.array([0., 0., .02, .02, -.02, -.02, .001, -.001, .001, .9, .901, .87])
    fold = np.zeros(len(scores), int)
    fold[6:8] = 1
    eligible = np.arange(len(scores)) != 8
    truth = np.isin(np.arange(len(scores)), [0, 9])
    brackets = kv._match(scores, fold, truth, eligible)
    np.testing.assert_array_equal(brackets, [[0], [2], [5]])
    assert kv._match(scores, fold, truth, ~eligible).shape == (3, 0)


def test_ties_in_voltage_and_fold_direction_are_not_negative_votes():
    p, n = np.arange(5), np.arange(5, 10)
    voltage = np.zeros((10, 2))
    voltage[p, 0] = [2, 0, 1, 2, 0]
    voltage[n, 0] = 1
    fold = np.tile([0, 0, 1, 2, 3], 2)
    r = kv._contrast(p, n, voltage, fold)
    assert r["S"] == dict(median_delta_mv=0., higher_fraction=.5, folds_positive=1,
                          folds_negative=1, folds_supported=4)
    assert r["C"]["folds_negative"] == r["C"]["folds_positive"] == 0
    assert kv._contrast(p[:1], n[:1], voltage, fold)["S"]["median_delta_mv"] is None
    assert kv._contrast(p[:0], n[:0], voltage, fold)["S"]["higher_fraction"] is None


def test_locked_public_counts_and_disjoint_strata():
    result = json.loads((kv.PUBLIC / "k_voltage.json").read_bytes())
    assert result["held_out_fit_records"] == 17072
    assert result["voltage_strain_lower_bound_only"] == 0
    for key, counts in (("HYP_no_STTC", [(895, 800), (564, 562), (43, 43)]),
                        ("HYP_CD", [(624, 462), (331, 327), (24, 24)])):
        group = result["groups"][key]
        for subset, expected in zip(("all", "shared_FN", "new_FN"), counts, strict=True):
            row = group[subset]
            assert (row["positive"], row["matched"]) == expected
            for side in ("higher_negative", "lower_negative"):
                stats = row[side]
                assert stats["all"]["pairs"] == row["matched"]
                assert 0 < stats["median_abs_score_gap"] <= kv.LIMIT
                if subset != "new_FN":
                    assert sum(stats[x]["pairs"] for x in ("both_positive", "both_zero", "mixed")) == expected[1]
    shared = result["groups"]["HYP_no_STTC"]["shared_FN"]
    for side, negative in (("higher_negative", 5), ("lower_negative", 4)):
        row = shared[side]
        assert row["both_positive"]["S"]["median_delta_mv"] > 0 > row["both_zero"]["S"]["median_delta_mv"]
        assert row["both_zero"]["S"]["folds_negative"] == negative
