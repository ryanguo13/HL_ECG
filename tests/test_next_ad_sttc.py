from itertools import combinations

import numpy as np
import pytest

from scripts.next_hl import ad_sttc as audit
from scripts.next_hl.order_ledger import _read


def test_grouped_report_and_fold_three():
    report = _read("ad_sttc")
    audit.check_public(report)
    rows = report["folds"]
    np.testing.assert_array_equal(np.sum([[m[0] for m in r["margins"]] for r in rows], axis=0),
                                  [94960, 590414, 2144, 2060])
    assert sum(r["matched"]["positives"] for r in rows) == 1017
    assert [m[0] for m in rows[3]["margins"]] == [15934, 112164, 340, 419]
    assert rows[3]["effects"]["fixed"] == [50, 68, 181]
    np.testing.assert_allclose(rows[3]["effects"]["P"], [30.5, 1.2, -1.2, -154.6833333, 13.5666667,
                                                          31.6166667], atol=1e-7, rtol=0)


@pytest.mark.parametrize("key", ["histogram", "effect", "mean", "preference", "replay"])
def test_public_drift_rejected(key):
    report = _read("ad_sttc")
    row = report["folds"][1]
    if key == "histogram":
        row["rank2"][0] -= 2
    elif key == "effect":
        row["effects"]["P"][0] += 1
    elif key == "mean":
        row["margins"][0][-1] += .1
    elif key == "preference":
        row["matched"]["wrong_closer"][0] = 1.1
    else:
        row["checks"]["wave_error"] = 1
    with pytest.raises(ValueError):
        audit.check_public(report)


def test_tied_layers_and_shared_endpoints():
    gaps = np.array([[0, 0, -1, 1], [0, -1, -1, 1], [0, -1, 0, 1], [0, 0, -1, 1]])
    np.testing.assert_array_equal(audit._states(gaps), [[1, 1, 1, 0], [1, 0, 0, 2],
                                                        [0, 1, 0, 0], [0, 0, 1, 0]])
    y = np.array([True, False, False])
    raw = np.tile([2., 1., 4.], (4, 1))
    parts = np.zeros((4, 3, 6))
    parts[:, :, 0] = raw
    row = audit._means(y, raw, parts, np.array([[2, 1]]))
    assert row[:7] == [1.5, 1, 2, 0, 0, 0, 0]


@pytest.mark.parametrize("reverse", [True, False])
def test_balanced_matching_equals_full_subset_enumeration(reverse):
    small = np.array([0, 1])
    big = np.array([2, 3, 4, 5])
    d = np.array([.4, .1, .3, .2, .2, .7])
    pools = (big, small) if reverse else (small, big)
    for pool, (ids, w) in zip(pools, audit._balanced(*pools, d), strict=True):
        expected = np.zeros(len(d))
        for sample in combinations(pool, 2):
            expected[min(sample, key=d.__getitem__)] += 1
        np.testing.assert_allclose(np.bincount(ids, w, minlength=len(d)), expected/expected.sum())


def test_matched_uses_same_eligible_positive_and_controls_for_each_view():
    truth = np.array([True, True, False, False, False])
    valid = np.array([True, True, True, True, False])
    gaps = np.tile([[1., -1., -2.], [1., 2., 3.]], (4, 1, 1))
    morph = np.array([0., -4., 3., 1., .1])[:, None]
    phases = np.tile(np.array([0., .1, .25, .8, 0.])[:, None], (1, 288))
    parts = np.zeros((5, 6))
    parts[:, 0] = [0., 2., -1., 1., 2.]
    row = audit._matched(truth, gaps, morph, phases, valid, parts)
    assert row["positives"] == 1
    assert row["wrong_closer"] == [1.] + [0.] * 8
    assert row["correct"][-6] == 1 and row["wrong"][-6] == -1
