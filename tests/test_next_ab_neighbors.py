"""Synthetic matched controls and cache-free checks of the public AB fit tables."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.next_hl import ab_neighbors as study
from scripts.next_hl.order_ledger import _read


@pytest.mark.parametrize("flip", (False, True))
def test_common_balanced_draw_matches_exhaustive_subsets(flip):
    # Old distances tie at positions 3 and 4. View 3 always ties.
    views = [np.array(v, float)[:, None] for v in (
        [0, 2, 4, 1, -1, 3, 5], [0, 1, 4, 2, 1, 3, 4], [0, 4, 1, 2, 5, 2, 3],
        [0, 1, 1, 1, 1, 1, 1], [0, 2, 0, 3, 1, 2, 4])]
    a, b = np.array([1, 2]), np.arange(3, 7)
    if flip:
        a, b = b, a
    rows = []
    for good, bad in product(combinations(a, 2), combinations(b, 2)):
        g, h = [min(pool, key=lambda j: abs(views[0][j, 0])) for pool in (good, bad)]
        signs = np.array([np.sign(abs(v[h, 0]) - abs(v[g, 0])) for v in views])
        rows.append(np.r_[(signs + 1) / 2, np.eye(9)[int(3*(1 + signs[2]) + 1 + signs[4])]])
    np.testing.assert_allclose(study._nearest(views, 0, a, b), np.mean(rows, 0), rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="disjoint"):
        study._nearest(views, a[0], a, b)


def test_matched_strata_require_same_sign_bin_support_and_strict_rankings():
    gap = np.array([
        [.003, .004, .005, .0051, -.003, .003, .003, .020, .02001],
        [1, -1, 1, 1, 1, -1, 0, 1, -1],
        [1, -1, -1, -1, -1, 1, 1, 1, -1],
        [1, -1, 1, 1, 1, -1, 1, 1, -1],
        [1, -1, 1, -1, 1, -1, 1, 1, -1]])
    scores = np.column_stack((np.zeros(5), -gap))
    valid = np.ones(10, bool)
    valid[6] = False
    values = np.arange(10, dtype=float)
    row, matches = study._cell(np.array([0]), np.arange(1, 10), scores, valid,
                               np.ones(10), [values[:, None]] * 5)
    assert row["supported"] == [2, 3, 0, 1]
    assert row["near2"][2][0] == 1  # Half tie on AB, ABmean correct.
    assert np.sum(row["near2"]) == 16 and np.sum(row["full2"]) == 18
    assert len(matches[1]) == 1 and matches[1][0][:2] == (0, 3)
    assert not matches[2]
    np.testing.assert_array_equal(matches[1][0][2][:5], 0.)


def test_equal_positive_and_pair_weights_differ():
    zero, one = np.r_[np.zeros(5), np.eye(9)[0]], np.r_[np.ones(5), np.eye(9)[8]]
    out = study._matched([(0, 2, zero), (0, 3, zero), (1, 2, one)])
    study._check_matching(out, 3)
    assert (out["pairs"], out["positives"], out["negatives"]) == (3, 2, 2)
    np.testing.assert_allclose(out["closer"], 1/3)
    np.testing.assert_allclose(out["equal_positive"], .5)
    out["joint"] = np.eye(9)[4].tolist()
    with pytest.raises(ValueError, match="joint"):
        study._check_matching(out, 3)


def test_public_report_reproduces_locked_rankings():
    report = _read("ab_neighbors")
    study.check_public(report)
    summary = report["summary"]
    np.testing.assert_array_equal(np.sum(summary["full"], axis=1), [10441885, 14260, 13730, 637448])
    np.testing.assert_array_equal(np.sum(summary["near"], axis=1), [69232, 7221, 6728, 58806])
    report["folds"][0]["cells"]["only/norm"]["full2"][0][0] += 2
    with pytest.raises(ValueError, match="rankings"):
        study.check_public(report)
