from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import ab_axes as a
from scripts.next_hl.order_ledger import _read


def test_rank_paths_include_half_ties_and_exact_endpoints():
    y = np.array([True, False, False, True])
    start = np.array([0., 0., 1., 1.])
    d = np.array([[1., 1., -1., 0.], [1., -1., 0., 0.], [2., 0., 0., -3.], [0., 0., 1., 0.]])
    end = start + d.sum(1)
    def auc(x):
        diff = x[y, None] - x[~y]
        return np.mean((diff > 0) + .5 * (diff == 0))
    results = a.paths(y, start, end, d)
    for row, order in zip(results, permutations(range(4)), strict=True):
        score = start.copy()
        for j in order:
            after = score + d[:, j]
            assert row[j] == auc(after) - auc(score)
            score = after
    with pytest.raises(ValueError):
        a.paths(y, start, end + 1., d)


def test_axis_split_does_not_confuse_occupancy_and_common_direction():
    w = np.zeros((3758, 5))
    w[2711, 1] = 2.
    w[2735:2737, 1] = [1., 3.]
    x = np.zeros((2, 408))
    x[:, 0] = 3.
    x[:, 24:40] = 4.
    x[1, 24:26] += [1., -1.]
    np.testing.assert_array_equal(a._terms("AB", np.array([22., 21.]), x, w),
                                  [[0., 6., 16., 0.], [1., 6., 16., -2.]])


def test_published_axes_sum_to_each_fold_and_respect_order():
    report = _read("ab_axes")
    cases = _read("direction_cases")["groups"]
    assert report["orders"] == [list(p) for p in permutations(range(4))]
    assert report["terms"] == list(a.TERMS) and report["folds"] == list(range(5))
    assert set(report["paths"]) == {r + "_to_" + n for r in a.ARMS[:2] for n in a.ARMS[1:] if r != n}
    for key, groups in report["paths"].items():
        ref, arm = key.split("_to_")
        assert set(groups) == set(a.GROUPS)
        for g, changes in groups.items():
            arr = np.asarray(changes)
            assert arr.shape == (5, 24, 4) and np.isfinite(arr).all()
            for row, data in zip(cases[g]["folds"], arr, strict=True):
                delta = (row["arms"][ref]["loss"] - row["arms"][arm]["loss"]) / row["pairs"]
                np.testing.assert_allclose(data.sum(1), delta, atol=1e-14, rtol=0)
                # A partial sum depends only on the terms included so far.
                seen = {}
                for order, values in zip(a.ORDERS, data, strict=True):
                    for n in range(1, 4):
                        idx = sorted(order[:n])
                        total = values[idx].sum()
                        assert abs(total - seen.setdefault(tuple(idx), total)) < 1e-14
                if key == "ABoff_to_ABs":
                    assert not data[:, 1].any()
