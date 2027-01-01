"""Reconstruct AL fold margins from published counts, including tie and support cases."""
from fractions import Fraction

import numpy as np
import pytest

from scripts.next_hl import al_sensitivity as a
from scripts.next_hl.order_ledger import _read


def test_endpoint_removal_uses_both_sides_and_excludes_nonmembers():
    y = np.array([True, True, False, False, True])
    x = np.array([[2, 1, 1, 0, 9], [1, 0, 1, 2, -1]])
    full, values = a._contrast(a._counts(y, x, np.arange(5) < 4), 0, 1)
    assert full == Fraction(3, 4)
    for i in range(5):
        ids = [k for k in range(4) if k != i]
        cost = [np.mean([(v[p] < v[n]) + .5 * (v[p] == v[n])
                         for p in ids if y[p] for n in ids if not y[n]]) for v in x]
        assert values[i] == cost[1] - cost[0]


def test_strict_zero_and_inclusive_minimum():
    v = Fraction(1, 10000)
    r = a._row([(v, [v, -4*v, -5*v])] * 5, v)
    assert r["below_by_fold"] == [2]*5
    assert r["nonpositive_by_fold"] == [2]*5
    assert r["record"]["ties"] == r["record"]["negative"] == 5


@pytest.mark.parametrize("name", a.MODELS[1:])
def test_locked_counts(name):
    data = _read("al_sensitivity")
    assert data["split"] == "fit" and data["n"] == 17072
    groups = _read("warp_cases")["groups"]
    for key, row in data["vs"][name].items():
        keys = {"macro": a.CLASSES, "target": ("STTC", "HYP")}.get(key, (key,))
        folds = np.mean([[(r["arms"][name]["loss"]-r["arms"]["AL"]["loss"])/r["pairs"]
                          for r in groups[k]["folds"]] for k in keys], axis=0)
        np.testing.assert_allclose(row["folds"], folds, atol=1e-16, rtol=0)
        np.testing.assert_allclose(row["omit"], (sum(folds)-folds)/4, atol=1e-16, rtol=0)
        assert abs(row["delta"] - folds.mean()) < 1e-16
        s = row["record"]
        assert s["n"] == data["n"] and s["low"] <= row["delta"] <= s["high"]
        assert s["negative"] + s["ties"] == sum(row["nonpositive_by_fold"])
        if "below_by_fold" in row:
            assert sum(row["below_by_fold"]) == s["below_margin"]


def test_fragile_margins():
    d = _read("al_sensitivity")["vs"]
    assert d["AC"]["macro"]["below_by_fold"] == [0, 1, 1, 2, 0]
    assert d["ALsame"]["STTC_MI"]["nonpositive_by_fold"] == [2, 1, 0, 0, 1]
    assert d["ALsame"]["HYP_no_STTC"]["record"]["high"] < 0
    assert all(d[k]["macro"]["record"]["low"] > 0 for k in a.warp.CONTROLS)
