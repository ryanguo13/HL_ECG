"""Stable triplets use the original grouped-fit score and label constraints."""

import numpy as np
import pytest

from scripts.next_hl.ak_timing import BASE, HEADS, _paired, _stats
from scripts.next_hl.order_ledger import _read


def test_pair_requires_all_signs_and_identical_negative_labels():
    raw = np.broadcast_to(np.array([0., -.01, .018, .009, .010])[:, None], (5, 6)).copy()
    raw[3, -1] = 0
    labels = np.zeros((5, 5), bool)
    labels[4, 2] = True
    r = _paired([0], np.arange(1, 5), labels, raw, np.zeros((5, len(BASE))))
    assert r.tolist() == [[0, 1, 2]]
    d = _stats(r, {"a": np.array([1., 0., 2., 4., 1.])}, raw)
    assert d["a"]["closer"] == .5 and d["a"]["higher"] == 1
    assert _stats(r[:0], {}, raw)["n"] == 0


@pytest.mark.parametrize("name", ["STTC_MI", "HYP_no_STTC"])
def test_matching_support_and_timing_identity(name):
    d = _read("ak_timing")
    assert d["heads"] == list(HEADS) and d["controls"] == list(BASE)
    assert len(d["folds"]) == 5
    for f in d["folds"]:
        for v in f[name].values():
            n = v["n"]
            assert 0 < n <= f[name]["all"]["n"]
            assert 2 <= v["negatives"] <= 2*n
            assert max(v["gaps"]) <= .05*n and max(v["gaps"]) <= 2*min(v["gaps"])
            for prefix in ("Q_", "R_", "Q_mv_", "R_mv_"):
                assert v[prefix+"excess"]["sums"] == pytest.approx(
                    np.subtract(v[prefix+"match"]["sums"], v[prefix+"wrong"]["sums"]))
                for k in ("time", "match", "wrong", "excess"):
                    assert 0 <= v[prefix+k]["closer"] <= n
                    assert 0 <= v[prefix+k]["higher"] <= n
