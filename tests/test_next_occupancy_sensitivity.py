"""Brute-force fixed-head removal with unequal supports and tied ranks."""

from fractions import Fraction

import numpy as np
import pytest

from scripts.next_hl import occupancy_sensitivity as s
from scripts.next_hl.order_ledger import _read


def _macro(y, p, ref):
    values = []
    for k, t in enumerate(y.T):
        def loss(a):
            gap = a[t, k, None] - a[~t, k]
            return int((gap < 0).sum()) * 2 + int((gap == 0).sum())
        values.append(Fraction(loss(ref)-loss(p), 2*int(t.sum())*int((~t).sum())))
    return sum(values) / 5


def test_every_synthetic_removal_matches_explicit_reranking():
    rng = np.random.default_rng(2045)
    data, p_counts, ref_counts = [], [], []
    for i in s.FOLDS:
        y = np.stack([rng.permutation(np.arange(10 + i) < (3 + j)) for j in range(5)], 1)
        p, ref = rng.integers(-2, 3, (2, *y.shape))
        data.append((y, p, ref))
        p_counts.append(s._fold(y, p))
        ref_counts.append(s._fold(y, ref))
    actual = s._compare(p_counts, ref_counts)
    full = [_macro(*batch) for batch in data]
    base = sum(full) / 5
    assert actual["delta"] == float(base)
    all_values = []
    for i, (y, p, ref) in enumerate(data):
        others = sum(full) - full[i]
        row = actual["folds"][i]
        assert row["omit_fold"] == float(others / 4)
        values = []
        for j in range(len(y)):
            keep = np.arange(len(y)) != j
            new = _macro(y[keep], p[keep], ref[keep])
            values.append((others + new) / 5)
            for src, counts in ((p, p_counts), (ref, ref_counts)):
                updated = s._fold(y[keep], src[keep])
                for k in (0, 1):
                    np.testing.assert_array_equal(updated[k], counts[i][k+2][j])
        assert row["omit_record"] == s._stats(values, base)
        all_values += values
    assert actual["omit_record"] == s._stats(all_values, base)
    assert s._compare(p_counts, p_counts)["omit_record"]["tied"] == len(all_values)


def test_ties_are_half_losses_and_equality_is_not_a_reversal():
    y = np.array([True, True, False, False])
    assert s._endpoint(y, np.array([1, 2, 1, 3])).tolist() == [3, 2, 1, 4]
    assert s._stats([Fraction(-1), Fraction(0), Fraction(1)], Fraction(2))["reversed"] == 1
    with pytest.raises(ValueError, match="empty"):
        s._endpoint(y[1:], np.ones(3))


def test_public_fold_deletions_and_record_counts_match_registered_counts():
    folds = _read("grouped_occupancy")["folds"]
    result = _read("occupancy_sensitivity")
    for ref, section in result["vs"].items():
        deltas = np.array([p["macro"]["auroc"] - b["macro"]["auroc"]
                           for p, b in zip(folds["P"], folds[ref], strict=True)])
        assert section["delta"] == pytest.approx(deltas.mean(), abs=1e-15)
        for i, row in enumerate(section["folds"]):
            assert row["omit_fold"] == pytest.approx(np.delete(deltas, i).mean(), abs=1e-15)
            assert row["omit_record"]["n"] == folds["P"][i]["n"]
        total = section["omit_record"]
        assert total["n"] == result["n"] == 17072
        for k in ("positive", "negative", "tied", "reversed"):
            assert total[k] == sum(r["omit_record"][k] for r in section["folds"])
    assert result["vs"]["Pwhole"]["omit_record"]["reversed"] == 43
