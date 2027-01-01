"""Checks for the grouped-fit AC moment identity and fixed-head accounting."""

import numpy as np
import pytest

from scripts.next_hl.ac_origin import GROUPS, TERMS, decompose, margins
from scripts.next_hl.order_ledger import _read


@pytest.mark.parametrize("constant", [True, False])
def test_exact_mean_or_fluctuation(constant):
    q = np.zeros((4, 24))
    q[:, 0] = 1
    q[0, 1] = np.nextafter(0., 1.)
    q[0, 2] = 1e-30
    u = np.zeros((4, 24, 16))
    u[:, :, 0] = np.array([1, 1, 1, 1] if constant else [-1, 1, 1, -1])[:, None]
    u[:, :, 1] = -u[:, :, 0]
    code, parts, stats, err = decompose(q, u, np.ones(24)/24, np.ones(576))
    assert err < 1e-14 and stats[:3].tolist() == [21, 23, 23]
    assert code[0] == pytest.approx(-1 / np.sqrt(2))
    assert parts[int(constant)] == 0 and parts[3] == 0
    assert parts[2] < 0 and parts.sum() == pytest.approx(code.sum())


def test_signed_cancellation_and_margins():
    q = np.full((2, 24), 1/24)
    u = np.zeros((2, 24, 16))
    u[0, :, 0] = 2.
    u[1, :, 1] = 2.
    u[:, :, 2] = 1.
    w = np.zeros(576)
    w[0] = 1.
    c, parts, _, _ = decompose(q, u, np.ones(24)/24, w)
    assert c[0] == 0 and parts[2] > 0 and parts[2] == -parts[3]
    with pytest.raises(ValueError):
        decompose(-q, u, np.ones(24)/24, w)
    summary = margins(np.array([True, False, False]), np.zeros(3), np.array([0., -1., 1.]),
                      np.arange(12.).reshape(3, 4))
    assert summary["fixed"] == dict(count=.5, margin=[-4.]*4)
    assert summary["introduced"] == dict(count=.5, margin=[-8.]*4)
    np.testing.assert_allclose(np.sum(summary["paths"], axis=1), 0.)


def test_all_folds_and_endpoints():
    result = _read("ac_origin")
    cases = _read("cross_cases")["groups"]
    assert result["terms"] == list(TERMS)
    assert sum(r["support"] for r in result["folds"]) == 17046
    assert sum(r["records"] for r in result["folds"]) == 17072
    for i, row in zip(range(5), result["folds"], strict=True):
        assert row["outer"] == i and max(row["errors"].values()) < 2e-10
        zero, tiny, low, low2, norm2, a, b, total = row["totals"]
        assert 0 <= zero <= tiny <= low <= 24 * row["support"]
        assert 0 < low2 < norm2 == pytest.approx(row["support"]/2)
        assert abs(a-b) <= total <= a+b
        for g in GROUPS:
            summary, ref = row["groups"][g], cases[g]["folds"][i]
            assert summary["pairs"] == ref["pairs"]
            delta = ref["arms"]["ACdiag"]["loss"] - ref["arms"]["AC"]["loss"]
            assert summary["fixed"]["count"] - summary["introduced"]["count"] == delta
            assert np.shape(summary["paths"]) == (6, 3)
            np.testing.assert_allclose(np.sum(summary["paths"], axis=1),
                                       delta / ref["pairs"], atol=2e-15, rtol=0)
