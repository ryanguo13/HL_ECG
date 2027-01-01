"""Synthetic incidence, signed matching, and grouped-fit aggregate checks only."""

import numpy as np
import pytest

from scripts.next_hl import ac_matched as ac
from scripts.next_hl.order_ledger import _read


def test_incident_reordering_and_ties():
    # Scores are integers on purpose. Ties occur on both sides and across arms.
    rng = np.random.default_rng(702)
    a, b = [rng.integers(-1, 2, size=(k, len(ac.ARMS))).astype(float) for k in (3, 7)]
    x, y = ac._incident(a, b)
    gap = a[:, None] - b
    loss = np.where(gap < 0, 2, np.where(gap > 0, 0, 1))
    delta = loss[:, :, [2, 3, 0]] - loss[:, :, [1]]
    assert np.any(abs(delta) == 1)
    np.testing.assert_array_equal(x, delta.sum(1))
    np.testing.assert_array_equal(y, delta.sum(0))
    np.testing.assert_array_equal(ac._gain2(gap.reshape(-1, len(ac.ARMS))), delta.reshape(-1, 3))
    z, w = ac._incident(a[::-1], b[::-1])
    np.testing.assert_array_equal(z, x[::-1])
    np.testing.assert_array_equal(w, y[::-1])


def test_equal_positive_then_stratum_with_duplicated_group_and_missing_support():
    # Two common strata on the first positive, one on the second, none on the third.
    i = np.repeat([0, 1, 2], [7, 3, 2])
    j = np.arange(len(i))
    g = np.array([0, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1])
    m = np.ones((len(i), len(ac.ARMS)))
    m[:, 0] = np.repeat([.005, 0., -.02, .005], [4, 3, 3, 2])
    m[0, 1] = 0
    band = ac._bins(m[:, 0]).astype(int)
    assert set(band) == {-4, 0, 1}
    panel = ac._pool(i, j, band, g, 3, m)
    ac._check_pool(panel)
    assert (panel["positives"], panel["negatives"], panel["strata"]) == (2, 10, 3)
    assert panel["near_pairs"] == [5, 4, 3] and panel["pairs"] == [4, 3, 3]
    np.testing.assert_allclose(np.asarray(panel["loss"])[:, :2],
                               [[.625, .0625], [.625, 0], [.625, 0]])
    assert panel["matched_gain2"][0] == [-1, -1, 2]
    with pytest.raises(ValueError, match="common matched"):
        ac._pool(i[:2], j[:2], band[:2], g[:2], 3, m[:2])


def test_controls_require_both_disagreements_and_both_common_outcomes():
    # Two positives of different types. In each of four negative types provide
    # all four strict states plus a tie on AC. Both positives use the same negatives.
    y = np.eye(5, dtype=bool)[[1, 1] + [0]*5 + [4]*5 + [2]*5 + [0]*5]
    y[1, 3] = y[-5:, 3] = True
    raw = np.zeros((len(y), len(ac.ARMS)))
    raw[2:, 0] = -.005
    raw[2:, 1] = np.tile([-1, -1, 1, 1, 0], 4)
    raw[2:, 2:4] = np.tile([-1, 1, -1, 1, 1], 4)[:, None]
    pos, neg = ac._labels(y)
    types, controls = ac._matched(pos, neg, raw)
    assert types["only"]["pairs"] == [5, 5, 5]
    assert types["only"]["loss"][0][1] == .5
    for ref in ac.REFS[:2]:
        panel = controls[ref]["MI"]
        ac._check_pool(panel, ref)
        assert panel["pairs"] == [8]*4 and panel["negatives"] == 16
        assert controls[ref]["MI_norm"]["strata"] == 2
        assert controls[ref]["MI_only"]["strata"] == 2
    # Other types cannot donate their common-wrong member across the type boundary.
    # A common-wrong NORM on the wrong side of zero cannot substitute either.
    raw[5, 0] = .005
    with pytest.raises(ValueError, match="common matched"):
        ac._matched(pos, neg, raw)


def test_public_endpoints_and_matching():
    data = _read("ac_matched")
    ac.check_public(data)
    rows = data["folds"]
    assert sum(r["types"]["only"]["positives"] for r in rows) == 915
    assert sum(r["controls"]["ACdiag"]["MI"]["strata"] for r in rows) == 1135
    a = np.sum([r["norm_bands"][p]["ACcross"] for r in rows for p in ac.POS], axis=0)
    assert a.sum(0).tolist() == [4375, 716, -1164]
    assert a[[2, 6]].sum(0).tolist() == [156, -6, -116]


@pytest.mark.parametrize("mutation", ["support", "sign", "gain", "matching", "band", "order"])
def test_public_rejects_drift(mutation):
    doc = _read("ac_matched")
    row = doc["folds"][0]
    if mutation == "support":
        row["concordance"]["MI"]["negative"][0][0] += 1
    elif mutation == "sign":
        row["trade"]["only"]["ACcross"][0][1] = 1
    elif mutation == "gain":
        row["trade"]["other"]["ACdiag"][8][4] += 2
    elif mutation == "matching":
        row["controls"]["ACcross"]["MI"]["loss"][1][1] = .5
    elif mutation == "band":
        row["types"]["other"]["near_gain2"][0][0] += 2
    else:
        doc["folds"].reverse()
    with pytest.raises(ValueError):
        ac.check_public(doc)
