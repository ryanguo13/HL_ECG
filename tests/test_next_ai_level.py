"""Checks on the centering audit. No private data needed."""

import numpy as np
import pytest

from scripts.next_hl import ai_level as audit
from scripts.next_hl.order_ledger import _read


@pytest.mark.parametrize("sign", [-1, 1])
def test_constant_level_reverses_existing_af_d(sign):
    u = np.zeros((3, 16, 12))
    u[:, :, 0] = .5
    r = np.zeros((3, 12, 12))
    r[:, :, 0] = sign*.8
    row = audit._measure(u, r, r[:, 0], np.zeros((3, 12)))
    assert row[5] == pytest.approx(1.)
    assert row[6] == pytest.approx(row[7])
    assert row[8] == pytest.approx(1.)
    assert np.all(np.sign(row[-16:]) == sign)


def test_balanced_and_no_repeat():
    u = np.ones((1, 16, 12))*.1
    r = np.ones((1, 12, 12))*.3
    r[:, ::2] *= -1
    row = audit._measure(u, r, r[:, 0], np.zeros((1, 12)))
    assert row[6] == pytest.approx(0.)
    assert row[7] > 0
    assert np.isnan(row[8])


def test_same_negative_labels_strict_consensus_and_margin():
    y = np.zeros((7, 5))
    y[2, 1] = 1
    s = np.array([[0, 0], [-.02, -.01], [.02, .03], [.01, -.03], [.05, .04],
                  [.01, 0], [.03, .01]])
    result = audit._paired(np.array([0]), np.arange(1, 7), y, s, np.zeros((7, 3)))
    assert result.tolist() == [[0, 1, 6]]
    assert not len(audit._paired(np.array([0]), np.arange(1, 6), y, s, np.zeros((7, 3))))


def test_public_centering():
    data = _read("ai_level")
    assert data["all"]["n"] == 17054 and data["all"]["beats"] == 195714
    for key in ("n", "repeat", "beats"):
        assert data["steady"][key]+data["other"][key] == data["all"][key]
    assert data["steady"]["share"] >= .75 > data["other"]["share"]
    assert len(data["folds"]) == 5
    for row in data["folds"]:
        for group in audit.GROUPS:
            x = row[group]
            assert x["steady"]["n"]+x["other"]["n"] <= x["positive"]
            for key in ("steady", "other"):
                t = x[key]
                assert 0 < t["distinct_neg"] <= min(x["negative"], 2*t["n"])
                assert max(t["start"]) <= .05
                assert set(t["controls"]) == set(audit.CONTROLS)
                for a, b, count in t["distances"].values():
                    assert min(a, b, count) >= 0 and count <= t["n"]
