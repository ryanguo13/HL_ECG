"""These checks need only published aggregates and artificial endpoints."""

import numpy as np
import pytest

from scripts.next_hl import aa_matched as audit
from scripts.next_hl.order_ledger import _read


def test_phase_split():
    a = np.arange(3350) / 100
    w = np.ones(3350)
    w[2303:2711] = 0
    w[3062:] = 0
    w[2804:2996] = np.arange(192) / 192
    x = np.stack([a, a])
    x[1, 2804:2996] = a[2804:2996].reshape(16, 12)[::-1].ravel()
    block = audit._parts(x, w)
    np.testing.assert_allclose(block.sum(1), x @ w)
    np.testing.assert_allclose(block[0, -3], block[1, -3])
    np.testing.assert_allclose(block[0, -2], -block[1, -2])
    assert block[0, -2] != 0
    w[2303] = 1
    with pytest.raises(ValueError):
        audit._parts(x, w)


def test_same_side_equal_weight_and_half_tie():
    # Two supported strata. A duplicate NORM endpoint does not upweight the first.
    y = np.eye(5, dtype=bool)[[1, 0, 4, 3, 0, 4, 2, 0, 0, 4, 3]]
    score = np.repeat(np.array([0., -.005, -.001, -.003, 0., 0., 0., -.005, .003, .004, -.025])[:, None], 3, 1)
    score[0, 1] = .02
    v = np.zeros((len(y), len(audit.PARTS)))
    v[:, 0] = score[:, 0]
    row = audit._pool(y, score, v)
    assert row["pairs"] == [3, 2, 2] and row["strata"] == 2
    assert np.allclose(np.array(row["means"])[:, -3:], [.25, 0, .25])
    assert np.allclose(np.array(row["means"])[:, 0], [.0025, .0005, .0015])
    with pytest.raises(ValueError, match="common support"):
        audit._pool(y, score, v, multiple=True)


def test_published():
    data = _read("aa_matched")
    assert data["groups"] == list(audit.GROUPS)
    assert data["fields"] == list(audit.FIELDS)
    assert data["arms"] == list(audit.ARMS)
    for key in ("only", "multiple"):
        rows = data["folds"][key]
        assert max(r["error"] for r in rows) < 2e-10
        assert audit.summary(rows) == data["summary"][key]
        rows[0]["means"][1][0] += .001
        with pytest.raises(AssertionError):
            audit.summary(rows)
