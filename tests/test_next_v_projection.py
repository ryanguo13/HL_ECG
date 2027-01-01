"""Raw-unit common-column identity and the published V substitution audit."""

import json

import numpy as np
import pytest

from scripts.next_hl import v_projection as audit
from scripts.next_hl.split import PUBLIC


def test_substitution_in_original_units_with_masked_and_constant_columns():
    rng = np.random.default_rng(319)
    x = rng.normal(size=(51, 6))
    x -= x.mean(0)
    x[:, -1] = 0
    h = rng.normal(size=(51, 2))
    h -= h.mean(0)
    scale = np.array([1., 1., 1., .1, .3, 0.])
    free = np.ones((6, 2), bool)
    free[3:5, 1] = False
    penalty = np.arange(1., 13.).reshape(6, 2)
    delta = np.zeros_like(penalty)
    for j in range(2):
        use = free[:, j]
        design = x[:, use] * scale[use]
        lhs = design.T @ design + np.diag(penalty[use, j])
        delta[use, j] = scale[use] * np.linalg.solve(lhs, design.T @ h[:, j])
    change = h - x @ delta
    assert audit._identity(x, delta, change, scale, free, penalty) < 1e-12
    with pytest.raises(ValueError, match="projection"):
        audit._identity(x, delta, -change, scale, free, penalty)
    for index in ((3, 1), (5, 0)):
        bad = delta.copy()
        bad[index] = .01
        with pytest.raises(ValueError, match="constrained"):
            audit._identity(x, bad, change, scale, free, penalty)


def test_signed_parts_and_prediction_error():
    h = np.array([[1.], [2.], [-2.]])
    parts = np.stack((-.2*h, .6*h), axis=2)
    residual = np.array([[-1.], [2.], [3.]])
    gain = np.mean(residual**2 - (residual - .6*h)**2)
    np.testing.assert_allclose(audit._stats(h, parts, residual),
                               [[.4, .36, .6*np.sqrt(3), gain, -.2, .6]])
    with pytest.raises(ValueError, match="zero"):
        audit._stats(0*h, parts, residual)


def test_public_projection_table():
    report = json.loads((PUBLIC / "v_projection.json").read_bytes())
    assert report["classes"] == list(audit.CLASSES)
    assert report["fields"] == list(audit.FIELDS)
    assert report["grid"] == list(audit.CELL)
    rows = report["partitions"]
    assert max(r["max_projection_error"] for r in rows) < 1e-7
    assert max(r["max_score_error"] for r in rows) < 2e-10
    assert report["summary"] == audit.summarize(rows)
    for row in rows:
        for panel in row["arms"].values():
            for share, energy, *_ in panel["train"]:
                assert 0 <= share <= 1
                assert 0 <= energy <= 1 - share + 1e-11
    with pytest.raises(ValueError, match="Incomplete"):
        audit.summarize(rows[:-1])
