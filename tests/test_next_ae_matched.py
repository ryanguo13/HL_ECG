"""Checks that need only synthetic arrays or the published grouped-fit report."""

import numpy as np
import pytest

from scripts.next_hl import ae_matched as m


def test_phase_projection_reconstructs_inner_products():
    x = np.arange(2*1584).reshape(2, -1) % 53 - 25.
    w = np.sin(x[0]).reshape(2, -1)
    a = m._split(x)
    np.testing.assert_allclose(a[:, ::2] + a[:, 1::2], x.reshape(2, 2, -1), atol=1e-13)
    np.testing.assert_allclose((a[:, ::2]*a[:, 1::2]).sum(2), 0, atol=1e-10)
    np.testing.assert_allclose((a*np.repeat(w, 2, 0)).sum((1, 2)), x @ w.ravel(), atol=1e-10)
    reverse = x.reshape(2, 2, 12, 66)[:, :, ::-1].reshape(2, -1)
    np.testing.assert_array_equal(m._split(reverse)[:, ::2], a[:, ::2])


def test_shared_signs_label_match_support_and_ties():
    y = np.array([[1, 0], [0, 0], [0, 0], [0, 1], [0, 1], [0, 0], [0, 0]], bool)
    raw = np.tile([0., -2, 1, -1, 3, -.2, .2], (4, 1))
    valid = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    raw[3, 5] = 0
    np.testing.assert_array_equal(m._triples(y, 0, raw, valid), [[0, 1, 2]])
    raw[1, 2] = -1
    np.testing.assert_array_equal(m._triples(y, 0, raw, valid), [[0, 3, 4]])
    valid[3] = False
    assert m._triples(y, 0, raw, valid).shape == (0, 3)


def test_symmetric_distance_counts_half_and_missing_balance_fails():
    y = np.array([[1], [0], [0]], bool)
    raw = np.tile([0., -1., 2.], (4, 1))
    args = (np.ones(3, bool), np.zeros((3, 1)), np.zeros((3, 288)), [np.zeros((3, 4, 792))]*2)
    assert m._match(y, 0, raw, *args)["balanced"]["closer"] == [.5]*len(m.VIEWS)
    raw[:, 2] += .1
    with pytest.raises(ValueError, match="No matched"):
        m._match(y, 0, raw, *args)


def test_all_rank_effects_restore_published_losses():
    report = m._read("ae_matched")
    m.check_public(report)
    report["folds"][2]["groups"]["STTC_MI"]["effects"]["AE"][1] += .5
    with pytest.raises(ValueError, match="ranking change"):
        m.check_public(report)


def test_reject_invalid_matched_support():
    report = m._read("ae_matched")
    report["folds"][4]["groups"]["HYP"]["matched"]["balanced"]["n"] = 0
    with pytest.raises(ValueError, match="matched comparison"):
        m.check_public(report)
