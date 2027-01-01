import numpy as np
import pytest

from scripts.next_hl import v_support as audit
from scripts.next_hl.enrichment_effects import ARMS, changes
from scripts.next_hl.order_ledger import _read


def test_support_is_per_side_and_missing_is_not_sparse():
    x = np.array([[1., .999, 3., 0.], [0., 0., 0., 0.]])
    y = np.array([[1., 1., .5, .01], [0., 0., 0., 0.]])
    valid = np.array([True, False])
    np.testing.assert_array_equal(audit._support(x, y, valid), [[0, 1, 2, 3], [4] * 4])
    for bad in (-1., np.nan, np.inf):
        x[0, 3] = bad
        with pytest.raises(ValueError, match="grid counts"):
            audit._support(x, y, valid)


def test_scatter_sums_axes_within_component_before_absolute_value():
    x = np.zeros((2, 408))
    w = np.ones((408, 5))
    x[0, [23, 24, 39, 40, -1]] = [2, -3, 3, 4, -5]
    w[:, 1] *= -2
    values = audit._components(x, w)
    np.testing.assert_array_equal(values[0, 0, 0], [0., 0., 6.])
    np.testing.assert_array_equal(values[0, 1, 0], [0., 4., 4.])
    np.testing.assert_array_equal(values[0, -1, 1], [-4., 10., 10.])
    assert not values[1].any()
    with pytest.raises(ValueError, match="relative"):
        audit._components(x[:, 1:], w)


def test_mixed_attribution_and_missing_pairs_keep_signs():
    # The four same-component comparisons are HH, HL, LH, LL respectively.
    status = np.array([[0, 0, 1, 3], [0, 2, 0, 1], [4] * 4])
    r = np.array([[1, -4, 1, -1], [1, 2, 3, 0], [0] * 4], dtype=float)
    terms = np.stack((r, -r, np.abs(r)), axis=-1)
    row = audit._row()
    raw = np.zeros((4, 3))
    audit._accumulate(row, np.array([0]), np.array([1]), status, terms, raw, 1)
    np.testing.assert_array_equal(row["joint"][:, 1], [0., -6., -2., -1., 0.])
    np.testing.assert_array_equal(row["joint"][:, 4], [0., 6., 2., 1., 0.])
    np.testing.assert_array_equal(row["own"][:, 1], [-7., 1., -2., -1., 0.])
    np.testing.assert_array_equal(row["own"][:, 3], [9., 1., 2., 1., 0.])
    np.testing.assert_array_equal(row["mixed"], [[2., -7., 7., 7., 7.], [2., -1., 1., 3., 3.]])
    audit._accumulate(row, np.array([0, 2, 2]), np.array([2, 1, 2]), status, terms, raw, .5)
    np.testing.assert_array_equal(row["missing"], [.5] * 3)
    np.testing.assert_array_equal(row["joint"][-1], [6., -4.5, 4.5, 6.5, 6.5])
    np.testing.assert_array_equal(row["own"][-1], [8., 0., 0., 0., 0., 0.])


def test_tie_layers_and_near_control_use_saved_ranks():
    truth = np.array([True, False, False, False, False, False])
    # The first negative ties D, and the second ties V. The third ties all arms.
    raw = np.array([[0., -.01, .1, 0., -.02, -.03], [0., -.2, .2, 0., -.3, -.3],
                    [0., 0., -.2, 0., -.1, .1], [0., .1, 0., 0., -.2, .3]])
    bits = dict(positive=1, negative=5, rank2={"0011": 3, "0001": 1, "1101": 1,
                                               "1100": 1, "1111": 1, "0000": 3})
    expected, _ = changes(bits, ARMS)
    state = np.zeros((6, 1), dtype=int)
    terms = np.zeros((6, 1, 3))
    terms[:, 0, 0] = np.arange(6)
    rows = audit._pairs(truth, raw, state, terms, expected)
    assert [rows[k]["n"] for k in audit.COHORTS] == [2, .5, 1, 1, 1, 3, 1.5, .5, .5, 0]
    assert rows["011_introduced"]["own"][0, 1] == -5.5
    assert rows["001_introduced"]["own"][0, 1] == -.5
    assert audit._summary(rows["001_fixed"])["joint"] is None
    expected["011"][1] += 1
    with pytest.raises(ValueError, match="patterns"):
        audit._pairs(truth, raw, state, terms, expected)


def test_public_support_matches_patterns_and_pooling_without_private_data():
    report, cases = _read("v_support"), _read("enrichment_cases")
    assert report["split"] == "fit" and report["records"] == 17072
    assert report["arms"] == list(ARMS) and report["folds"] == list(range(5))
    assert report["max_margin_error"] <= 2e-10 and sum(report["missing"]) == 26
    assert report["fold_fields"] == list(audit.FOLD_FIELDS)
    assert set(report["groups"]) == set(audit.GROUPS)
    for group, panel in report["groups"].items():
        for fold, ref in zip(panel["folds"], cases["groups"][group]["patterns"], strict=True):
            expected, _ = changes(ref, cases["models"])
            for j, name in enumerate(("fixed", "introduced")):
                assert fold[name][0] * 2 == sum(v[j] for k, v in expected.items() if k[-1] == "1")
                for bits in ("011", "001"):
                    assert fold[bits + "_" + name][0] * 2 == expected[bits][j]
            assert fold["shared"][0] * 2 == sum(v[0] for k, v in expected.items() if k[-1] == "0")
        for cohort in audit.COHORTS:
            row = panel["pooled"][cohort]
            folds = np.array([f[cohort] for f in panel["folds"]])
            np.testing.assert_array_equal(folds[:, :4].sum(0), [row["n"], *row["missing"]])
            joint, own, mixed = (np.array(row[k]) for k in ("joint", "own", "mixed"))
            np.testing.assert_allclose([joint[:, 0].sum(), own[:, 0].sum()], [24, 48], rtol=0, atol=3e-10)
            np.testing.assert_allclose(joint[:, 1:3].sum(0), own[:, 1:3].sum(0), rtol=0, atol=5e-10)
            np.testing.assert_allclose(joint[1:3, 1:3].sum(0), mixed[:, 1:3].sum(0), rtol=0, atol=3e-10)
            assert (own[:, 5] >= own[:, 4]).all() and not own[-1, 1:].any()
            cols = np.r_[own[0, 1:], own[1:4, 1:].sum(0), joint[3, 4], joint[:, 4].sum()]
            np.testing.assert_allclose(np.average(folds[:, 4:], axis=0, weights=folds[:, 0]),
                                       cols, rtol=0, atol=4e-10)
