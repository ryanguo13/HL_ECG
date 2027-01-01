"""Grouped-fit P score reconstruction, paired margins and AUROC attribution."""

import json

import numpy as np
import pytest

from scripts.next_hl import p_margins as pm


def test_components_use_separate_P_blocks_and_both_old_blocks():
    rng = np.random.default_rng(42)
    old, code = rng.normal(size=(11, 7)), rng.normal(size=(11, 408))
    k, p = rng.normal(size=(7, 5)), rng.normal(size=(415, 5))
    parts = pm._terms(old, code, k, p, 3)
    np.testing.assert_allclose(parts[..., 0], code[:, :24] @ p[3:27])
    np.testing.assert_allclose(parts[..., 1], code[:, 24:] @ p[27:411])
    target = np.column_stack((old[:, :3], code, old[:, 3:])) @ p
    np.testing.assert_allclose(old @ k + parts.sum(2), target, atol=1e-12)
    with pytest.raises(ValueError, match="layout"):
        pm._terms(old, code[:, :-1], k, p, 3)


def test_mixed_norm_labels_partition_MI_pairs_and_each_permutation():
    labels = np.array([[0, 1, 0, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 0, 0],
                       [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]], bool)
    masks = pm._masks(labels)
    members = [np.flatnonzero(masks[k][1]).tolist() for k in pm.CELLS]
    assert members == [[0, 3], [0, 2, 4], [1, 3], [1, 2, 4]]
    raw = np.array([[1., 0., 1., 0., 1.], [0., 1., 0., 1., 1.]])
    terms = np.column_stack((raw[1], -raw[0], np.zeros(5)))
    rows = {k: pm._pairs(labels[m, 1], raw[:, m], terms[m])
            for k, (c, m) in masks.items() if c == "MI"}
    pm._check_mi(rows)
    rows["MI_only"][1][2, 0] += .1
    with pytest.raises(AssertionError):
        pm._check_mi(rows)


def test_weighted_gap_means_with_ties_and_inclusive_near_boundary():
    truth = np.array([1, 1, 0, 0], bool)
    raw = np.array([[0., .02, 0., .05], [.03, .01, .01, .03]])
    parts = np.column_stack((raw[1], -raw[0], np.zeros(4)))
    row, effects = pm._pairs(truth, raw, parts)
    # Positive 0 improves a tie and an inversion by half each. Positive 1
    # loses half on one pair and retains the other inversion.
    np.testing.assert_array_equal(row["mass"], [1., .5, 1.5, 2.])
    assert row["near_net"] == 0
    np.testing.assert_allclose(effects.sum(1), .125)
    m = pm._margins(row)
    np.testing.assert_allclose(m["fixed"]["mean"], [-.025, .01, .035, .01, .025, 0.])
    np.testing.assert_allclose(m["near_K"]["mean"], [.01, .01, 0., .01, -.01, 0.])
    with pytest.raises(ValueError, match="do not close"):
        pm._pairs(truth, raw, parts * 0)


def test_public_P_folds_restore_registered_groups_and_all_MI_contributions():
    out = json.loads((pm.PUBLIC / "p_margins.json").read_bytes())
    locks = json.loads((pm.PUBLIC / "grouped_occupancy.json").read_bytes())["folds"]
    assert out["records"] == 17072 and out["max_abs_replay_error"] < pm.ATOL
    assert (out["NORM_with_MI"], out["NORM_without_MI_with_other"]) == (1, 352)
    assert out["terms"] == list(pm.TERMS) and out["fields"] == list(pm.FIELDS)
    groups = out["groups"]
    for key, group in groups.items():
        weighted, terms = [], []
        for i, row in enumerate(group["folds"]):
            m = row["margins"]
            a, b, shared = (m[k]["mass"] for k in pm.SETS[:3])
            assert sum(row["terms"]) == pytest.approx((a - b) / row["pairs"], abs=1e-14)
            if key in ("MI", "MI_only", *pm.GUARDS):
                for arm, loss in (("K", a + shared), ("P", b + shared)):
                    ref = locks[arm][i]["classes" if key == "MI" else "groups"][key]
                    assert (loss, row["pairs"]) == (ref["loss"], ref["pairs"])
            terms.append(row["terms"])
            weighted.append(np.array(row["terms"]) * row["pairs"] / row["denominator"])
        np.testing.assert_allclose(group["terms"], np.mean(terms, axis=0), atol=1e-14)
        np.testing.assert_allclose(group["contribution"], np.mean(weighted, axis=0), atol=1e-14)
        for sub in group["margins"].values():
            k, p, change, q, s, old = sub["mean"]
            np.testing.assert_allclose([p - k, q + s + old], change, rtol=0, atol=3e-10)
    sums = np.sum([groups[k]["contribution"] for k in pm.CELLS], axis=0)
    np.testing.assert_allclose(sums, groups["MI"]["terms"], atol=1e-14)
    hyp = out["HYP_no_STTC"]
    assert hyp["fn"] == [607, 598]
    assert hyp["score_effect"] + hyp["cut_effect"] == -9
    assert hyp["states"]["new_miss"]["n"] - hyp["states"]["recovered"]["n"] == -9
