"""Synthetic pair identities, exact half ties and public aggregate checks."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.next_hl import energy_overlap as audit


def test_all_pair_outcomes_including_partial_ties_and_chunk_boundary():
    # 243 positives against one negative, one row per possible five-arm outcome.
    loss = np.array(list(product([0., .5, 1.], repeat=5))).T
    raw = np.column_stack([.5 - loss, np.zeros(5)])
    truth = np.arange(raw.shape[1]) < loss.shape[1]
    row = audit._fold(truth, raw)
    counts = audit._counts(row)
    assert row["pairs"] == 243 and set(row["ties"].values()) == {81}
    fixed = (loss[0] - loss).clip(min=0)
    added = (loss - loss[0]).clip(min=0)
    assert counts["all_fixed"] == fixed[1:].min(axis=0).sum()
    assert counts["all_introduced"] == added[1:].min(axis=0).sum()
    assert counts["none_fixed"] == loss.min(axis=0).sum()
    assert counts["none_introduced"] == (1. - loss).min(axis=0).sum()
    for i, k in enumerate(audit.MODELS):
        arm = counts["arms"][k]
        assert arm["loss"] == loss[i].sum()
        for field, cost in (("fixed", fixed), ("introduced", added)):
            assert arm[field] == cost[i].sum()
            if i:
                other = np.delete(cost, i, axis=0).max(axis=0)
                assert arm["unique_" + field] == (cost[i] - other).clip(min=0).sum()
    for i, j in combinations(range(5), 2):
        direct = counts["direct"][audit.MODELS[i] + "_to_" + audit.MODELS[j]]
        assert direct["fixed"] == (loss[i] - loss[j]).clip(min=0).sum()
        assert direct["introduced"] == (loss[j] - loss[i]).clip(min=0).sum()
        assert direct["shared_loss"] == np.minimum(loss[i], loss[j]).sum()
        assert direct["both_fixed_over_K"] == np.minimum(fixed[i], fixed[j]).sum()
        assert direct["both_introduced_over_K"] == np.minimum(added[i], added[j]).sum()


def test_half_tie_masks_and_direction():
    truth = np.array([True, False])
    raw = np.column_stack([[-1, 1, 0, 1, -1], np.zeros(5)])
    r = audit._fold(truth, raw)
    assert r["fixed"]["1110"] == r["fixed"]["1010"] == .5
    assert audit._counts(r)["direct"]["O_to_Oshift"]["net"] == -.5
    r = audit._fold(truth, -raw)
    assert r["introduced"]["1110"] == r["introduced"]["1010"] == .5
    assert audit._counts(r)["direct"]["O_to_Oshift"]["net"] == .5


def test_equal_fold_rates_not_pooled_and_empty_group_fails():
    first = audit._fold(np.array([True, False]), np.array([[-1, 0]] + [[1, 0]] * 4))
    other = audit._fold(np.array([False, True, False]), np.array([[0, 1, 0]] + [[0, -1, 0]] * 4))
    panel = audit._summary([first] + [other] * 4)
    assert panel["arms"]["O"]["net"] == -7
    assert panel["mean_auroc_gain"]["O"] == panel["mean_shared_gain"]["all"] == -.6
    with pytest.raises(ValueError, match="Missing"):
        audit._fold(np.array([False, False]), np.zeros((5, 2)))


def test_hyp_record_identity_strict_threshold_and_group():
    ids = np.array([2, 4, 6, 8, 10])
    labels = np.zeros((5, 5), bool)
    labels[:, audit.CLASSES.index("HYP")] = True
    labels[-1, audit.CLASSES.index("STTC")] = True
    p = np.full((6, 5, 5), .5)
    p[:, :, audit.CLASSES.index("HYP")] += .1 * np.array([
        [0, 0, 1, 1, 0], [1, 0, 1, 1, 1], [0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0], [1, 0, 1, 1, 1], [1, 1, 0, 0, 1]])
    saved = {
        "new_fn": dict(fit_index=[2, 4], O_fn=[4], Oshift_fn=[2], Oenergy_fn=[2], Ocommon_fn=[4]),
        "recovered_fn": dict(fit_index=[6, 8], O_fn=[], Oshift_fn=[6], Oenergy_fn=[6], Ocommon_fn=[])}
    h = audit._track(ids, labels, p, saved)
    assert h["new_fn"]["1001"] == h["new_fn"]["0110"] == 1
    assert h["recovered_fn"]["1001"] == h["recovered_fn"]["1111"] == 1
    saved["new_fn"]["O_fn"] = [2]  # Same count, wrong record.
    with pytest.raises(ValueError, match="identities"):
        audit._track(ids, labels, p, saved)


def test_public_overlap_rebuild_and_tamper_detection():
    x = audit._read("energy_overlap")
    audit.check_public(x)
    assert len(x["groups"]) == 9
    assert all(len(p["direct"]) == 10 for p in x["groups"].values())
    assert x["groups"]["MI_only"]["all_fixed"] == 5821
    assert x["groups"]["MI_only"]["all_introduced"] == 4765
    assert x["tracked"]["total"]["new_fn"]["1111"] == 8
    assert x["tracked"]["total"]["recovered_fn"]["1001"] == 1
    x["groups"]["CD"]["direct"]["O_to_Oenergy"]["both_fixed_over_K"] += 1
    with pytest.raises(ValueError, match="summary"):
        audit.check_public(x)
