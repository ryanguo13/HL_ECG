"""Synthetic same-record and same-pair cases, plus a data-free release check."""

from itertools import permutations, product

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import p_secondary as audit


def test_every_six_arm_tie_pattern_and_direct_intersection():
    # 729 positive rows against one negative, encompassing all half-loss patterns.
    loss = np.array(list(product((0., .5, 1.), repeat=6))).T
    raw = np.column_stack((.5 - loss, np.zeros(6)))
    y = np.arange(raw.shape[1]) < loss.shape[1]
    counts = audit._ranking(y, raw)
    assert sum(counts["rank"].values()) == 729
    assert sum(counts["near"].values()) == 243
    shared = audit._overlap(counts["rank"])
    for i, j in permutations(range(6), 2):
        flow = audit._flow(counts["rank"], i, j)
        assert flow["fixed"] == np.maximum(0, loss[i] - loss[j]).sum()
        assert flow["introduced"] == np.maximum(0, loss[j] - loss[i]).sum()
        assert flow["both_wrong"] == np.minimum(loss[i], loss[j]).sum()
    for i, name in enumerate(audit.MODELS[1:], 1):
        for sign, field in ((1, "fixed"), (-1, "introduced")):
            changes = np.maximum(0, sign * (loss[0] - loss[1:]))
            common = np.minimum(changes[0], changes[i-1])
            assert shared[name]["shared_" + field + "_with_P"] == common.sum()
            assert shared["all_five"][field] == changes.min(0).sum()
            only = np.maximum(0, changes[0] - changes[1:].max(0))
            assert shared["P_only"][field] == only.sum()


def test_near_uses_K_inclusively_and_rejects_missing_sign():
    raw = np.array([[audit.LIMIT, np.nextafter(audit.LIMIT, 1.), 0]] + [[-1, -1, 0]] * 5)
    result = audit._ranking(np.array([True, True, False]), raw)
    assert result["near"]["011111"] == 1
    assert result["rank"]["011111"] == 2
    with pytest.raises(ValueError, match="support"):
        audit._ranking(np.ones(3, bool), raw)


def test_unpooled_auroc_and_omit_fold():
    first = audit._ranking(np.array([True, False]), np.array([[-1, 0]] + [[1, 0]] * 5))
    other = audit._ranking(np.array([False, True, False]), np.array([[0, 1, 0]] + [[0, -1, 0]] * 5))
    for row in first, other:
        row.update(fn=audit._bins(np.zeros(64)), fp=audit._bins(np.zeros(64)))
    report = audit._summary([first] + [other] * 4)["P_vs"]["K"]
    assert report["rank"]["net"] == -7
    assert report["mean"] == -.6
    assert report["omit_fold"] == [-1., -.5, -.5, -.5, -.5]


def test_threshold_crossing_and_shared_negative_endpoints():
    labels = np.zeros((4, 5), bool)
    labels[:, audit.CLASSES.index("MI")] = True
    labels[0, audit.CLASSES.index("STTC")] = True
    labels[1:3, audit.HYP] = True
    s = np.zeros((6, 4, 5))
    s[0, :, 2] = [0., 1., -1., 0.]
    s[1, :, 2] = [0., -1., 1., 0.]
    s[0, 2, audit.HYP] = 1
    s[1, 1, audit.HYP] = 1
    cuts = np.zeros((6, 5))
    cuts[1, audit.HYP] = .5
    prob = expit(s - cuts[:, None])
    result = audit._fold("STTC_MI", labels, s, prob, cuts)
    end = result["negative_by_HYP"]
    assert end["recovered"]["fixed"] == end["missed"]["introduced"] == 1
    assert end["no_HYP"]["unchanged"] == 1
    assert result["fn"]["111111"] == 1  # strict p > .5
    hp = audit._fold("HYP_no_STTC", labels, s, prob, cuts)
    assert audit._flow(hp["fn"]) == dict(fixed=1, introduced=1, both_wrong=0, net=0)
    assert hp["cuts"]["P"]["mean_score_effect"]["fn"] == 0


def test_private_identities_and_J_K_cohorts():
    ids = np.arange(5) + 7
    labels = np.zeros((5, 5), bool)
    labels[:4, audit.HYP] = True
    prob = np.full((7, 5, 5), .5)
    prob[0, 2, audit.HYP] = .9
    prob[-1, :2, audit.HYP] = .9
    prob[1, 0, audit.HYP] = .9
    old = dict(new_fn=dict(fit_index=[7, 8]), recovered_fn=dict(fit_index=[9]))
    for name in audit.MODELS[1:]:
        old["new_fn"][name + "_fn"] = [8] if name == "P" else [7, 8]
        old["recovered_fn"][name + "_fn"] = [9]
    args = ids, labels, prob, prob, np.full((6, 5), .5), old
    result = audit._track(*args)
    assert result["new_fn"]["hits"]["10000"] == 1
    assert result["both_fn"]["n"] == 1
    assert result["recovered_fn"]["hits"]["00000"] == 1
    old["new_fn"]["P_fn"] = [7]  # same number, different held-out record
    with pytest.raises(ValueError, match="identities"):
        audit._track(*args)


def test_public_summary_reconstruction_and_tamper_checks():
    data = audit._read("p_secondary")
    audit.check_public(data)
    hyp = data["groups"]["HYP_no_STTC"]
    assert hyp["P_vs"]["K"]["fn"]["net"] == 9
    assert hyp["total"]["cuts"]["P"]["mean_score_effect"]["fn"] == -9.5
    assert data["tracked"]["total"]["both_fn"]["rank"]["net"] == 3359
    assert data["groups"]["STTC_MI"]["P_vs"]["K"]["near"]["net"] == 248
    data["tracked"]["folds"][0]["new_fn"]["hits"]["00000"] += 1
    with pytest.raises(ValueError, match="pattern"):
        audit.check_public(data)
    data = audit._read("p_secondary")
    data["groups"]["HYP_no_STTC"]["folds"][1]["cuts"]["P"]["score_only"]["fn"] += 1
    with pytest.raises(ValueError, match="cut attribution"):
        audit.check_public(data)
