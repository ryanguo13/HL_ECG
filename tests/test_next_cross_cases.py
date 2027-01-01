"""AC joint masks, pruning and historical cohort locks on synthetic labels."""

from itertools import product
import json

import numpy as np
import pytest

from scripts.next_hl import cross_cases as audit, p_cells
from scripts.next_hl.metrics import compare


def test_full_mi_partition_with_mixed_norm_and_comorbid_labels():
    y = np.array(list(product((False, True), repeat=5))[1:])
    masks = audit._masks(y)
    norm, mi, sttc, cd, hyp = y.T
    pure, with_hyp, rest = (masks[g][1] for g in ("MI_norm", audit.HYP_NEG, audit.OTHER_REST))
    assert set(masks) == set(audit.GROUPS)
    assert np.array_equal(pure, mi | (norm & (y.sum(1) == 1)))
    assert np.array_equal(with_hyp & mi, mi & (y.sum(1) == 1))
    assert np.array_equal(with_hyp & ~mi, ~mi & ~norm & hyp)
    assert np.array_equal(rest & mi, mi & (sttc | cd | hyp))
    assert np.array_equal(rest & ~mi, ~mi & ~norm & ~hyp)
    assert not (rest & with_hyp).any()
    assert (rest & mi & norm).sum() == 7
    assert not (rest & ~mi & norm).any()


def test_half_ties_preserve_deletion_intersections_and_strict_thresholds():
    states = np.array(list(product((0., .5, 1.), repeat=6)))
    states = np.repeat(states, 1 + np.arange(len(states)) % 5, axis=0)
    m, n = len(audit.MODELS), len(states)
    loss = ((np.arange(m*n).reshape(m, n) + np.arange(m)[:, None]) % 3) / 2
    active = ("T", "P", "AC", "ACdiag", "ACcross", "ACoff")
    loss[[audit.MODELS.index(k) for k in active]] = states.T
    truth = np.arange(n + 1) < n
    raw = np.column_stack((.5 - loss, np.zeros(m)))
    prob = raw + .5
    prob[::2, -1] = .75
    wrong = (prob > .5) != truth
    row = audit._counts(audit._partition(truth, raw, prob))
    ac, off = loss[3], loss[-1]
    for i, name in enumerate(audit.MODELS):
        arm = row["arms"][name]
        assert arm["loss"] == loss[i].sum()
        assert arm["ties"] == (loss[i] == .5).sum()
        assert arm["fn"] == wrong[i, :-1].sum()
        assert arm["fp"] == int(i % 2 == 0)
        for j, ref in enumerate(audit.BASES[:i]):
            d = arm["vs"][ref]
            assert d["fixed"] == (loss[j] - loss[i]).clip(min=0).sum()
            assert d["introduced"] == (loss[i] - loss[j]).clip(min=0).sum()
            assert d["shared"] == np.minimum(loss[i], loss[j]).sum()
            assert d["wins"] == (wrong[j] & ~wrong[i]).sum()
            assert d["losses"] == (~wrong[j] & wrong[i]).sum()
            assert d["both_wrong"] == (wrong[j] & wrong[i]).sum()
            for h, base in enumerate(audit.BASES[:j]):
                expected = (loss[h] - np.maximum(loss[i], loss[j])).clip(min=0).sum()
                assert d["retained_over_" + base] == expected
        expected = {k: dict(correct=0, wrong=0) for k in ("fixed", "introduced", "shared", "kept_correct")}
        for cut in (0., .5):
            old, new, err = off > cut, ac > cut, loss[i] > cut
            for k, mask in (("fixed", old & ~new), ("introduced", ~old & new),
                            ("shared", old & new), ("kept_correct", ~old & ~new)):
                expected[k]["correct"] += int((mask & ~err).sum()) / 2
                expected[k]["wrong"] += int((mask & err).sum()) / 2
        assert {k: r[name] for k, r in row["off_to_ac"].items()} == expected


def test_equal_fold_rates_missing_support_and_invalid_tie():
    def part(y, x):
        raw = np.tile(x, (len(audit.MODELS), 1))
        return audit._partition(np.array(y, bool), raw, np.full(raw.shape, .5))

    good = part([1, 0], [1, 0])
    bad = part([1, 0, 0], [0, 1, 1])
    panel = audit._summary([good] + [bad] * 4)
    assert panel["total"]["pairs"] == 9
    assert panel["mean_rate"]["AC"] == .8
    assert audit._summary([bad]*4 + [part([1], [0])])["mean_rate"]["AC"] is None
    good["ties"][-1] = 1
    with pytest.raises(ValueError, match="ties"):
        audit._counts(good)


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    labels = np.array(list(product((False, True), repeat=5))[1:])
    n, m = len(labels), len(audit.MODELS)
    raw = (np.arange(m*n*5).reshape(m, n, 5) * 11 % 17) / 16
    prob = raw.copy()
    u, v = np.flatnonzero(labels[:, audit.codec.HYP] & ~labels[:, 2])[:2]
    prob[1, [u, v], audit.codec.HYP] = [.5, .75]
    j = prob[1].copy()
    j[[u, v], audit.codec.HYP] = [.75, .5]
    folds, history, cohorts = {}, [], []
    for h, name in enumerate(audit.MODELS):
        fields = compare(labels, raw[0], prob[0], raw[h], prob[h])
        folds[name] = [dict(fold=i, **fields) for i in audit.FOLDS]
    folds = json.loads(json.dumps(folds))
    for i in audit.FOLDS:
        tracked, prior = {}, {}
        for key, at in (("new_fn", u), ("recovered_fn", v)):
            pos = int(i*n + at)
            hit = int(prob[2, at, audit.codec.HYP] > .5)
            tracked[key] = dict(fit_index=[pos], P_fn=[] if hit else [pos])
            prior[key] = dict(n=1, P=dict(tp=hit))
        history.append(dict(outer=i, tracked=tracked))
        cohorts.append(prior)
    mi = p_cells._fold(p_cells._partition(labels, raw[[1, 0, 2, 2, 2, 2], :, 1]))
    cells = {"HYP": dict(negative=4), "STTC": dict(negative=3)}
    public = dict(grouped_direction=dict(folds=folds), p_cells=dict(summary=dict(folds=[mi]*5)),
                  v_cells=dict(partitions=[cells]*5), occupancy_cases=dict(tracked=dict(folds=cohorts)))
    monkeypatch.setattr(audit, "PRIVATE", tmp_path)
    monkeypatch.setattr(audit, "_read", public.__getitem__)
    monkeypatch.setattr(audit.codec, "_read", public.__getitem__)
    monkeypatch.setattr(audit.codec, "COHORTS", {"new_fn": 5, "recovered_fn": 5})
    monkeypatch.setattr(audit, "index", lambda: (np.tile(labels, (5, 1)), np.repeat(audit.FOLDS, n)))
    monkeypatch.setattr(audit.constraint, "published", lambda: dict(folds={"J": []}))
    monkeypatch.setattr(audit, "_load", lambda *args: (np.concatenate((raw, j[None])),
                                                      np.concatenate((prob, j[None]))))
    (tmp_path / "occupancy_cases.json").write_text(json.dumps(history), encoding="utf-8")
    return folds, prob, u, v


def test_complete_synthetic_audit_rebuild_and_private_cohort_ids(synthetic, tmp_path):
    folds, prob, u, v = synthetic
    cases = audit.audit(folds)
    assert audit.audit(folds) == cases
    assert "fit_index" not in json.dumps(cases)
    assert "AB" not in json.dumps(cases)
    assert cases["models"] == ["T", "K", "P", "AC", "ACshift", "ACabs", "ACrms", "ACraw",
                              "ACdiag", "ACcross", "ACoff"]
    stored = json.loads((tmp_path / "cross_cases.json").read_bytes())
    assert "AB" not in json.dumps(stored)
    assert "ACcross_fn" in stored[0]["tracked"]["new_fn"]
    assert stored[0]["tracked"]["new_fn"]["fit_index"] == [u]
    assert set(stored[0]["repairs"]["ACoff"]) == set(audit.BASES)
    assert cases["groups"][audit.HYP_NEG]["total"]["pairs"] == 20
    assert cases["groups"][audit.OTHER_REST]["total"]["pairs"] == 210
    for key, at in (("new_fn", u), ("recovered_fn", v)):
        row = cases["tracked"]["total"][key]
        for i, name in enumerate(audit.MODELS[2:], 2):
            hit = prob[i, at, audit.codec.HYP] > .5
            assert row[name]["tp"] == 5 * hit
            assert row[name]["both_tp_with_AC"] == 5 * (hit and prob[3, at, audit.codec.HYP] > .5)
    audit.check_public(json.loads(json.dumps(cases)), folds)
    path = tmp_path / "occupancy_cases.json"
    history = json.loads(path.read_bytes())
    history[0]["tracked"]["new_fn"]["fit_index"] = [int(v)]
    path.write_text(json.dumps(history), encoding="utf-8")
    with pytest.raises(ValueError, match="identities"):
        audit.audit(folds)


def test_public_rejects_tampered_cohorts_deletion_or_consistent_wrong_group(synthetic):
    folds = synthetic[0]
    cases = audit.audit(folds)
    cohort = cases["tracked"]["total"]["new_fn"]["AC"]
    cohort["tp"] += 1
    with pytest.raises(ValueError, match="cohort intersections"):
        audit.check_public(cases, folds)
    cohort["tp"] -= 1
    change = cases["groups"][audit.HYP_NEG]["total"]["off_to_ac"]["fixed"]["ACcross"]
    change["wrong"] += .5
    with pytest.raises(ValueError, match="patterns"):
        audit.check_public(cases, folds)
    change["wrong"] -= .5
    cases["groups"][audit.OTHER_REST] = cases["groups"][audit.HYP_NEG]
    with pytest.raises(ValueError, match="complementary"):
        audit.check_public(cases, folds)
