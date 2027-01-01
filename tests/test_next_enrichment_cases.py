"""Synthetic audit of V's same-pair pruning checks, historical identities and gate rates."""

from itertools import product
import json

import numpy as np
import pytest

from scripts.next_hl import enrichment_cases as audit, p_cells
from scripts.next_hl.metrics import compare


def test_half_loss_intersections_including_last_arm_and_block_boundaries():
    # The last arm cannot be represented by an eight-bit histogram of all arms.
    values = np.array(list(product((0., .5, 1.), repeat=5))).T
    loss = np.zeros((len(audit.MODELS), values.shape[1]))
    loss[[0, 1, 2, 3, -1]] = values
    raw = np.column_stack((.5 - loss, np.zeros(len(loss))))
    truth = np.arange(raw.shape[1]) < loss.shape[1]
    prob = raw + .5
    row = audit._counts(audit._partition(truth, raw, prob))
    wrong = (prob > .5) != truth
    for i, name in enumerate(audit.MODELS):
        arm = row["arms"][name]
        assert arm["loss"] == loss[i].sum()
        assert arm["ties"] == (loss[i] == .5).sum()
        for j, ref in enumerate(audit.BASES[:i]):
            d = arm["vs"][ref]
            assert d["fixed"] == np.maximum(0, loss[j] - loss[i]).sum()
            assert d["introduced"] == np.maximum(0, loss[i] - loss[j]).sum()
            assert d["shared"] == np.minimum(loss[i], loss[j]).sum()
            assert d["wins"] == (wrong[j] & ~wrong[i]).sum()
            assert d["losses"] == (wrong[i] & ~wrong[j]).sum()
            assert d["both_wrong"] == (wrong[i] & wrong[j]).sum()
            for h, base in enumerate(audit.BASES[:j]):
                retained = np.maximum(0, loss[h] - np.maximum(loss[i], loss[j]))
                assert d["retained_over_" + base] == retained.sum()


def test_all_MI_and_exactly_one_NORM_label():
    states = np.array(list(product((False, True), repeat=5)))
    target, selected = audit._masks(states)["MI_norm"]
    assert target == "MI"
    assert np.array_equal(selected, states[:, 1] | ((states.sum(1) == 1) & states[:, 0]))
    assert selected.sum() == 17


def test_equal_outer_weights_and_missing_side_rate():
    def make(y, score):
        raw = np.tile(score, (len(audit.MODELS), 1))
        return audit._partition(np.asarray(y, bool), raw, np.full_like(raw, .5, dtype=float))

    correct = make([1, 0], [2, 0])
    wrong = make([1, 0, 0], [-1, 1, 1])
    panel = audit._summary([correct] + [wrong] * 4)
    assert panel["mean_rate"]["V"] == .8
    assert panel["total"]["pairs"] == 9
    assert panel["total"]["arms"]["V"]["fn"] == 5
    assert panel["total"]["arms"]["V"]["fp"] == 0
    for empty in (make([0], [2]), make([1], [2]), make([], [])):
        panel = audit._summary([correct] * 4 + [empty])
        assert all(v is None for v in panel["mean_rate"].values())


def test_changed_rank_or_probability_fails():
    a = np.full((len(audit.MODELS), 3), .5)
    t = np.array([True, False, False])
    part = audit._partition(t, a, a)
    part["rank2"]["0" * len(audit.MODELS)] += 1
    with pytest.raises(ValueError, match="Incomplete"):
        audit._counts(part)
    bad = a.copy()
    bad[3, 0] = 1.01
    with pytest.raises(ValueError, match="predictions"):
        audit._partition(t, a, bad)


def test_historical_position_swap_at_identical_count_is_rejected():
    labels = np.zeros((3, 5), bool)
    labels[:, audit.HYP] = True
    prob = np.full((len(audit.MODELS), 3, 5), .5)
    prob[1, 2, audit.HYP] = .6
    prob[2, 1, audit.HYP] = .6
    j = np.full((3, 5), .5)
    j[:2, audit.HYP] = .6
    old = dict(new_fn=dict(fit_index=[5, 6], P_fn=[5]), recovered_fn=dict(fit_index=[7], P_fn=[7]))
    ids = np.array([5, 6, 7])
    cohorts, _ = audit._track(ids, labels, prob, j, old)
    assert cohorts["new_fn"]["P"]["fn"] == 1
    old["new_fn"]["P_fn"] = [6]
    with pytest.raises(ValueError, match="identities"):
        audit._track(ids, labels, prob, j, old)


def test_synthetic_audit_and_data_free_rebuild(tmp_path, monkeypatch):
    labels = np.array(list(product((False, True), repeat=5))[1:])
    n, m = len(labels), len(audit.MODELS)
    scores = (np.arange(m*n*5).reshape(m, n, 5) * 13 % 17) / 16
    prob = scores.copy()
    eligible = np.flatnonzero(labels[:, audit.HYP] & ~labels[:, audit.CLASSES.index("STTC")])
    u, v = eligible[:2]
    prob[1, [u, v], audit.HYP] = [.5, .75]
    j = prob[1].copy()
    j[[u, v], audit.HYP] = [.75, .5]
    history, public = [], []
    folds = {}
    for index, name in enumerate(audit.MODELS):
        fields = compare(labels, scores[0], prob[0], scores[index], prob[index])
        folds[name] = [dict(fold=i, **fields) for i in audit.FOLDS]
    folds = json.loads(json.dumps(folds))
    for i in audit.FOLDS:
        tracked, prior = {}, {}
        for key, at in (("new_fn", u), ("recovered_fn", v)):
            pos = int(i*n + at)
            hit = int(prob[2, at, audit.HYP] > .5)
            tracked[key] = dict(fit_index=[pos], P_fn=[] if hit else [pos])
            prior[key] = dict(n=1, P=dict(tp=hit))
        history.append(dict(outer=i, tracked=tracked))
        public.append(prior)
    # The earlier P ledger put K before T. Its controls are irrelevant here.
    prior_order = [audit.MODELS.index(name) if name in audit.REFS else 2 for name in p_cells.MODELS]
    mi = p_cells._fold(p_cells._partition(labels, scores[prior_order, :, 1]))
    original = dict(grouped_occupancy=dict(folds=folds),
                    p_cells=dict(summary=dict(folds=[mi] * 5)),
                    occupancy_cases=dict(tracked=dict(folds=public)))
    monkeypatch.setattr(audit, "PRIVATE", tmp_path)
    monkeypatch.setattr(audit, "_read", original.__getitem__)
    monkeypatch.setattr(audit, "COHORTS", {"new_fn": 5, "recovered_fn": 5})
    monkeypatch.setattr(audit, "index", lambda: (np.tile(labels, (5, 1)), np.repeat(audit.FOLDS, n)))
    monkeypatch.setattr(audit.constraint, "published", lambda: dict(folds={"J": []}))
    monkeypatch.setattr(audit, "_load", lambda *args: (np.concatenate((scores, j[None])),
                                                      np.concatenate((prob, j[None]))))
    (tmp_path / "occupancy_cases.json").write_text(json.dumps(history), encoding="utf-8")
    cases = audit.audit(folds)
    assert cases == audit.audit(folds)
    assert "fit_index" not in json.dumps(cases)
    assert "fit_index" in (tmp_path / "enrichment_cases.json").read_text(encoding="utf-8")
    assert set(cases["mi_norm_rate"]) == set(audit.MODELS)
    assert cases["groups"]["MI_norm"]["total"]["negative"] == 5
    audit.check_public(json.loads(json.dumps(cases)), folds)
    cases["mi_norm_rate"]["V"] += .001
    with pytest.raises(ValueError, match="gate rates"):
        audit.check_public(cases, folds)
