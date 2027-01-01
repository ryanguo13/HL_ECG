"""AA same-pair accounting. Synthetic rows and public summaries only."""

from itertools import product
import json

import numpy as np
import pytest

from scripts.next_hl import p_cells, subspace_cases as audit
from scripts.next_hl.metrics import compare
from scripts.next_hl.split import PUBLIC


def test_open_aa_and_mi_zero_intersections_preserve_half_ties_and_arm_order():
    states = np.array(list(product((0., .5, 1.), repeat=6)))
    states = np.repeat(states, 1 + np.arange(len(states)) % 7, axis=0)
    m, n = len(audit.MODELS), len(states)
    loss = ((np.arange(m*n).reshape(m, n) + np.arange(m)[:, None]) % 3) / 2
    loss[[audit.MODELS.index(k) for k in (*audit.BASES, "AAopen", "AAmi0")]] = states.T
    truth = np.arange(n+1) < n
    raw = np.column_stack((.5 - loss, np.zeros(m)))
    prob = raw + .5
    wrong = (prob > .5) != truth
    row = audit._counts(audit._partition(truth, raw, prob))
    for i, name in enumerate(audit.MODELS):
        arm = row["arms"][name]
        assert arm["loss"] == loss[i].sum()
        assert arm["ties"] == (loss[i] == .5).sum()
        assert arm["fn"] == wrong[i, :-1].sum()
        assert arm["fp"] == 0
        for j, ref in enumerate(audit.BASES[:i]):
            d = arm["vs"][ref]
            assert d["fixed"] == (loss[j] - loss[i]).clip(min=0).sum()
            assert d["introduced"] == (loss[i] - loss[j]).clip(min=0).sum()
            assert d["shared"] == np.minimum(loss[i], loss[j]).sum()
            assert d["wins"] == (wrong[j] & ~wrong[i]).sum()
            assert d["losses"] == (~wrong[j] & wrong[i]).sum()
            assert d["both_wrong"] == (wrong[j] & wrong[i]).sum()
            for h, base in enumerate(audit.BASES[:j]):
                assert d["retained_over_" + base] == (loss[h] - np.maximum(loss[i], loss[j])).clip(min=0).sum()

    expected = {k: dict(mi0_correct=0., mi0_wrong=0.) for k in ("fixed", "introduced", "shared", "kept_correct")}
    for _, _, _, aa, opened, zero in states:
        for cut in (0., .5):
            key = ("shared" if aa > cut else "fixed") if opened > cut else (
                "introduced" if aa > cut else "kept_correct")
            expected[key]["mi0_wrong" if zero > cut else "mi0_correct"] += .5
    assert row["open_to_aa"] == expected


def test_mi_positive_and_hyp_negative_are_disjoint_and_exclude_mixed_norm():
    y = np.array(list(product((False, True), repeat=5))[1:])
    masks = audit._masks(y)
    target, mask = masks[audit.HYP_NEG]
    assert target == "MI"
    assert np.array_equal(mask & y[:, 1], y[:, 1] & (y.sum(1) == 1))
    assert np.array_equal(mask & ~y[:, 1], y[:, 4] & ~y[:, 1] & ~y[:, 0])
    assert mask.sum() == 5
    assert not (mask & ~masks["MI_only"][1]).any()
    assert np.array_equal(masks["MI_norm"][1], y[:, 1] | ((y.sum(1) == 1) & y[:, 0]))


def _part(truth, values):
    raw = np.tile(values, (len(audit.MODELS), 1))
    return audit._partition(np.array(truth, bool), raw, np.full_like(raw, .5, dtype=float))


def test_fold_weighting_and_invalid_hyp_subset():
    right = _part([1, 0], [1, 0])
    wrong = _part([1, 0, 0], [0, 1, 1])
    panel = audit._summary([right] + [wrong]*4)
    assert panel["mean_rate"]["AAopen"] == .8
    assert panel["total"]["pairs"] == 9
    assert panel["total"]["open_to_aa"]["shared"]["mi0_wrong"] == 8
    assert audit._summary([right]*4 + [_part([1], [0])])["mean_rate"]["AA"] is None
    cells = {"CD+HYP": {"negative": 1}, "CD": {"negative": 1}}
    with pytest.raises(ValueError, match="not a subset"):
        audit._check_subset(right, wrong, cells)
    with pytest.raises(ValueError, match="support"):
        audit._check_subset(wrong, wrong, cells)
    right["ties"][0] = 1
    with pytest.raises(ValueError, match="ties"):
        audit._counts(right)


def test_synthetic_audit_roundtrip_and_private_identity_locks(monkeypatch, tmp_path):
    labels = np.array(list(product((False, True), repeat=5))[1:])
    n, m = len(labels), len(audit.MODELS)
    scores = (np.arange(m*n*5).reshape(m, n, 5) * 13 % 17) / 16
    prob = scores.copy()
    u, v = np.flatnonzero(labels[:, audit.HYP] & ~labels[:, audit.CLASSES.index("STTC")])[:2]
    prob[1, [u, v], audit.HYP] = [.5, .75]
    j = prob[1].copy()
    j[[u, v], audit.HYP] = [.75, .5]
    folds, history, cohorts = {}, [], []
    for h, name in enumerate(audit.MODELS):
        fields = compare(labels, scores[0], prob[0], scores[h], prob[h])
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
        cohorts.append(prior)
    mi = p_cells._fold(p_cells._partition(labels, scores[[1, 0, 2, 2, 2, 2], :, 1]))
    public = dict(grouped_occupancy=dict(folds=folds), p_cells=dict(summary=dict(folds=[mi]*5)),
                  v_cells=dict(partitions=[{"HYP": dict(negative=4)}]*5),
                  occupancy_cases=dict(tracked=dict(folds=cohorts)))
    monkeypatch.setattr(audit, "PRIVATE", tmp_path)
    monkeypatch.setattr(audit, "_read", public.__getitem__)
    monkeypatch.setattr(audit, "COHORTS", {"new_fn": 5, "recovered_fn": 5})
    monkeypatch.setattr(audit, "index", lambda: (np.tile(labels, (5, 1)), np.repeat(audit.FOLDS, n)))
    monkeypatch.setattr(audit.constraint, "published", lambda: dict(folds={"J": []}))
    monkeypatch.setattr(audit, "_load", lambda *args: (np.concatenate((scores, j[None])),
                                                      np.concatenate((prob, j[None]))))
    old = tmp_path / "occupancy_cases.json"
    old.write_text(json.dumps(history), encoding="utf-8")
    cases = audit.audit(folds)
    assert audit.audit(folds) == cases
    assert "fit_index" not in json.dumps(cases)
    private = json.loads((tmp_path / "subspace_cases.json").read_bytes())
    assert private[0]["tracked"]["new_fn"]["fit_index"] == [u]
    assert set(private[0]["repairs"]["AAhalf"]) == set(audit.BASES)
    assert cases["groups"][audit.HYP_NEG]["total"]["pairs"] == 20
    for key, at in (("new_fn", u), ("recovered_fn", v)):
        row = cases["tracked"]["total"][key]
        for i, name in enumerate(audit.MODELS[2:], 2):
            ok = prob[i, at, audit.HYP] > .5
            assert row[name]["tp"] == 5 * ok
            assert row[name]["both_tp_with_AA"] == 5 * (ok and prob[3, at, audit.HYP] > .5)
    audit.check_public(json.loads(json.dumps(cases)), folds)
    cases["tracked"]["total"]["new_fn"]["AA"]["tp"] += 1
    with pytest.raises(ValueError, match="cohort intersections"):
        audit.check_public(cases, folds)
    cases["tracked"]["total"]["new_fn"]["AA"]["tp"] -= 1
    cases["groups"][audit.HYP_NEG]["total"]["open_to_aa"]["fixed"]["mi0_wrong"] += .5
    with pytest.raises(ValueError, match="patterns"):
        audit.check_public(cases, folds)
    history[0]["tracked"]["new_fn"]["fit_index"] = [int(v)]
    old.write_text(json.dumps(history), encoding="utf-8")
    with pytest.raises(ValueError, match="identities"):
        audit.audit(folds)


@pytest.mark.skipif(not (PUBLIC / "subspace_cases.json").exists(), reason="Awaiting AA aggregates")
def test_public_release_rebuilds_all_subspace_cases():
    cases = audit._read("subspace_cases")
    audit.check_public(cases, audit._read("grouped_subspace")["folds"])
    assert "fit_index" not in json.dumps(cases)
    assert cases["groups"][audit.HYP_NEG]["total"]["pairs"] == 598154
    for panel in cases["groups"].values():
        t = panel["total"]
        cross = t["open_to_aa"]
        reverse = t["arms"]["AAopen"]["vs"]["AA"]
        assert sum(cross["fixed"].values()) == reverse["introduced"]
        assert sum(cross["introduced"].values()) == reverse["fixed"]
        assert sum(x["mi0_wrong"] for x in cross.values()) == t["arms"]["AAmi0"]["loss"]
