"""N ranking and threshold checks with synthetic folds only."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import voltage_pairs as vp


def _loss(y, scores):
    return (1. - np.sign(scores[y, None] - scores[~y])) / 2


def test_same_pair_retention_for_both_deletions_across_blocks():
    rng = np.random.default_rng(344)
    truth = np.arange(78) < 67
    raw = rng.integers(-2, 3, size=(len(vp.MODELS), len(truth)))
    prob = expit(raw)
    result = vp._fold(truth, raw, prob)
    loss = {k: _loss(truth, s) for k, s in zip(vp.MODELS, raw, strict=True)}
    repair = {k: np.maximum(loss["T"] - a, 0.) for k, a in loss.items()}
    for name in vp.NAMES:
        arm = result["arms"][name]
        assert set(arm["vs"]) == ({"T", "K", "N"} if name in vp.DELETIONS else {"T", "K"})
        assert arm["loss"] == loss[name].sum()
        for ref, d in arm["vs"].items():
            assert d["fixed"] == np.maximum(loss[ref] - loss[name], 0.).sum()
            assert d["introduced"] == np.maximum(loss[name] - loss[ref], 0.).sum()
            if ref != "T":
                assert d["retained_over_T"] == np.minimum(repair[name], repair[ref]).sum()


def test_half_loss_and_zero_support_across_folds():
    raw = np.zeros((len(vp.MODELS), 2))
    for name, value in (("T", -1), ("N", 1), ("K", 1), ("NC", -1)):
        raw[vp.MODELS.index(name), 0] = value
    truth = np.array([True, False])
    rows = [vp._fold(truth if i == 1 else ~truth & truth, raw, expit(raw)) for i in vp.FOLDS]
    summary = vp.pairs._summary(rows)
    assert summary["mean_rate"]["N"] is None
    assert summary["total"]["pairs"] == 1
    arms = summary["total"]["arms"]
    assert arms["NS"]["vs"]["N"]["retained_over_T_fraction"] == .5
    assert arms["NS"]["vs"]["N"]["introduced"] == .5
    assert arms["NS"]["vs"]["N"]["losses"] == 1
    assert arms["NC"]["vs"]["N"]["introduced"] == 1
    assert arms["NC"]["vs"]["N"]["retained_over_T_fraction"] == 0.
    assert summary["folds"][0]["arms"]["NC"]["vs"]["N"]["retained_over_T_fraction"] is None


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    rng = np.random.default_rng(427)
    records = {k: [] for k in (*vp.MODELS, "J")}
    batches, history, predictions = [], [], {}
    for i in vp.FOLDS:
        lost, won = (9 if i < 3 else 8), (3 if i == 0 else 2)
        n = lost + won
        labels = np.zeros((n + 5, 5), bool)
        labels[:n, 4] = True
        labels[::2, 3] = True
        labels[-1, [2, 4]] = True  # STTC excludes this extra J-to-K change.
        batches.append(labels)
        counts = dict(positive=dict(losses=lost, wins=won))
        history.append(dict(outer=i, comparisons=dict(J=dict(HYP_no_STTC=dict(counts=counts)))))
        for name in records:
            s = rng.integers(-2, 3, labels.shape).astype(float)
            if name in ("J", "K"):
                s[:lost, 4] = s[-1, 4] = int(name == "J")
                s[lost:n, 4] = int(name == "K")
            p = expit(s)
            digests = dict(scores_sha256=sha256(s.tobytes()).hexdigest(),
                           probabilities_sha256=sha256(p.tobytes()).hexdigest())
            row = dict(fold=i, classes={}, groups={}, **digests)
            for group, mask in (("HYP", np.ones(len(s), bool)), ("HYP_no_STTC", ~labels[:, 2]),
                                ("HYP_CD", labels[:, 3])):
                y, score = labels[mask, 4], s[mask, 4]
                loss = _loss(y, score)
                row["classes" if group == "HYP" else "groups"][group] = dict(
                    positive=int(y.sum()), negative=int((~y).sum()), pairs=loss.size, loss=float(loss.sum()),
                    fn=int((y & (score <= 0)).sum()), fp=int((~y & (score > 0)).sum()))
            predictions[name, i] = s, p, digests
            records[name].append(row)
    y = np.vstack(batches)
    fold = np.repeat(vp.FOLDS, list(map(len, batches)))
    monkeypatch.setattr(vp, "PRIVATE", tmp_path)
    monkeypatch.setattr(vp, "index", lambda: (y, fold))
    monkeypatch.setattr(vp, "_read", lambda name: dict(folds=history))
    monkeypatch.setattr(vp.constraint, "published", lambda: dict(folds=records))
    monkeypatch.setattr(vp.pairs, "prediction", lambda name, i: predictions[name, i])
    return {k: deepcopy(records[k]) for k in vp.MODELS}, history, predictions, y, fold


def test_private_positions_and_public_totals_agree(synthetic, tmp_path):
    folds, _, predictions, labels, fold = synthetic
    report = vp.audit(folds)
    assert vp.audit(folds) == report
    text = json.dumps(report, allow_nan=False)
    assert all(k not in text for k in ("fit_index", "regressions", "scores_sha256"))
    for key, n in (("new_fn", 43), ("recovered_fn", 11)):
        assert report["tracked"]["total"][key]["n"] == n
    path = tmp_path / "voltage_cases.json"
    private = json.loads(path.read_bytes())
    for i in vp.FOLDS:
        ids = np.flatnonzero(fold == i)
        y = labels[ids]
        errors = {k: (predictions[k, i][1] > .5) != y for k in (*vp.MODELS, "J")}
        for key, missed in (("new_fn", True), ("recovered_fn", False)):
            mask = y[:, 4] & ~y[:, 2] & (errors["K"][:, 4] == missed) & (errors["J"][:, 4] != missed)
            assert private[i]["tracked"][key]["fit_index"] == ids[mask].tolist()
            for arm in vp.FOLLOW:
                missed_ids = ids[mask & errors[arm][:, 4]].tolist()
                assert private[i]["tracked"][key][arm + "_fn"] == missed_ids
                assert report["tracked"]["folds"][i][key][arm]["fn"] == len(missed_ids)
        for new, old in vp.COMPARISONS:
            for c, cls in enumerate(vp.CLASSES):
                a, b = errors[old][:, c], errors[new][:, c]
                for field, mask in (("regressions", ~a & b), ("repairs", a & ~b)):
                    row = private[i][field][new][old][cls]
                    assert row["fn"] == ids[mask & y[:, c]].tolist()
                    assert row["fp"] == ids[mask & ~y[:, c]].tolist()
            changes = report["class_decisions"][new][old]["HYP"]
            pooled = report["groups"]["HYP"]["total"]["arms"][new]["vs"][old]
            assert all(changes[k] == pooled[k] for k in ("wins", "losses", "both_wrong"))
    path.write_text("different", encoding="utf-8")
    with pytest.raises(ValueError, match="private"):
        vp.audit(folds)


def test_changed_locks_fail_before_private_write(synthetic, tmp_path):
    folds, history, _, _, _ = synthetic
    changed = deepcopy(folds)
    changed["K"][0]["scores_sha256"] = ""
    with pytest.raises(ValueError, match="references"):
        vp.audit(changed)
    changed = deepcopy(folds)
    changed["NS"][1]["classes"]["HYP"]["fp"] += 1
    with pytest.raises(ValueError, match="Registered"):
        vp.audit(changed)
    changed = deepcopy(folds)
    changed["NC"][0]["probabilities_sha256"] = ""
    with pytest.raises(ValueError, match="Changed predictions"):
        vp.audit(changed)
    history[0]["comparisons"]["J"]["HYP_no_STTC"]["counts"]["positive"]["wins"] += 1
    with pytest.raises(ValueError, match="cohort"):
        vp.audit(folds)
    assert not (tmp_path / "voltage_cases.json").exists()
