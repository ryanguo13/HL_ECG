"""Synthetic OOF arrays only. Exercise ties, pruning and private M regressions."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import decide, morphology_cases as review


def _loss(truth, scores):
    return .5 - .5 * np.sign(scores[truth, None] - scores[~truth])


def test_repair_mass_by_pair_not_aggregate_and_ties_across_blocks():
    rng = np.random.default_rng(872)
    y = np.arange(102) < 67
    raw = rng.integers(-2, 3, (len(review.MODELS), len(y)))
    prob = expit(raw)
    row = review._fold(y, raw, prob)
    loss = {name: _loss(y, raw[i]) for i, name in enumerate(review.MODELS)}
    repair = {k: np.maximum(loss["T"] - a, 0.) for k, a in loss.items()}
    for name, arm in row["arms"].items():
        for ref, delta in arm["vs"].items():
            assert delta["fixed"] == np.maximum(loss[ref] - loss[name], 0.).sum()
            assert delta["introduced"] == np.maximum(loss[name] - loss[ref], 0.).sum()
            if ref != "T":
                assert delta["retained_over_T"] == np.minimum(repair[name], repair[ref]).sum()
    shared = np.minimum(repair["K"], repair["M"])
    for key, other in (("K", "M"), ("M", "K")):
        layer = row["repairs_from_T"][key + "_only"]
        assert layer["repaired"] == (repair[key] - shared).sum()
        expected = np.maximum(np.minimum(repair["Mpruned"], repair[key]) - repair[other], 0.)
        assert layer["kept_by_pruned"] == expected.sum()
    with pytest.raises(ValueError, match="Inconsistent"):
        damaged = [deepcopy(row) for _ in review.FOLDS]
        damaged[1]["repairs_from_T"]["K_only"]["repaired"] += .5
        review._summary(damaged)


def test_half_tie_shared_mass_precedes_exclusive_repair():
    # T misorders, K repairs fully, M and Mpruned repair one half each.
    raw = np.zeros((len(review.MODELS), 2))
    raw[review.T, 0], raw[review.K, 0] = -1, 1
    result = review._fold(np.array([True, False]), raw, expit(raw))
    assert result["repairs_from_T"]["shared"]["kept_by_pruned"] == .5
    assert result["repairs_from_T"]["K_only"]["lost_by_pruned"] == .5
    assert result["arms"]["Mpruned"]["vs"]["K"]["losses"] == 1
    assert result["both_regressed_from_K"] == 1
    assert result["arms"]["Mpruned"]["fn"] == 1
    assert result["arms"]["Mpruned"]["fp"] == 0


def test_empty_folds_are_not_combined_into_pairs_or_fractions():
    raw = np.zeros((len(review.MODELS), 2))
    rows = [review._fold(np.full(2, f == 0), raw, expit(raw)) for f in review.FOLDS]
    report = review._summary(rows)
    assert report["total"]["pairs"] == 0 and report["mean_rate"]["K"] is None
    assert report["total"]["repairs_from_T"]["M_only"]["kept_fraction"] is None
    assert report["total"]["arms"]["Mpruned"]["vs"]["M"]["retained_over_T_fraction"] is None


@pytest.mark.parametrize("fn,fp,expected", [(4, 3, True), (4, 4, False), (5, 0, False), (6, 0, False)])
def test_relief_requires_both_strictly_fewer_misses_and_no_extra_errors(fn, fp, expected):
    arms = dict(K=dict(fn=5, fp=2), M=dict(fn=fn, fp=fp), Mpruned=dict(fn=2, fp=0))
    assert review._relief(arms) == {"M": expected, "Mpruned": True}


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    monkeypatch.setattr(decide, "OOF", tmp_path)
    monkeypatch.setattr(review, "PRIVATE", tmp_path)
    rng = np.random.default_rng(846)
    records = {name: [] for name in (*review.MODELS, "J")}
    history, batches = [], []
    for outer, (lost, found) in enumerate(((8, 2), (8, 2), (9, 2), (9, 2), (9, 3))):
        counts = dict(positive=dict(wins=found, losses=lost))
        history.append(dict(outer=outer, comparisons=dict(J=dict(HYP_no_STTC=dict(counts=counts)))))
        n = lost + found
        y = np.zeros((n + 8, 5), bool)
        y[:n, 4] = True
        y[1:n:2, 3] = True
        y[n:n+5] = np.eye(5, dtype=bool)
        y[-3:, 3] = y[-3:, 2] = True
        y[-1, 4] = True  # This J-to-K transition must be excluded by STTC.
        scores = {}
        for name in records:
            raw = rng.integers(-1, 2, y.shape).astype("<f8")
            if name in ("J", "K"):
                raw[:lost, 4] = raw[-1, 4] = float(name == "J")
                raw[lost:n, 4] = float(name == "K")
                raw[n+4, 4] = 0.
            scores[name] = raw
            p = expit(raw)
            folder = tmp_path / name
            folder.mkdir(exist_ok=True)
            np.savez(folder / f"{outer}.npz", scores=raw, prob=p, inner_auc=np.array([.75]), best=0)
            row = dict(fold=outer, scores_sha256=sha256(raw.tobytes()).hexdigest(),
                       probabilities_sha256=sha256(p.tobytes()).hexdigest(), classes={}, groups={})
            for key in review.GROUPS:
                if key in review.CLASSES:
                    field, c, mask = "classes", review.CLASSES.index(key), np.ones(len(y), bool)
                else:
                    field, c, mask = "groups", 4, (y[:, 3] if key == "HYP_CD" else ~y[:, 2])
                truth, s = y[mask, c], raw[mask, c]
                cost = _loss(truth, s)
                row[field][key] = dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                                       pairs=cost.size, loss=float(cost.sum()),
                                       fn=int((truth & (s <= 0)).sum()), fp=int((~truth & (s > 0)).sum()))
            records[name].append(row)
        batches.append((y, scores))
    y = np.vstack([a for a, _ in batches])
    fold = np.repeat(review.FOLDS, [len(a) for a, _ in batches])
    monkeypatch.setattr(review, "index", lambda: (y, fold))
    monkeypatch.setattr(review.constraint, "published", lambda: dict(folds=records))
    monkeypatch.setattr(review, "_read", lambda _: dict(folds=history))
    return {k: deepcopy(records[k]) for k in review.MODELS}, history, batches


def test_audit_checks_all_five_labels_and_only_writes_private_positions(synthetic, tmp_path):
    folds, _, batches = synthetic
    result = review.audit(folds)
    assert review.audit(folds) == result
    text = json.dumps(result, allow_nan=False)
    assert "fit_index" not in text and "regressions" not in text and "scores" not in text
    assert result["tracked"]["total"]["new_fn"]["n"] == 43
    assert result["tracked"]["total"]["recovered_fn"]["n"] == 11
    path = tmp_path / "morphology_cases.json"
    private = json.loads(path.read_bytes())
    start = 0
    for outer, (labels, scores) in enumerate(batches):
        ids = np.arange(start, start + len(labels))
        start += len(labels)
        errors = {k: (a > 0) != labels for k, a in scores.items()}
        subset = labels[:, 4] & ~labels[:, 2]
        for key, lost in (("new_fn", True), ("recovered_fn", False)):
            selected = subset & (errors["K"][:, 4] == lost) & (errors["J"][:, 4] != lost)
            assert private[outer]["tracked"][key]["fit_index"] == ids[selected].tolist()
            for arm in review.FOLLOW:
                expected = int((selected & errors[arm][:, 4]).sum())
                assert result["tracked"]["folds"][outer][key][arm]["fn"] == expected
        for arm, ref in (("M", "K"), ("Mpruned", "K"), ("Mpruned", "M")):
            for c, key in enumerate(review.CLASSES):
                regressed = errors[arm][:, c] & ~errors[ref][:, c]
                row = private[outer]["regressions"][arm][ref][key]
                assert row["fn"] == ids[regressed & labels[:, c]].tolist()
                assert row["fp"] == ids[regressed & ~labels[:, c]].tolist()
                group = result["groups"][key]["folds"][outer]
                assert group["arms"][arm]["vs"][ref]["losses"] == regressed.sum()
    for arm in review.FOLLOW:
        for key in review.CLASSES:
            pooled = result["groups"][key]["total"]["arms"][arm]["vs"]["K"]
            classes = result["class_decisions"][arm]["K"][key]
            assert all(pooled[k] == classes[k] for k in ("wins", "losses", "both_wrong"))
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="private"):
        review.audit(folds)


def test_reject_changed_reference_cohort_or_predictions_before_writing(synthetic, tmp_path):
    folds, history, _ = synthetic
    changed = deepcopy(folds)
    changed["K"][2]["scores_sha256"] = "other"
    with pytest.raises(ValueError, match="references"):
        review.audit(changed)
    changed = deepcopy(folds)
    changed["M"][0]["groups"]["HYP_CD"]["fn"] += 1
    with pytest.raises(ValueError, match="Registered"):
        review.audit(changed)
    history[0]["comparisons"]["J"]["HYP_no_STTC"]["counts"]["positive"]["wins"] += 1
    with pytest.raises(ValueError, match="cohort"):
        review.audit(folds)
    path = tmp_path / "J/0.npz"
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    data["prob"][0, 0] += .01
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Changed predictions"):
        review.audit(folds)
    assert not (tmp_path / "morphology_cases.json").exists()
