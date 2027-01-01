"""Synthetic O comparisons, publication checks and private threshold ledgers."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import coherence_cases as cases


def _loss(truth, raw):
    return (1. - np.sign(raw[truth, None] - raw[~truth])) / 2


def test_direct_intersections_ties_and_positive_partition_across_blocks():
    rng = np.random.default_rng(287)
    truth = np.arange(101) % 3 != 0
    support = np.arange(len(truth)) % 2 == 1
    scores = rng.integers(-2, 3, (len(cases.MODELS) + 1, len(truth)))
    row = cases._fold(truth, scores[:-1], expit(scores[:-1]), scores[-1], support)
    loss = {k: _loss(truth, s) for k, s in zip((*cases.MODELS, "J"), scores, strict=True)}
    common = np.minimum(loss["J"], loss["K"])
    fixed = np.maximum(common - loss["O"], 0.)
    assert row["shared_jk"] == dict(mass=common.sum(), fixed_by_O=fixed.sum(),
                                   remaining=np.minimum(common, loss["O"]).sum())
    for new, old in cases.COMPARISONS:
        result = row["arms"][new]["vs"][old]
        assert result["fixed"] == np.maximum(loss[old] - loss[new], 0.).sum()
        assert result["introduced"] == np.maximum(loss[new] - loss[old], 0.).sum()
        if old != "T":
            ancestor = "T" if old == "K" else "K"
            expected = np.maximum(loss[ancestor] - np.maximum(loss[new], loss[old]), 0.)
            assert result["retained_over_" + ancestor] == expected.sum()
    for key, subset in (("nonzero", support[truth]), ("zero", ~support[truth])):
        s = row["by_positive_code"][key]
        assert s["positive"] == subset.sum()
        assert s["pairs"] == subset.sum() * (~truth).sum()
        assert s["K_loss"] == loss["K"][subset].sum()
        assert s["fixed_shared_jk"] == fixed[subset].sum()


def test_half_tie_pruning_and_empty_support_are_not_promoted():
    raw = np.zeros((len(cases.MODELS), 2))
    for name, v in (("K", -1), ("O", 1), ("Odiff", -1)):
        raw[cases.MODELS.index(name), 0] = v
    rows = []
    for i in cases.FOLDS:
        y = np.array([i == 1, False])
        rows.append(cases._fold(y, raw, expit(raw), raw[1], np.zeros(2, bool)))
    report = cases._summary(rows)
    assert report["mean_rate"]["O"] is None
    assert report["total"]["shared_jk"]["fixed_by_O"] == 1.
    assert report["total"]["by_positive_code"]["nonzero"]["pairs"] == 0
    for arm, expected in (("Ocommon", .5), ("Odiff", 1.)):
        change = report["total"]["arms"][arm]["vs"]["O"]
        assert change["introduced"] == expected
        assert change["retained_over_K"] == 1 - expected
        assert change["losses"] == 1  # p == .5 is a negative decision


def _ref(truth, base, score):
    a, b = _loss(truth, base), _loss(truth, score)
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()), pairs=b.size,
                loss=float(b.sum()), fixed=float(np.maximum(a-b, 0.).sum()),
                introduced=float(np.maximum(b-a, 0.).sum()),
                **cases._decisions(truth, expit(base), expit(score)))


@pytest.fixture
def sample(monkeypatch, tmp_path):
    rng = np.random.default_rng(391)
    records = {k: [] for k in (*cases.MODELS, "J")}
    predictions, batches, history = {}, [], []
    for i in cases.FOLDS:
        lost, won = (9 if i < 3 else 8), (3 if i == 0 else 2)
        n = lost + won
        labels = np.zeros((n + 7, 5), bool)
        labels[:n, cases.HYP] = True
        labels[n:n+3, cases.MI] = True
        labels[n+2:n+4, 2] = True
        labels[n+4, 3] = True
        labels[n+5, 0] = True
        labels[-1, [2, cases.HYP]] = True  # HYP with STTC is outside both cohorts.
        batches.append(labels)
        counts = dict(positive=dict(losses=lost, wins=won))
        history.append(dict(outer=i, comparisons=dict(J=dict(HYP_no_STTC=dict(counts=counts)))))
        scores = {k: rng.integers(-2, 3, labels.shape).astype(float) for k in records}
        scores["J"][:, cases.MI] = scores["K"][:, cases.MI]
        for k in ("J", "K"):
            scores[k][:lost, cases.HYP] = scores[k][-1, cases.HYP] = int(k == "J")
            scores[k][lost:n, cases.HYP] = int(k == "K")
        scores["Ozero"] = scores["K"].copy()
        mask = cases._groups(labels)["MI_only"][1]
        for name, score in scores.items():
            p = expit(score)
            digest = dict(scores_sha256=sha256(score.tobytes()).hexdigest(),
                          probabilities_sha256=sha256(p.tobytes()).hexdigest())
            classes = {k: _ref(labels[:, c], scores["T"][:, c], score[:, c])
                       for c, k in enumerate(cases.CLASSES)}
            group = _ref(labels[mask, cases.MI], scores["T"][mask, cases.MI], score[mask, cases.MI])
            records[name].append(dict(fold=i, classes=classes, groups=dict(MI_only=group), **digest))
            predictions[name, i] = score, p, digest
    labels = np.vstack(batches)
    fold = np.repeat(cases.FOLDS, list(map(len, batches)))
    monkeypatch.setattr(cases, "PRIVATE", tmp_path)
    monkeypatch.setattr(cases, "index", lambda: (labels, fold))
    monkeypatch.setattr(cases, "_supported", lambda i, f: np.flatnonzero(f == i) % 2 == 0)
    monkeypatch.setattr(cases, "_read", lambda name: dict(folds=history))
    monkeypatch.setattr(cases.constraint, "published", lambda: dict(folds=records))
    monkeypatch.setattr(cases.pairs, "prediction", lambda name, i: predictions[name, i])
    return {k: deepcopy(records[k]) for k in cases.MODELS}, predictions, labels, fold


def test_positions_are_private_and_reconcile_with_cohorts(sample, tmp_path):
    folds, predictions, labels, fold = sample
    report = cases.audit(folds)
    assert cases.audit(folds) == report
    text = json.dumps(report, allow_nan=False)
    assert all(key not in text for key in ("fit_index", "regressions", "scores_sha256"))
    assert {k: v["n"] for k, v in report["tracked"]["total"].items()} == cases.COHORTS
    path = tmp_path / "coherence_cases.json"
    rows = json.loads(path.read_bytes())
    for i in cases.FOLDS:
        ids = np.flatnonzero(fold == i)
        y = labels[ids]
        wrong = {k: (predictions[k, i][1] > .5) != y for k in (*cases.MODELS, "J")}
        for new, old in cases.COMPARISONS:
            for key, changes in (("regressions", ~wrong[old] & wrong[new]),
                                 ("repairs", wrong[old] & ~wrong[new])):
                for c, name in enumerate(cases.CLASSES):
                    item = rows[i][key][new][old][name]
                    assert item["fn"] == ids[changes[:, c] & y[:, c]].tolist()
                    assert item["fp"] == ids[changes[:, c] & ~y[:, c]].tolist()
        for key, missed in (("new_fn", True), ("recovered_fn", False)):
            mask = y[:, 4] & ~y[:, 2] & (wrong["K"][:, 4] == missed) & (wrong["J"][:, 4] != missed)
            assert rows[i]["tracked"][key]["fit_index"] == ids[mask].tolist()
            for name in cases.NAMES:
                lost = ids[mask & wrong[name][:, 4]].tolist()
                assert rows[i]["tracked"][key][name + "_fn"] == lost
                assert report["tracked"]["folds"][i][key][name]["fn"] == len(lost)
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="private"):
        cases.audit(folds)


def test_public_rebuild_uses_no_private_source_and_rejects_drift(sample, monkeypatch):
    folds = sample[0]
    report = cases.audit(folds)
    monkeypatch.setattr(cases, "index", lambda: pytest.fail("read private labels"))
    monkeypatch.setattr(cases.constraint, "published", lambda: pytest.fail("loaded private heads"))
    cases.check_public(json.loads(json.dumps(report)), folds)
    for path in (("groups", "MI", "total", "shared_jk", "fixed_by_O"),
                 ("groups", "MI_only", "folds", 0, "by_positive_code", "zero", "fixed"),
                 ("groups", "MI", "folds", 1, "arms", "Odiff", "vs", "O", "retained_over_K"),
                 ("groups", "MI", "folds", 0, "arms", "O", "vs", "Oenergy", "fixed"),
                 ("class_decisions", "Ocommon", "O", "CD", "losses"),
                 ("tracked", "folds", 2, "new_fn", "O", "tp")):
        changed = deepcopy(report)
        node = changed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] += 123
        with pytest.raises(ValueError):
            cases.check_public(changed, folds)


def test_changed_predictions_and_references_fail_before_saving(sample, tmp_path):
    folds, predictions, _, _ = sample
    changed = deepcopy(folds)
    changed["K"][0]["scores_sha256"] = ""
    with pytest.raises(ValueError, match="references"):
        cases.audit(changed)
    changed = deepcopy(folds)
    changed["Ocommon"][0]["probabilities_sha256"] = ""
    with pytest.raises(ValueError, match="predictions"):
        cases.audit(changed)
    predictions["J", 1][0][0, cases.MI] += 1
    with pytest.raises(ValueError, match="J/K"):
        cases.audit(folds)
    assert not (tmp_path / "coherence_cases.json").exists()
