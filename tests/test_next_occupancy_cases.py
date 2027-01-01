"""Synthetic P pair and identity checks only. No real scores or observations."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import occupancy_cases as cases


def _loss(truth, scores):
    return .5 * (1. - np.sign(scores[truth, None] - scores[~truth]))


def test_p_complete_window_support_contract(monkeypatch):
    from scripts.next_hl import occupancy_design
    fold = np.array([0, 1, 2, 3])
    ticks = np.array([0, 200, 400, 960])
    monkeypatch.setattr(occupancy_design, "support", lambda f: (ticks, np.zeros(len(f), int)))
    assert cases._support(fold).tolist() == [False, True, True, True]
    for invalid in (160, 201, 1000):
        ticks[0] = invalid
        with pytest.raises(ValueError, match="support"):
            cases._support(fold)


def test_p_direct_half_losses_and_all_four_support_cells():
    rng = np.random.default_rng(173)
    truth = np.arange(130) % 3 != 0  # span multiple loss blocks
    supported = np.arange(len(truth)) % 4 < 2
    raw = rng.integers(-2, 3, (len(cases.FOCUS), len(truth)))
    row = cases._fold(truth, raw, expit(raw), supported)
    loss = {k: _loss(truth, s) for k, s in zip(cases.FOCUS, raw, strict=True)}
    for new, old in cases.DIRECT:
        d = row["arms"][new]["vs"][old]
        assert d["fixed"] == np.maximum(loss[old] - loss[new], 0.).sum()
        assert d["introduced"] == np.maximum(loss[new] - loss[old], 0.).sum()
        kept = np.minimum((loss["K"] - loss[new]).clip(min=0), (loss["K"] - loss[old]).clip(min=0))
        assert d["retained_over_K"] == kept.sum()
    for name, pos, neg in (("both_supported", True, True), ("missing_positive", False, True),
                           ("missing_negative", True, False), ("missing_both", False, False)):
        keep = (supported[truth, None] == pos) & (supported[~truth] == neg)
        k, p = loss["K"][keep], loss["P"][keep]
        assert row["by_support"][name] == dict(
            pairs=k.size, K_loss=k.sum(), P_loss=p.sum(),
            fixed=(k-p).clip(min=0).sum(), introduced=(p-k).clip(min=0).sum())


def test_p_deletions_half_ties_strict_threshold_and_missing_side():
    raw = np.zeros((len(cases.FOCUS), 2))
    for name, v in (("K", -1), ("P", 1), ("Pscatter", -1)):
        raw[cases.FOCUS.index(name), 0] = v
    rows = [cases._fold(np.array([i == 2, False]), raw, expit(raw), np.zeros(2, bool))
            for i in cases.FOLDS]
    report = cases._summary(rows)
    assert report["mean_rate"]["P"] is None
    assert report["total"]["without_windows"]["wins"] == 1
    for k, regressions in (("Pmass", .5), ("Pscatter", 1.)):
        d = report["total"]["arms"][k]["vs"]["P"]
        assert d["introduced"] == regressions
        assert d["retained_over_K"] == 1 - regressions
        assert d["losses"] == 1


def _reference(y, t, s):
    before, after = _loss(y, t), _loss(y, s)
    return dict(positive=int(y.sum()), negative=int((~y).sum()), pairs=before.size,
                loss=float(after.sum()), fixed=float((before-after).clip(min=0).sum()),
                introduced=float((after-before).clip(min=0).sum()),
                **cases._decisions(y, expit(t), expit(s)))


@pytest.fixture
def sample(monkeypatch, tmp_path):
    rng = np.random.default_rng(318)
    rows = {k: [] for k in (*cases.MODELS, "J")}
    batches, scores, private, previous = [], {}, [], []
    start = 0
    for i in cases.FOLDS:
        lost, won = 8 + (i < 3), 2 + (i == 0)
        n = lost + won
        labels = np.zeros((n + 8, 5), bool)
        labels[:n, cases.HYP] = True
        labels[:3, 3] = True
        labels[n:n+4, 1] = True
        labels[n+2:n+5, 2] = True
        labels[n+5, 3] = True
        labels[n+6, 0] = True
        labels[-1, [2, cases.HYP]] = True  # exclude from both HYP cohorts
        batches.append(labels)
        baseline = {k: rng.integers(-2, 3, labels.shape).astype(float) for k in rows}
        for k in ("J", "K"):
            baseline[k][:lost, cases.HYP] = baseline[k][-1, cases.HYP] = int(k == "J")
            baseline[k][lost:n, cases.HYP] = int(k == "K")
        baseline["Pzero"] = baseline["K"].copy()
        baseline["Pwide"] = baseline["P"].copy()
        for k, raw in baseline.items():
            p = expit(raw)
            digest = dict(scores_sha256=sha256(raw.tobytes()).hexdigest(),
                          probabilities_sha256=sha256(p.tobytes()).hexdigest())
            scores[k, i] = raw, p, digest
            ref = baseline["T"]
            classes = {key: _reference(labels[:, c], ref[:, c], raw[:, c])
                       for c, key in enumerate(cases.CLASSES)}
            groups = {}
            for key, (target, mask) in cases._groups(labels).items():
                c = cases.CLASSES.index(target)
                groups[key] = _reference(labels[mask, c], ref[mask, c], raw[mask, c])
            rows[k].append(dict(fold=i, classes=classes, groups=groups, **digest))
        private.append(dict(outer=i, tracked=dict(
            new_fn=dict(fit_index=list(range(start, start+lost))),
            recovered_fn=dict(fit_index=list(range(start+lost, start+n))))))
        previous.append(dict(new_fn=dict(n=lost), recovered_fn=dict(n=won)))
        start += len(labels)
    (tmp_path / "coherence_cases.json").write_text(json.dumps(private), encoding="utf-8")
    labels = np.vstack(batches)
    fold = np.repeat(cases.FOLDS, list(map(len, batches)))
    monkeypatch.setattr(cases, "PRIVATE", tmp_path)
    monkeypatch.setattr(cases, "index", lambda: (labels, fold))
    monkeypatch.setattr(cases, "_support", lambda f: np.arange(len(f)) % 2 == 1)
    monkeypatch.setattr(cases, "_read", lambda name: dict(tracked=dict(folds=previous)))
    monkeypatch.setattr(cases.constraint, "published", lambda: dict(folds=rows))
    monkeypatch.setattr(cases.pairs, "prediction", lambda k, i: scores[k, i])
    return {k: deepcopy(rows[k]) for k in cases.MODELS}, scores, labels, fold


def test_p_cohorts_detections_and_all_threshold_positions_stay_private(sample, tmp_path):
    folds, scores, y, fold = sample
    report = cases.audit(folds)
    assert report == cases.audit(folds)
    text = json.dumps(report, allow_nan=False)
    assert all(k not in text for k in ("fit_index", "scores_sha256", "regressions"))
    path = tmp_path / "occupancy_cases.json"
    private = json.loads(path.read_bytes())
    for i, local in enumerate(private):
        ids = np.flatnonzero(fold == i)
        labels = y[ids]
        wrong = {k: (scores[k, i][1] > .5) != labels for k in (*cases.MODELS, "J")}
        for new, old in cases.COMPARISONS:
            for key, mask in (("repairs", wrong[old] & ~wrong[new]),
                              ("regressions", ~wrong[old] & wrong[new])):
                for c, name in enumerate(cases.CLASSES):
                    item = local[key][new][old][name]
                    assert item["fn"] == ids[mask[:, c] & labels[:, c]].tolist()
                    assert item["fp"] == ids[mask[:, c] & ~labels[:, c]].tolist()
        for key, new_fn in (("new_fn", True), ("recovered_fn", False)):
            mask = labels[:, 4] & ~labels[:, 2] & (wrong["K"][:, 4] == new_fn) & (wrong["J"][:, 4] != new_fn)
            assert local["tracked"][key]["fit_index"] == ids[mask].tolist()
            for name in cases.NAMES:
                counts = report["tracked"]["folds"][i][key][name]
                assert local["tracked"][key][name + "_fn"] == ids[mask & wrong[name][:, 4]].tolist()
                assert counts["both_fn_with_P"] == int((mask & wrong[name][:, 4] & wrong["P"][:, 4]).sum())
    path.write_text("altered", encoding="utf-8")
    with pytest.raises(ValueError, match="private P"):
        cases.audit(folds)


def test_p_public_rebuild_and_tampering(sample, monkeypatch):
    folds = sample[0]
    report = json.loads(json.dumps(cases.audit(folds)))
    monkeypatch.setattr(cases, "index", lambda: pytest.fail("read labels"))
    monkeypatch.setattr(cases.constraint, "published", lambda: pytest.fail("read predictions"))
    cases.check_public(report, folds)
    for path in (("groups", "MI_only", "folds", 0, "arms", "Pmass", "vs", "P", "retained_over_K"),
                 ("groups", "CD", "folds", 0, "by_support", "missing_negative", "fixed"),
                 ("groups", "STTC_MI", "total", "arms", "P", "vs", "Pmix", "introduced"),
                 ("tracked", "folds", 1, "new_fn", "Pwhole", "both_tp_with_P"),
                 ("class_decisions", "Pscatter", "P", "HYP", "wins")):
        changed = deepcopy(report)
        node = changed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] += 123
        with pytest.raises(ValueError):
            cases.check_public(changed, folds)


def test_p_reference_prediction_and_same_size_wrong_cohort_fail_before_save(sample, tmp_path):
    folds = sample[0]
    for model, error in (("K", "references"), ("Pwhole", "predictions")):
        changed = deepcopy(folds)
        changed[model][0]["scores_sha256"] = ""
        with pytest.raises(ValueError, match=error):
            cases.audit(changed)
    path = tmp_path / "coherence_cases.json"
    rows = json.loads(path.read_bytes())
    rows[0]["tracked"]["new_fn"]["fit_index"][0] += 1
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="identities"):
        cases.audit(folds)
    assert not (tmp_path / "occupancy_cases.json").exists()
