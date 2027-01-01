"""Generated folds only. Never open a training or prediction cache."""

from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import order_pairs as op


def _install(monkeypatch, folds):
    labels, groups, counts = [], [], []
    records = {k: [] for k in op.BASELINES}
    outputs = {}
    for i, (y, paths) in enumerate(folds):
        labels.append(y)
        groups.extend([i] * len(y))
        missed = (y[:, 1] == 1) & (y.sum(1) == 1)
        for name in op.MODELS:
            raw = np.zeros(y.shape, dtype="<f8")
            raw[:, 1] = paths.get(name, paths["T"])
            prob = expit(raw)
            outputs[name, i] = raw, prob
            if name in op.SHARED_FN_MODELS:
                missed &= raw[:, 1] <= 0.
            if name in records:
                records[name].append(dict(fold=i, scores_sha256=sha256(raw.tobytes()).hexdigest(),
                                          probabilities_sha256=sha256(prob.tobytes()).hexdigest()))
        counts.append(int(missed.sum()))
    monkeypatch.setattr(op.nested, "index", lambda: (np.vstack(labels), np.array(groups)))
    monkeypatch.setattr(op, "_references", lambda: (records, counts))
    monkeypatch.setattr(op, "_load", lambda root, name, i, shape: outputs[name, i])
    return outputs, counts


def _example():
    y = np.zeros((9, 5), int)
    y[0, 1] = 1
    y[1:6, 2] = y[2:4, 3] = 1
    y[6, [1, 2]] = y[7, [0, 1]] = y[8, 0] = 1  # all three excluded
    paths = {
        "T": [0, 1, 1, -1, -1, 0, -9, -9, 9],
        "C": [0, -1, 1, 1, -1, 0, -9, -9, 9],
        "G": [1, 1, 0, 1, 2, 0, 9, 9, -9],
        "Gshift": [0, 1, 0, -1, 0, 1, 9, 9, -9],
    }
    paths["C_joint"] = np.asarray(paths["T"]) + 1
    paths["G_joint"] = paths["G"]
    return y, paths


def test_pairwise_half_mass_and_threshold_flips(monkeypatch):
    _install(monkeypatch, [_example()] * 5)
    report = op.analyze()
    json.dumps(report, allow_nan=False)
    first = report["primary"]["folds"][0]
    assert (first["positive"], first["negative"], first["pairs"], first["shared_fn"]) == (1, 5, 5, 1)
    g = first["arms"]["G"]
    assert (g["loss"], g["fixed_vs_t"], g["introduced_vs_t"]) == (2., 2., 1.5)
    assert (g["fixed_vs_c"], g["introduced_vs_c"]) == (2., 1.5)
    assert g["retained_c"] == g["retained_c_fraction"] == .5
    assert (g["wins_vs_c"], g["losses_vs_c"], g["recovered_shared_fn"]) == (2, 2, 1)
    assert first["g_vs_shift"] == dict(both_fixed=1., both_introduced=1., g_only_fixed=1.,
                                       shift_only_fixed=.5, g_only_introduced=.5, shift_only_introduced=1.)
    total = report["primary"]["total"]
    assert total["pairs"] == 25 and total["arms"]["G"]["retained_c_fraction"] == .5
    assert total["g_vs_shift"]["shift_only_fixed"] == 2.5
    assert total["arms"]["Gshift"]["recovered_shared_fn"] == 0  # p exactly .5
    joint = report["joint"]["total"]
    assert joint["shared_fn"] == total["shared_fn"] == 5
    assert joint["arms"]["C_joint"]["recovered_shared_fn"] == 5
    assert joint["arms"]["G_joint"]["retained_c_fraction"] is None
    assert joint["arms"]["Gshift_joint"]["fixed_vs_c"] == 0
    assert joint["g_vs_shift"]["g_only_fixed"] == 10


def test_shared_set_requires_all_original_six_and_is_independent_of_joint(monkeypatch):
    folds = [_example() for _ in range(5)]
    for (_, paths), arm in zip(folds, ("A", "B", "D", "E")):
        paths[arm] = np.ones(9)
    _install(monkeypatch, folds)
    report = op.analyze()
    for key, name in (("primary", "G"), ("joint", "G_joint")):
        section = report[key]
        assert [r["shared_fn"] for r in section["folds"]] == [0, 0, 0, 0, 1]
        assert section["total"]["arms"][name]["recovered_shared_fn"] == 1


def test_zero_support_and_no_cross_fold_pairs(monkeypatch):
    _install(monkeypatch, [(row[None, :], {"T": [0.]}) for row in np.eye(5, dtype=int)])
    result = op.analyze()
    for key in op.DESIGNS:
        total = result[key]["total"]
        assert total["positive"] == 1 and total["negative"] == 3 and total["pairs"] == 0
        assert all(a["loss"] == 0 and a["retained_c_fraction"] is None for a in total["arms"].values())


def test_chunked_unequal_folds_match_independent_scalar_count(monkeypatch):
    rng = np.random.default_rng(726)
    folds = []
    expected = {name: np.zeros(5) for name in op.DESIGNS}
    for n in (1, 7, 64, 66, 129):
        y = np.zeros((n + 11, 5), int)
        y[:n, 1] = y[n:, 4] = 1
        paths = {k: rng.integers(-3, 4, len(y)) for k in op.MODELS}
        folds.append((y, paths))
        for i in range(n):
            for j in range(n, len(y)):
                for key, models in op.DESIGNS.items():
                    t, c, g, s, _ = [.5 - .5 * np.sign(paths[k][i] - paths[k][j]) for k in models]
                    expected[key] += [max(t - c, 0.), max(t - max(c, g), 0.),
                                      max(min(c, s) - g, 0.), max(g - max(c, s), 0.),
                                      max(min(c, g) - s, 0.)]
    _install(monkeypatch, folds)
    report = op.analyze()
    for key, models in op.DESIGNS.items():
        total = report[key]["total"]
        g, unique = total["arms"][models[2]], total["g_vs_shift"]
        fixes, retained, new, cost, shift = expected[key]
        assert g["retained_c"] == retained and g["retained_c_fraction"] == retained / fixes
        assert (unique["g_only_fixed"], unique["g_only_introduced"], unique["shift_only_fixed"]) == (
            new, cost, shift)


def test_rejects_baseline_drift_or_changed_miss_count(monkeypatch):
    outputs, counts = _install(monkeypatch, [_example()] * 5)
    counts[0] += 1
    with pytest.raises(ValueError, match="fold count"):
        op.analyze()
    counts[0] -= 1
    outputs["C_joint", 1][0][0, 1] += .1
    with pytest.raises(ValueError, match="C_joint"):
        op.analyze()
    outputs["E", 0][1][0, 1] += .1
    with pytest.raises(ValueError, match="changed for E"):
        op.analyze()


def test_original_523_lock_reads_only_declared_aggregate_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "PUBLIC", tmp_path)
    for stage in ("first", "second"):
        (tmp_path / f"grouped_{stage}.json").write_text(json.dumps({"folds": {stage: []}}))
    path = tmp_path / "balanced_neighbors.json"
    counts = [100, 100, 101, 104, 118]
    group = dict(folds=[dict(fold=i, events=v) for i, v in enumerate(counts)],
                 all_shared_fn=dict(events=sum(counts)))
    path.write_text(json.dumps({"groups": {"MI_only": group}}))
    assert op._references() == ({"first": [], "second": []}, counts)
    group["folds"][2]["events"] -= 1
    group["all_shared_fn"]["events"] -= 1
    path.write_text(json.dumps({"groups": {"MI_only": group}}))
    with pytest.raises(ValueError, match="Original shared"):
        op._references()
