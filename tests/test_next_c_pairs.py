"""Synthetic outer predictions for the within-fold C subset comparisons."""

import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import c_pairs as cp


def _install(monkeypatch, tmp_path, folds):
    labels, groups = [], []
    for outer, (y, paths) in enumerate(folds):
        labels.append(y)
        groups.extend([outer] * len(y))
        for name in cp.MODELS:
            folder = tmp_path / name
            folder.mkdir(exist_ok=True)
            scores = np.zeros(y.shape)
            scores[:, 1] = paths.get(name, paths["T"])
            np.savez(folder / f"{outer}.npz", scores=scores, prob=expit(scores))
    monkeypatch.setattr(cp.nested, "OOF", tmp_path)
    monkeypatch.setattr(cp.nested, "index", lambda: (np.vstack(labels), np.array(groups)))


def _example():
    y = np.zeros((9, 5), int)
    y[0, 1] = 1
    y[1:6, 2] = 1
    y[2:4, 3] = 1  # negatives may have multiple non-NORM labels
    y[6, [1, 2]] = 1
    y[7, [0, 1]] = 1
    y[8, 0] = 1
    # The last three rows must be excluded from both ranking and decisions.
    paths = {"T": [0, 1, 1, -1, -1, 0, 10, 10, -10],
             "C0": [0, 0, 1, -1, -1, 0, 10, 10, -10],
             "C": [0, -1, -1, 0, 1, 1, -10, -10, 10],
             "Ct": [0, 0, -1, 1, 0, -1, 10, 10, -10]}
    return y, paths


def test_half_repairs_and_c0_unique_mass_are_intersected_per_pair(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, [_example()] * 5)
    report = cp.analyze()
    json.dumps(report, allow_nan=False)
    assert [r["outer"] for r in report["folds"]] == list(range(5))
    first = report["folds"][0]
    assert (first["positive"], first["negative"], first["pairs"]) == (1, 5, 5)
    a = first["arms"]["Ct"]
    assert (a["fixed_vs_t"], a["introduced_vs_t"]) == (2., 1.5)
    assert (a["retained_c"], a["shared_introduced"]) == (1.5, 1.)
    assert (a["c_only_fixed"], a["c_only_introduced"]) == (.5, 1.)
    assert (a["fixed_vs_c"], a["introduced_vs_c"]) == (1.5, 1.)
    assert (a["fixed_vs_c0"], a["introduced_vs_c0"]) == (1.5, 1.5)
    assert (a["wins_vs_c"], a["losses_vs_c"]) == (2, 1)
    assert a["retained_c_unique"] == 1.
    assert a["retained_c_unique_fraction"] == pytest.approx(2 / 3)
    assert first["arms"]["C0"]["retained_c_unique"] == 0.
    assert report["total"]["pairs"] == 25
    assert report["total"]["arms"]["Ct"]["retained_c_fraction"] == .75
    assert report["total"]["arms"]["C"]["retained_c_unique"] == 7.5


def test_missing_support_and_zero_repair_denominators(monkeypatch, tmp_path):
    y = np.eye(5, dtype=int)
    data = [(y[[j]], {"T": [0.]}) for j in range(5)]
    _install(monkeypatch, tmp_path, data)
    report = cp.analyze()
    assert report["total"]["pairs"] == 0
    for row in [report["total"], *report["folds"]]:
        for a in row["arms"].values():
            assert a["retained_c_fraction"] is a["retained_c_unique_fraction"] is None
            assert a["loss"] == 0


def test_chunked_unequal_folds_match_scalar_accounting(monkeypatch, tmp_path):
    rng = np.random.default_rng(28)
    folds = []
    expected = np.zeros(3)
    for n in (2, 8, 25, 64, 70):
        y = np.zeros((n + 7, 5), int)
        y[:n, 1] = y[n:, 4] = 1
        paths = {k: rng.integers(-2, 3, len(y)) for k in cp.MODELS}
        folds.append((y, paths))
        for i in range(n):
            for j in range(n, len(y)):
                def loss(k):
                    diff = paths[k][i] - paths[k][j]
                    return 0. if diff > 0 else .5 if diff == 0 else 1.
                t, c, a = map(loss, ("T", "C", "Cps"))
                expected += [max(0., min(t - c, t - a)), max(0., t - c), max(0., c - a)]
    _install(monkeypatch, tmp_path, folds)
    result = cp.analyze()["total"]["arms"]["Cps"]
    assert result["retained_c"] == expected[0]
    assert result["retained_c_fraction"] == expected[0] / expected[1]
    assert result["fixed_vs_c"] == expected[2]
    np.savez(tmp_path / "Ctp/3.npz", scores=np.zeros((2, 5)), prob=np.zeros((2, 5)))
    with pytest.raises(ValueError, match="Invalid out-of-fold"):
        cp.analyze()
