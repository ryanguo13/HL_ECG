"""Accounting for old weights, normalized component means and axis contrasts."""

from itertools import permutations
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.next_hl import energy_paths as ep
from scripts.next_hl.split import PUBLIC


def test_project_keeps_blocks_and_components_separate():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(9, 768))
    w = rng.normal(size=(768, 5))
    common, contrast = ep.project(x, w)
    average = x.reshape(9, 2, 24, 16).mean(-1).repeat(16, axis=-1).reshape(x.shape)
    np.testing.assert_allclose(common, average @ w, atol=1e-12)
    np.testing.assert_allclose(contrast, (x - average) @ w, atol=1e-12)
    np.testing.assert_allclose(ep.project(average, w)[1], 0, atol=1e-12)
    with pytest.raises(ValueError):
        ep.project(x[:, 1:], w[1:])


def test_all_orders_include_ties_and_can_offset_one_another():
    y = np.array([1, 0, 1, 0, 0], bool)
    base = np.array([1, 1, -1, 0, 1])
    adds = np.array([[0, 1, -1, -1, 0], [1, 0, 2, 0, -1], [-1, -1, 0, 1, 0]])
    endpoints, result = ep.paths(y, base, base + adds.sum(0), adds)
    reference = np.zeros_like(result)
    for row, order in enumerate(permutations(range(3))):
        current = base
        for j in order:
            reference[row, j] = roc_auc_score(y, current + adds[j]) - roc_auc_score(y, current)
            current = current + adds[j]
    np.testing.assert_allclose(result, reference, atol=1e-15)
    report = ep.report(result)
    assert report["delta"] == pytest.approx(endpoints[1] - endpoints[0])
    assert report["contrast"]["low"] < report["contrast"]["high"]
    with pytest.raises(ValueError, match="do not close"):
        ep.paths(y, base, base, adds)
    with pytest.raises(ValueError, match="Undefined"):
        ep._auc(np.ones_like(y), base)


def test_path_sums_recover_all_published_rank_changes():
    data = json.loads((PUBLIC / "energy_paths.json").read_bytes())
    folds = json.loads((PUBLIC / "grouped_coherence.json").read_bytes())["folds"]
    assert data["terms"] == list(ep.TERMS) and data["orders"] == 6
    assert tuple(data["arms"]) == ep.ARMS
    for name, table in data["arms"].items():
        for g in (*ep.CLASSES, *ep.constraint.GROUPS, "macro"):
            def value(row):
                if g == "macro":
                    return row["macro"]["auroc"]
                return row["classes" if g in ep.CLASSES else "groups"][g]["auroc"]
            d = table[g]
            diff = [value(a) - value(b) for a, b in zip(folds[name], folds["K"], strict=True)]
            parts = np.asarray(d["fold_means"])
            np.testing.assert_allclose(parts.sum(1), diff, atol=1e-14, rtol=0)
            assert d["delta"] == pytest.approx(np.mean(diff), abs=1e-14)
            for term, mean in zip(ep.TERMS, parts.mean(0), strict=True):
                v = d[term]
                assert v["low"] <= mean + 1e-15 and mean <= v["high"] + 1e-15
                assert v["mean"] == pytest.approx(mean, abs=1e-14)
