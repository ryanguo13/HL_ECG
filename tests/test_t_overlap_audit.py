"""Compare the block histogram to direct enumeration on synthetic scores."""

from itertools import product
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts import t_overlap_audit as audit


@pytest.mark.parametrize("block", [1, 3, 32])
def test_exact_pairs_and_half_ties(block):
    rng = np.random.default_rng(2026)
    y = np.arange(19) % 2
    scores = rng.integers(-2, 3, size=(len(audit.NAMES), len(y))).astype(float)
    s = audit.ranking(y, scores, block)
    pairs = list(product(np.flatnonzero(y), np.flatnonzero(1 - y)))
    losses = [[1. if v[i] < v[j] else .5 if v[i] == v[j] else 0. for v in scores]
              for i, j in pairs]
    assert s["pairs"] == len(pairs)
    assert s["t_auroc"] == pytest.approx(roc_auc_score(y, scores[0]))
    assert s["t_ties"] == sum(x[0] == .5 for x in losses) > 0
    assert s["t_inversions"] == sum(x[0] == 1 for x in losses)
    assert s["shared_loss"] == sum(min(x) for x in losses)
    assert s["all_inverted"] == sum(min(x) == 1 for x in losses)
    for i, key in enumerate(audit.NAMES[1:], 1):
        b = s["branches"][key]
        assert b["auroc"] == pytest.approx(roc_auc_score(y, scores[i]))
        assert b["repairs"] == sum(x[0] == 1 and x[i] == 0 for x in losses)
        assert b["cost"] == sum(x[0] == 0 and x[i] == 1 for x in losses)
        assert b["repair_mass"] == sum(max(0, x[0] - x[i]) for x in losses)
        assert b["cost_mass"] == sum(max(0, x[i] - x[0]) for x in losses)
        assert b["t_minus_branch_auroc"] == (b["cost_mass"] - b["repair_mass"]) / len(pairs)
        others = [(x[i], x[:i] + x[i + 1:]) for x in losses]
        assert b["unique_repairs"] == sum(d == 0 and min(o) == 1 for d, o in others)
        assert b["unique_cost"] == sum(d == 1 and max(o) == 0 for d, o in others)
        assert b["unique_repair_mass"] == sum(max(0, min(o) - d) for d, o in others)
        assert b["unique_cost_mass"] == sum(max(0, d - max(o)) for d, o in others)


def test_strict_inversion_and_fraction_boundaries():
    y = np.array([0, 1])
    scores = np.tile(y, (len(audit.NAMES), 1)).astype(float)
    s = audit.ranking(y, scores)
    assert s["share_of_t_inversions"] is None and s["share_of_t_loss"] is None
    s = audit.ranking(y, 0. * scores)
    assert s["share_of_t_inversions"] is None and s["share_of_t_loss"] == 1.
    scores[1:] *= -1
    s = audit.ranking(y, -scores)
    assert s["all_inverted"] == 0
    assert all(b["unique_repairs"] == 0 for b in s["branches"].values())
    scores[2:] *= -1
    s = audit.ranking(y, -scores)
    assert s["branches"]["Y"]["unique_repairs"] == 1
    assert audit.ranking(y, scores)["branches"]["Y"]["unique_cost"] == 1
    with pytest.raises(ValueError, match="both positive"):
        audit.ranking(y * 0, scores)
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        audit.ranking(y, scores)


def test_dev_decisions_use_existing_thresholds_with_strict_greater_than(monkeypatch):
    y = np.tile(np.array([0, 0, 1, 1])[:, None], (1, 5))
    p = np.tile(np.array([.5, .7, .3, .6])[:, None], (1, 5))

    def load(root, name):
        threshold = {"Y": .7, "R": .25}.get(name, .5)
        return y, y, p, p, np.full(5, threshold)

    monkeypatch.setattr(audit, "_load", load)
    report = audit.analyze()
    json.dumps(report, allow_nan=False)
    fixed = report["dev"]["fixed_05"]
    tuned = report["dev"]["tuned"]
    for error in ("fp", "fn"):
        assert fixed["all_labels"][error]["all"] == 5
        assert fixed["MI"][error]["t"] == fixed["MI"][error]["all"] == 1
        assert tuned["MI"][error]["all"] == 0
    assert tuned["MI"]["fp"]["branches"]["Y"] == {"repairs": 1, "cost": 0}
    assert tuned["MI"]["fn"]["branches"]["Y"] == {"repairs": 0, "cost": 1}
    assert tuned["MI"]["fn"]["branches"]["R"] == {"repairs": 1, "cost": 0}
    assert tuned["MI"]["fp"]["branches"]["R"] == {"repairs": 0, "cost": 1}
