"""Positive and negative paths through pruning. No development data."""

import numpy as np
import pytest

from scripts.next_hl import constraint_prune as prune


def test_eligibility_precedes_scores_and_cost(monkeypatch):
    data = {"summary": {"J": {"auroc": .93}, "K": {"auroc": .94}, "Kall": {"auroc": .95}}}
    dep = {"arms": {k: dict(max_deployment_bytes=n, mean_cpu_p95_ms=ms)
                    for k, n, ms in (("J", 10, 5), ("K", 20, 4))}}
    eligible = set()
    monkeypatch.setattr(prune.c, "gate", lambda _, k: {"pass_fit": k in eligible})
    with pytest.raises(ValueError, match="No candidate"):
        prune.select(data, dep)
    eligible.add("J")
    assert prune.select(data, dep) == "J"
    eligible.add("K")
    assert prune.select(data, dep) == "K"
    data["summary"]["K"]["auroc"] = .93
    assert prune.select(data, dep) == "J"
    dep["arms"]["K"]["max_deployment_bytes"] = 10
    assert prune.select(data, dep) == "K"


def test_private_changes_are_in_global_fit_order(tmp_path, monkeypatch):
    fold = np.tile(np.arange(5), 2)
    labels = np.tile([0, 1, 1, 0, 0], (10, 1))
    scores = {"K": np.tile([.5, .6, .2, 0., 0.], (2, 1)),
              "Kpruned": np.tile([.6, .5, .9, 0., 0.], (2, 1))}
    monkeypatch.setattr(prune, "PRIVATE", tmp_path)
    monkeypatch.setattr(prune.c.observe, "index", lambda: (labels, fold))
    monkeypatch.setattr(prune, "prediction", lambda name, _: (None, scores[name]))
    assert prune._changed("K", "Kpruned") == {"fixed": 10, "introduced": 20}
    with np.load(tmp_path / "constraint_prune_changes.npz") as f:
        np.testing.assert_array_equal(f["fixed_2"], [[2, 2], [7, 2]])
        np.testing.assert_array_equal(f["introduced_4"], [[4, 0], [4, 1], [9, 0], [9, 1]])


def test_pruning_a_control_is_forbidden():
    with pytest.raises(ValueError):
        prune.pairs.compare_pruned("Kall", "Kallpruned", {})
