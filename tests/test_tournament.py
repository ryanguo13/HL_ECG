import numpy as np
import pytest

from scripts.family_summary import Run
from scripts.tournament import advance, ensure_pairs, winner


def _report(score, size):
    return {"metrics": {"threshold_free": {"macro_auroc": score}}, "deployment_bytes": size}


def test_round_is_one_decision_with_unrounded_scores_and_ordered_ties():
    runs = {name: _report(.92, size) for name, size in zip("ZYXW", (11, 10, 10, 12))}
    assert winner(runs) == "X"
    runs["Z"] = _report(.9200000001, 11)
    assert winner(runs) == "Z"
    with pytest.raises(ValueError):
        winner({"X": runs["X"]})


@pytest.mark.parametrize("score,size,parent,expected", [
    (.92, 9, .91, "W_pruned"), (.92, 10, .91, "W"), (.919, 8, .91, "W"),
    (.92, 9, .92, "F3"), (.93, 9, .925, "W_pruned"),
])
def test_pruning_and_parent_guard(score, size, parent, expected):
    runs = {"W": _report(.92, 10), "W_pruned": _report(score, size), "F3": _report(parent, 9)}
    assert advance("F3", "W", runs) == expected


def test_pair_reverification_fails_closed(tmp_path):
    y = np.eye(5)
    runs = {k: Run({"dev_probability_sha256": k}, y, p, np.full(5, .5))
            for k, p in [("a", 1-y), ("b", y)]}
    pairs = ensure_pairs(tmp_path, runs)
    assert ensure_pairs(tmp_path, runs) == pairs
    path = tmp_path / "arena/comparisons/a_to_b.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Incorrect decision"):
        ensure_pairs(tmp_path, runs)
    assert path.read_text(encoding="utf-8") == "{}"
