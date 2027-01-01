import numpy as np
import pytest

from scripts.family_summary import Run
from scripts.build_round import ROUND_ONE, ROUND_TWO, sources
from scripts.tournament import advance, ensure_pairs, winner
from scripts import round_summary
from harness.metrics import evaluate_multilabel_predictions


def _report(score, size):
    return {"metrics": {"threshold_free": {"macro_auroc": score}}, "deployment_bytes": size}


@pytest.mark.parametrize("branch", ROUND_ONE + ROUND_TWO)
def test_block_control_keeps_the_inference_path(branch):
    source, training = sources(branch, block=True)
    assert source == sources(branch)[0]
    split = 583 if branch in ROUND_ONE else 1351
    assert f"d[{split}:] *= ratio".encode() in training
    with pytest.raises(ValueError):
        sources(branch, prune=True, block=True)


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


def test_report_links_all_checks_and_never_overwrites(tmp_path, monkeypatch):
    y = np.eye(5)
    t = np.full(5, .5)
    def fake_run(root, name):
        p = 1-y if name == "F3" else y
        data = {
            "metrics": evaluate_multilabel_predictions(y, p, t),
            "fit_loo": {"macro_auroc": .98}, "dev_probability_sha256": name,
            "deployment_bytes": 10 if name == "W_pruned" else 11,
            "inference_bytes": 4, "thresholds_bytes": 2, "weights_bytes": 5,
            "cpu_p95_ms": 1.5,
        }
        return Run(data, y, p, t)
    monkeypatch.setattr(round_summary, "checked_run", fake_run)
    path = round_summary.summary(1, root=tmp_path)
    body = path.read_text(encoding="utf-8")
    assert "**W_pruned**" in body and body.count("../comparisons/") == 15
    assert round_summary.summary(1, root=tmp_path) == path
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Existing summary"):
        round_summary.summary(1, root=tmp_path)
