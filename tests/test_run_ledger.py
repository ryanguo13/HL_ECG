import csv
import json

import numpy as np
import pytest

from scripts.compare_runs import compare, write_pair
from scripts.record_run import register
from scripts.replay_pairs import explain_difference


def test_raw_gap_separates_refitted_seed_from_new_measurements():
    names = ("seed", "extra1", "extra2")
    a, b = np.array([1., 4., 1.]), np.array([3., 3., 4.])
    w = np.array([2., 2., -3.])
    parts = explain_difference(names, w, a, b, 1)
    assert parts["seed_block_gap"] == -4
    assert parts["added_block_gap"] == 11
    assert parts["largest_added_terms"][0]["feature"] == "extra2"
    assert parts["seed_block_gap"] + parts["added_block_gap"] == a @ w - b @ w


def test_flip_ledger_partitions_rows_and_uses_strict_thresholds(tmp_path):
    y = np.tile([1, 0, 0, 1], (5, 1)).T
    a = np.tile([.5, .2, .6, .8], (5, 1)).T
    b = np.tile([.6, .8, .8, .8], (5, 1)).T
    result = compare(y, a, b, np.full(5, .5), np.full(5, .6))
    assert result["fixed_05"]["MI"] == dict(
        wins=[0], losses=[1], both_wrong=[2], both_correct_count=1
    )
    assert result["tuned"]["MI"]["both_wrong"] == [0, 2]
    info = {"dev_probability_sha256": "example"}
    with pytest.raises(ValueError, match="Unequal"):
        write_pair(tmp_path, "a", "b", (info, y, a, .5), (info, 1 - y, b, .5))


def test_lineage_preserves_history_and_rejects_duplicates(tmp_path):
    metrics = {"threshold_free": {"macro_auroc": .73, "macro_auprc": .61},
               "at_0_5": {"f1_macro": .4}, "at_val_tuned": {"f1_macro": .51}}
    report = {"metrics": metrics, "fit_loo": {"macro_auroc": .71}, "deployment_bytes": 500,
              "cpu_p95_ms": .4, "weights_sha256": "example"}
    register(tmp_path, "base", "", "P2", report)
    register(tmp_path, "slim", "base", "P2", report)
    with pytest.raises(ValueError):
        register(tmp_path, "slim", "base", "P2", report)
    with pytest.raises(ValueError):
        register(tmp_path, "new", "missing", "P2", report)
    with (tmp_path / "lineage.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert [row["name"] for row in rows] == ["base", "slim"]
    assert json.loads((tmp_path / "base" / "metrics.json").read_text()) == report
