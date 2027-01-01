"""Regression checks over published aggregates only."""

import csv
from io import StringIO
from statistics import mean

import pytest

from scripts.next_hl import order_ledger as ledger


def test_public_rows_and_independent_gate():
    text = ledger.build()
    assert text == (ledger.PUBLIC / "order_lineage.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert [r["arm"] for r in rows] == [
        "G", "Gshift", "Gcount", "G_joint", "Gshift_joint", "Gcount_joint"]
    assert [r["role"] for r in rows] == ["candidate", "control", "control"] + ["equal_penalty"] * 3
    assert [r["gate"] for r in rows] == ["stop", "", "", "", "", ""]
    data = ledger._read("grouped_order")
    folds = data["folds"]
    g = folds["G"]
    assert 0 < mean(r["macro"]["delta_auroc"] for r in g) < .001
    assert all(r["macro"]["delta_auroc"] > 0 for r in g)
    assert min(mean(r["classes"][k]["delta_auroc"] for r in g) for k in g[0]["classes"]) >= -.002
    assert mean(r["macro"]["auroc"] for r in g) > mean(r["macro"]["auroc"] for r in folds["C"])
    for k in ("T", "C", "Gshift", "Gcount"):
        mi_gain = mean(r["classes"]["MI"]["auroc"] for r in g) - mean(
            r["classes"]["MI"]["auroc"] for r in folds[k])
        assert (mi_gain < 0) == (k == "Gshift") and mi_gain != 0
        assert mean(r["groups"]["MI_only"]["rate"] for r in g) < mean(
            r["groups"]["MI_only"]["rate"] for r in folds[k])
    decision = data["decisions"]["G"]
    assert not decision["pass_fit"]
    assert {key for key, v in decision["checks"].items() if not v} == {"macro", "mi_vs_Gshift"}


def test_published_control_references_and_fold_aggregation():
    rows = csv.DictReader(StringIO((ledger.PUBLIC / "order_lineage.csv").read_text(encoding="utf-8")))
    folds = ledger._read("grouped_order")["folds"]
    for row in rows:
        name = row["arm"]
        ref = "C_joint" if name.endswith("_joint") else "C"
        assert row["c_reference"] == ref
        paired = list(zip(folds[name], folds[ref], strict=True))
        assert float(row["delta_vs_C"]) == pytest.approx(
            mean(r["macro"]["auroc"] - c["macro"]["auroc"] for r, c in paired), abs=5.1e-11)
        assert float(row["mi_delta_vs_C"]) == pytest.approx(
            mean(r["classes"]["MI"]["auroc"] - c["classes"]["MI"]["auroc"] for r, c in paired),
            abs=5.1e-11)
        assert float(row["mi_only_fixed_vs_C"]) - float(row["mi_only_introduced_vs_C"]) == sum(
            c["groups"]["MI_only"]["loss"] - r["groups"]["MI_only"]["loss"] for r, c in paired)
        assert int(row["wins"]) - int(row["losses"]) == 9092 - int(row["fp"]) - int(row["fn"])


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_order", ("folds", "C_joint", 1, "n"), 1, "references"),
    ("grouped_order", ("folds", "G_joint", 1, "chosen"), [10., 10.], "selection"),
    ("grouped_order", ("decisions", "G", "pass_fit"), True, "gate"),
    ("order_pairs", ("primary", "folds", 0, "arms", "G", "fixed_vs_c"), -1, "MI pair"),
    ("order_pairs", ("joint", "total", "arms", "G_joint", "retained_c_fraction"), .9, "retention"),
    ("order_pairs", ("joint", "folds", 3, "g_vs_shift", "shift_only_fixed"), -1, "overlap"),
    ("order_pairs", ("primary", "total", "arms", "G", "recovered_shared_fn"), 9, "total"),
    ("order_replay", ("prediction_hashes_match",), False, "replay"),
    ("order_replay", ("max_abs_error", "probability"), 1e-6, "replay"),
    ("deploy_order", ("arms", "G", "folds", 0, "weights_bytes"), 1, "deployed fold"),
    ("deploy_order", ("arms", "Gcount_joint", "folds", 2, "reused_from"), "G", "timing reuse"),
    ("deploy_order", ("arms", "Gshift", "mean_cpu_p95_ms"), 0, "Deployment summary"),
])
def test_rejects_changed_public_evidence(monkeypatch, source, path, value, match):
    read = ledger._read
    data = read(source)
    current = data
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value
    monkeypatch.setattr(ledger, "_read", lambda name: data if name == source else read(name))
    with pytest.raises(ValueError, match=match):
        ledger.build()
