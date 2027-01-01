"""Audit the H ledger using only public fold, deployment and pair aggregates."""

import csv
from io import StringIO
from statistics import mean

import pytest

from scripts.next_hl import trajectory_ledger as ledger


def test_trajectory_csv_fold_means_roles_and_independent_gates():
    text = ledger.build()
    assert text == (ledger.PUBLIC / "trajectory_lineage.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert [r["arm"] for r in rows] == list(ledger.OUTPUTS)
    assert [r["role"] for r in rows] == ["candidate", "control"] * 2 + ["equal_penalty"] * 4
    folds = ledger._read("grouped_trajectory")["folds"]
    controls = {"Hphase": ("T", "C", "Hsort"), "Hloop": ("T", "C", "Hphase", "Habs")}

    def metrics(name):
        return (mean(r["macro"]["auroc"] for r in folds[name]),
                mean(r["classes"]["MI"]["auroc"] for r in folds[name]),
                mean(r["groups"]["MI_only"]["rate"] for r in folds[name]))

    for row in rows:
        name = row["arm"]
        joint = name.endswith("_joint")
        assert row["c_reference"] == ("C_joint" if joint else "C")
        scores = metrics(name)
        assert float(row["mi_auroc"]) == pytest.approx(scores[1], abs=5.1e-11)
        for label, ref in (("T", "T"), ("C", row["c_reference"]), ("G", "G")):
            for field, x, y in zip(("delta", "mi_delta", "mi_only_delta"), scores, metrics(ref), strict=True):
                assert float(row[field + "_vs_" + label]) == pytest.approx(x-y, abs=5.1e-11)
            fixed, added = (row["mi_only_" + k + "_vs_" + label] for k in ("fixed", "introduced"))
            if joint and label != "T":
                assert fixed == added == ""
            else:
                assert float(fixed) - float(added) == sum(
                    r["groups"]["MI_only"]["loss"] - s["groups"]["MI_only"]["loss"]
                    for r, s in zip(folds[ref], folds[name], strict=True))
        if name in controls:
            delta = [r["macro"]["delta_auroc"] for r in folds[name]]
            floor = min(mean(r["classes"][k]["delta_auroc"] for r in folds[name])
                        for k in folds[name][0]["classes"])
            passed = (mean(delta) >= .001 and sum(v > 0 for v in delta) >= 4 and floor >= -.002
                      and all(scores[0] > m and scores[1] > mi and scores[2] < rate
                              for m, mi, rate in map(metrics, controls[name])))
            assert row["gate"] == ("advance" if passed else "stop")
        else:
            assert not row["gate"]


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_trajectory", ("folds", "G", 1, "n"), 1, "references"),
    ("grouped_trajectory", ("folds", "Habs_joint", 1, "chosen"), [1, 10], "selection"),
    ("grouped_trajectory", ("decisions", "Hloop", "pass_fit"), None, "gate"),
    ("grouped_trajectory", ("contrasts", "Hphase_joint", "C_joint", "mi"), 1, "contrasts"),
    ("trajectory_pairs", ("folds", 1, "arms", "Hphase", "fn"), 9999, "MI pair"),
    ("trajectory_pairs", ("folds", 0, "arms", "Habs", "retained_g_fraction"), 2, "retention"),
    ("trajectory_pairs", ("folds", 3, "positive_support", "without_pair", "positive"), 0, "support"),
    ("trajectory_pairs", ("total", "arms", "Hsort", "recovered_shared_fn"), 9999, "totals"),
    ("trajectory_replay", ("max_abs_error", "ridge"), 1e-5, "replay"),
    ("deploy_trajectory", ("arms", "Hsort", "folds", 2, "weights_bytes"), 1, "deployed fold"),
    ("deploy_trajectory", ("arms", "Hloop_joint", "folds", 0, "reused_from"), "Hsort", "timing reuse"),
    ("deploy_trajectory", ("arms", "Hphase", "mean_cpu_p95_ms"), 0, "deployment summary"),
])
def test_rejects_changed_trajectory_evidence(monkeypatch, source, path, value, match):
    read = ledger._read
    data = read(source)
    current = data
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value
    monkeypatch.setattr(ledger, "_read", lambda name: data if name == source else read(name))
    with pytest.raises(ValueError, match=match):
        ledger.build()
