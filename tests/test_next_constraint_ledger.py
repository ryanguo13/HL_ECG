"""Exercise the J/K ledger with synthetic arms built from public fit aggregates."""

from copy import deepcopy
import csv
from io import StringIO

import pytest

from scripts.next_hl import constraint_ledger as ledger


@pytest.fixture(scope="module")
def evidence():
    # No private model, waveform, or new fit required. Reuse the archived public
    # I rows to supply realistic group supports, tie rules and fold choices.
    old = ledger._read("grouped_repolarization")["folds"]
    folds = {k: deepcopy(old[k]) for k in ledger.REFS}
    deploy = dict(phase="constraint", split="fit", cpu_threads=1, rows_per_fold=32,
                  reverse_order_bitwise_equal=True, threshold_placeholders=[.5]*5, arms={})
    for name in ledger.OUTPUTS:
        primary = name.removesuffix("_joint")
        source = {"Jall": "Irel", "Jnone": "Hloop", "K": "Isort"}.get(primary, "Iwave")
        folds[name] = deepcopy(old[source + name[len(primary):]])
        rows = []
        for i in ledger.FOLDS:
            reuse = primary if name != primary and folds[name][i] == folds[primary][i] else None
            rows.append(dict(outer=i, n=32, weights_sha256="d"*64, inference_bytes=100, weights_bytes=200,
                             thresholds_bytes=10, deployment_bytes=310, max_absolute_error=0.,
                             cpu_p95_ms=1.+i, reused_from=reuse))
        deploy["arms"][name] = dict(folds=rows, max_deployment_bytes=310, inference_sha256="c"*64,
                                    mean_cpu_p95_ms=3., max_absolute_error=0.)
    matched = dict(grid=[10, 10], folds={}, mean={})
    for name in ledger.NAMES:
        records = []
        for row in folds[name]:
            item = {"macro": row["macro"]["auroc"]}
            item.update({k: row["classes"][k]["auroc"] for k in ledger.SUPERCLASS_NAMES})
            item.update({k: row["groups"][k]["rate"] for k in ledger.GROUPS})
            records.append(item)
        matched["folds"][name] = records
        matched["mean"][name] = {k: ledger.average(records, k) for k in records[0]}
    summary = {k: ledger.summarize(rows) for k, rows in folds.items()}
    grouped = dict(folds=folds, summary=summary, matched_grid=matched,
                   decisions={k: ledger.gate(summary, k) for k in ledger.CANDIDATES},
                   residual_folds={k: ledger.trigger(folds["T"], k) for k in ("C", "D")})
    replay = dict(arms=18, outer_heads=90, held_out_records=17072, prediction_hashes_match=True,
                  selection_and_calibration_match=True, exact_zeros=True,
                  max_abs_error=dict(ridge=1e-9, mean=0., scores=1e-14, probability=1e-14))
    return dict(grouped_constraint=grouped, grouped_repolarization={"folds": old},
                deploy_constraint=deploy, constraint_replay=replay)


def test_csv_has_only_registered_arms_and_only_candidates_have_gates(evidence, monkeypatch):
    monkeypatch.setattr(ledger, "_read", evidence.__getitem__)
    text = ledger.build()
    assert text == ledger.build() and "\r" not in text
    rows = list(csv.DictReader(StringIO(text)))
    assert [r["arm"] for r in rows] == list(ledger.OUTPUTS)
    assert [r["arm"] for r in rows if r["gate"]] == ["J", "K"]
    for row in rows:
        name = row["arm"]
        s = evidence["grouped_constraint"]["summary"][name]
        assert (row["role"] == "fixed_m1") == name.endswith("_joint")
        assert bool(row["matched_10_10_macro_auroc"]) == (name in ledger.NAMES)
        assert float(row["fit_group_macro_auroc"]) == pytest.approx(s["auroc"], abs=1e-10)
        assert row["max_bytes"] == "310" and float(row["mean_fold_cpu_p95_ms"]) == 3.
        for k in ledger.GROUPS:
            assert float(row[k.lower() + "_rate"]) == pytest.approx(s["groups"][k]["rate"], abs=1e-10)
            for f in ("fp", "fn"):
                assert int(row[k.lower() + "_" + f]) == s["groups"][k][f]
    assert float(rows[2]["delta_vs_Irel"]) == float(rows[3]["delta_vs_Hloop"]) == 0.


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_repolarization", ("folds", "C", 0, "n"), 1, "reference"),
    ("grouped_constraint", ("folds", "J_joint", 0, "chosen"), [10, 10], "selection"),
    ("grouped_constraint", ("folds", "Kmis", 0, "scores_sha256"), "z"*64, "digest"),
    ("grouped_constraint", ("folds", "Knone", 2, "groups", "HYP_no_STTC", "fp"), 450, "ranking"),
    ("grouped_constraint", ("folds", "K", 2, "groups", "STTC_MI", "shared"), 0, "ranking"),
    ("grouped_constraint", ("folds", "Jall", 1, "macro", "auroc"), 0., "control"),
    ("grouped_constraint", ("summary", "J", "delta"), .1, "summary"),
    ("grouped_constraint", ("decisions", "K", "pass_fit"), True, "gate"),
    ("grouped_constraint", ("matched_grid", "grid"), [10, 1], "matched grid"),
    ("grouped_constraint", ("matched_grid", "folds", "Jnone", 0, "HYP_CD"), 0., "selected cell"),
    ("grouped_constraint", ("matched_grid", "mean", "J", "macro"), 0., "grid mean"),
    ("constraint_replay", ("exact_zeros",), False, "replay"),
    ("constraint_replay", ("outer_heads",), 89, "replay"),
    ("constraint_replay", ("max_abs_error", "ridge"), 1e-6, "replay"),
    ("deploy_constraint", ("arms", "K", "inference_sha256"), "e"*64, "sources"),
    ("deploy_constraint", ("arms", "Kswap", "folds", 3, "weights_bytes"), 1, "deployed fold"),
    ("deploy_constraint", ("arms", "Kall_joint", "folds", 1, "reused_from"), "K", "timing reuse"),
])
def test_reject_changed_public_evidence(evidence, monkeypatch, source, path, value, match):
    data = deepcopy(evidence[source])
    current = data
    for k in path[:-1]:
        current = current[k]
    current[path[-1]] = value
    monkeypatch.setattr(ledger, "_read", lambda name: data if name == source else evidence[name])
    with pytest.raises(ValueError, match=match):
        ledger.build()
