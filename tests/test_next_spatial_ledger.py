"""Synthetic L records derived only from the public K and deletion fit aggregates."""

from copy import deepcopy
import csv
from io import StringIO

import pytest

from scripts.next_hl import spatial_ledger as ledger


@pytest.fixture(scope="module")
def evidence():
    old = ledger._read("grouped_constraint")["folds"]
    deleted = ledger._read("grouped_constraint_pruned")["folds"]["Kpruned"]
    source = ledger._read("constraint_pruned_pairs")
    aliases = dict(T="T", K="K", Lwave="Kpruned", Lprod="K", Lboth="Kpruned", Lfar="K")
    folds = {name: deepcopy(deleted if src == "Kpruned" else old[src]) for name, src in aliases.items()}
    folds["Kpruned"] = deepcopy(deleted)
    # Equal inner scores must choose larger lambda, then larger multiplier.
    folds["Lwave"][0].update(inner_macro_auroc=[.8]*6, chosen=[100, 10])
    grouped = dict(folds=folds, summary={k: ledger.summarize(v) for k, v in folds.items()},
                   extra="ignored")
    pairs = dict(models=list(aliases), references=["T", "K"], groups={}, class_decisions={})
    for name, src in aliases.items():
        pairs["class_decisions"][name] = {k: deepcopy(source["class_decisions"][src][k]) for k in ledger.REFS}
    for key, group in source["groups"].items():
        result = deepcopy(group)
        for r in [*result["folds"], result["total"]]:
            r["arms"] = {name: deepcopy(r["arms"][src]) for name, src in aliases.items()}
            for arm in r["arms"].values():
                arm["vs"] = {k: arm["vs"][k] for k in ledger.REFS}
                for k in ("retained_over_Hloop", "retained_over_Hloop_fraction"):
                    arm["vs"]["K"].pop(k)
        result["mean_rate"] = {k: group["mean_rate"][v] for k, v in aliases.items()}
        pairs["groups"][key] = result
    deploy = dict(phase="spatial", split="fit", cpu_threads=1, rows_per_fold=32,
                  reverse_order_bitwise_equal=True, threshold_placeholders=[.5]*5, arms={})
    for name, digit in zip(ledger.NAMES, "abcd", strict=True):
        rows = [dict(outer=i, n=32, weights_sha256="9"*64, inference_bytes=100, weights_bytes=200,
                     thresholds_bytes=10, deployment_bytes=310, max_absolute_error=0.,
                     cpu_p95_ms=1.+i, reused_from=None) for i in ledger.FOLDS]
        deploy["arms"][name] = dict(folds=rows, max_deployment_bytes=310, inference_sha256=digit*64,
                                    mean_cpu_p95_ms=3., max_absolute_error=0.)
    replay = dict(arms=4, outer_heads=20, held_out_records=17072, prediction_hashes_match=True,
                  selection_and_calibration_match=True, exact_zeros=True,
                  max_abs_error=dict(ridge=1e-9, mean=0., scores=1e-14, probability=1e-14))
    return dict(grouped_spatial=grouped, spatial_pairs=pairs, deploy_spatial=deploy, spatial_replay=replay,
                grouped_constraint={"folds": old}, grouped_constraint_pruned={"folds": {"Kpruned": deleted}})


def test_four_ineligible_arms_with_direct_k_changes(evidence, monkeypatch):
    monkeypatch.setattr(ledger, "_read", evidence.__getitem__)
    text = ledger.build()
    assert text == ledger.build() and "\r" not in text
    rows = list(csv.DictReader(StringIO(text)))
    assert [r["arm"] for r in rows] == ["Lwave", "Lprod", "Lboth", "Lfar"]
    assert rows[0]["lambda_multiplier_by_fold"].startswith("100x10|")
    for r in rows:
        assert r["role"] == "attribution_only" and r["gate"] == "not_eligible"
        assert int(r["max_bytes"]) == 310 and float(r["mean_fold_cpu_p95_ms"]) == 3.
        name = r["arm"]
        scores = evidence["grouped_spatial"]["summary"]
        for ref in ("K", "T", "Kpruned"):
            expected = scores[name]["auroc"] - scores[ref]["auroc"]
            assert float(r["delta_vs_" + ref]) == pytest.approx(expected, abs=1e-10)
        for key in ledger.TARGETS:
            d = evidence["spatial_pairs"]["groups"][key]["total"]["arms"][name]["vs"]["K"]
            for field in ("fixed", "introduced", *ledger.DECISIONS):
                assert float(r[key.lower() + "_" + field + "_vs_K"]) == d[field]
            assert float(r[key.lower() + "_retained_K_fraction"]) == pytest.approx(d["retained_over_T_fraction"])
        assert int(r["losses_vs_K"]) + int(r["both_wrong_vs_K"]) == int(r["fp"]) + int(r["fn"])
    assert int(rows[1]["losses_vs_K"]) == int(rows[1]["wins_vs_K"]) == 0


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_spatial", ("folds", "Kpruned", 0, "n"), 1, "references"),
    ("grouped_spatial", ("folds", "Lwave", 0, "chosen"), [100, 1], "selection"),
    ("grouped_spatial", ("folds", "Lfar", 2, "scores_sha256"), "g"*64, "digest"),
    ("grouped_spatial", ("folds", "Lprod", 2, "macro", "auprc"), 0., "macro"),
    ("grouped_spatial", ("summary", "Lprod", "delta"), 0., "summary"),
    ("spatial_pairs", ("groups", "MI_only", "folds", 0, "outer"), 1, "pair order"),
    ("spatial_pairs", ("groups", "MI_only", "folds", 1, "arms", "Lboth", "loss"), 0., "Pair counts"),
    ("spatial_pairs", ("groups", "STTC_MI", "folds", 1, "arms", "Lprod", "vs", "K", "retained_over_T"),
     0., "retention"),
    ("spatial_pairs", ("groups", "MI_only", "total", "arms", "Lwave", "vs", "K", "retained_over_T_fraction"),
     .01, "pair totals"),
    ("spatial_pairs", ("class_decisions", "Lfar", "K", "MI", "wins"), 88, "threshold"),
    ("deploy_spatial", ("arms", "Lboth", "inference_sha256"), "a"*64, "sources"),
    ("deploy_spatial", ("arms", "Lprod", "folds", 2, "reused_from"), "K", "timing reuse"),
    ("spatial_replay", ("outer_heads",), 19, "replay"),
    ("spatial_replay", ("max_abs_error", "ridge"), 1e-6, "replay"),
])
def test_reject_wrong_evidence(evidence, monkeypatch, source, path, value, match):
    changed = deepcopy(evidence[source])
    part = changed
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = value
    monkeypatch.setattr(ledger, "_read", lambda k: changed if k == source else evidence[k])
    with pytest.raises(ValueError, match=match):
        ledger.build()
