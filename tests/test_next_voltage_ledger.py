"""Exercise the N ledger using invented fold scores and deployment summaries."""

from copy import deepcopy
import csv
from io import StringIO

import numpy as np
import pytest

from scripts.next_hl import constraint_pairs as cp, metrics, voltage_ledger as ledger
from scripts.next_hl.constraint_ledger import GRID, GROUPS
from scripts.next_hl.decide import average, summarize, trigger
from scripts.next_hl.spatial_ledger import CLASSES, FOLDS, REFS
from scripts.next_hl.trajectory_pairs import _sum_counts

MODELS = REFS + ledger.NAMES


def _synthetic_fold(n):
    y = np.zeros((n, 5), bool)
    for i, cols in enumerate(((1,), (1, 2), (1, 3), (2,), (3,), (3, 4),
                              (3, 4), (4,), (2, 4), (3, 2))):
        y[i, list(cols)] = True
    y[10:, 0] = True
    p = np.where(y, .8, .2)
    k, t = p.copy(), p.copy()
    k[5, 4] = .1
    t[5:7, 4] = t[0, 1] = t[1, 2] = .1
    scores = np.stack([t, k, p, k, k, p, k, k])
    folds = {name: dict(metrics.compare(y, t, t, s, s), grid=GRID, chosen=[10, 10],
                        inner_macro_auroc=[.9 if point == [10, 10] else .8 for point in GRID],
                        scores_sha256="a"*64, probabilities_sha256="b"*64)
             for name, s in zip(MODELS, scores, strict=True)}
    groups = {}
    for key in GROUPS:
        cls, mask = metrics._groups(y)[key]
        c = CLASSES.index(cls)
        a = scores[:, mask, c]
        groups[key] = cp._fold(y[mask, c], a, a, MODELS, REFS)
    decisions = {name: {ref: {cls: cp._decide(y[:, c], scores[r, :, c], scores[j, :, c])
                              for c, cls in enumerate(CLASSES)} for r, ref in enumerate(REFS)}
                 for j, name in enumerate(MODELS)}
    return folds, groups, decisions


@pytest.fixture(scope="module")
def synthetic():
    fixtures = [_synthetic_fold(n) for n in (3415, 3414)]
    batches = [deepcopy(fixtures[int(i >= 2)]) for i in FOLDS]
    folds = {k: [dict(r[0][k], fold=i) for i, r in enumerate(batches)] for k in MODELS}
    matched = {k: [dict(macro=r["macro"]["auroc"],
                        **{c: r["classes"][c]["auroc"] for c in CLASSES},
                        **{g: r["groups"][g]["rate"] for g in GROUPS}) for r in folds[k]]
               for k in MODELS[1:]}
    grid = dict(grid=[10, 10], folds=matched,
                mean={k: {c: average(rows, c) for c in rows[0]} for k, rows in matched.items()})
    data = dict(folds=folds, summary={k: summarize(rows) for k, rows in folds.items()},
                residual_folds={k: trigger(folds["T"], k) for k in ("C", "D")}, matched_grid=grid)
    data.update(effects=ledger.effects(data), decisions={"N": ledger.gate(data)})
    pairs = dict(models=list(MODELS), references=list(REFS),
                 groups={g: cp._summary([r[1][g] for r in batches]) for g in GROUPS},
                 class_decisions=_sum_counts([r[2] for r in batches]))
    deployment = dict(phase="voltage", split="fit", cpu_threads=1, rows_per_fold=32,
                      reverse_order_bitwise_equal=True, threshold_placeholders=[.5]*5, arms={})
    for j, k in enumerate(ledger.NAMES):
        rows = [dict(outer=i, n=32, weights_sha256="c"*64, inference_bytes=2000, weights_bytes=300,
                     thresholds_bytes=50, deployment_bytes=2350, max_absolute_error=0.,
                     cpu_p95_ms=1., reused_from=None) for i in FOLDS]
        deployment["arms"][k] = dict(inference_sha256=str(j)*64, folds=rows, max_deployment_bytes=2350,
                                     max_absolute_error=0., mean_cpu_p95_ms=1.)
    replay = dict(arms=6, outer_heads=30, training_partitions_checked=15, held_out_records=17072,
                  prediction_hashes_match=True, selection_and_calibration_match=True, exact_zeros=True,
                  all_grid_max_abs_error=dict(Nzero_vs_K=1e-15, non_HYP_vs_K=0.),
                  max_abs_error=dict(mean=0., scores=0., probability=0., ridge=1e-12))
    return dict(grouped_constraint=dict(folds=deepcopy({k: folds[k] for k in REFS})),
                grouped_voltage=data, voltage_pairs=pairs, deploy_voltage=deployment, voltage_replay=replay)


@pytest.fixture
def reports(synthetic, monkeypatch):
    data = deepcopy(synthetic)
    monkeypatch.setattr(ledger, "_read", data.__getitem__)
    return data


def test_candidate_deletions_and_control_evidence(reports):
    text = ledger.build()
    assert text == ledger.build() and "\r" not in text
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == ledger.NAMES
    assert all(r["phase"] == "voltage" for r in rows)
    assert [r["role"] for r in rows] == ["candidate", "control", "control", "pruned", "pruned", "control"]
    assert [r["gate"] for r in rows] == ["advance", *(["not_eligible"]*5)]
    assert float(rows[0]["delta_vs_K"]) > 0. and float(rows[-1]["delta_vs_K"]) == 0.
    assert int(rows[0]["hyp_no_sttc_fn_delta_vs_K"]) == -5
    assert rows[0]["hyp_no_sttc_threshold_relief"] == "True"
    assert float(rows[0]["hyp_cd_retained_K_fraction"]) == 1.
    assert float(rows[-1]["hyp_no_sttc_lost_K_over_T"]) == 0.


def test_refuse_to_overwrite_and_allow_stopped_candidate(reports, monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "PUBLIC", tmp_path)
    decision = dict(checks={"synthetic": False}, pass_fit=False)
    monkeypatch.setattr(ledger, "gate", lambda _: decision)
    reports["grouped_voltage"]["decisions"]["N"] = decision
    ledger.main()
    path = tmp_path / "voltage_lineage.csv"
    assert path.read_bytes() == ledger.build().encode()
    assert next(csv.DictReader(StringIO(ledger.build())))["gate"] == "stop"
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        ledger.main()


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_voltage", ("folds", "K", 0, "n"), 2, "references"),
    ("grouped_voltage", ("folds", "NC", 0, "chosen"), [1, 1], "selection"),
    ("grouped_voltage", ("effects", "selected", "HYP_CD"), 99., "effects"),
    ("grouped_voltage", ("decisions", "N", "pass_fit"), False, "gate"),
    ("grouped_voltage", ("matched_grid", "mean", "NS", "HYP"), .2, "grid mean"),
    ("voltage_pairs", ("groups", "HYP_no_STTC", "total", "arms", "N", "vs", "K",
                       "retained_over_T_fraction"), .1, "pair totals"),
    ("voltage_replay", ("training_partitions_checked",), 14, "all-grid"),
    ("voltage_replay", ("all_grid_max_abs_error", "non_HYP_vs_K"), 2e-10, "all-grid"),
    ("voltage_replay", ("all_grid_max_abs_error", "Nzero_vs_K"), -1., "all-grid"),
    ("voltage_replay", ("exact_zeros",), False, "replay"),
    ("deploy_voltage", ("arms", "NC", "inference_sha256"), "0"*64, "sources"),
    ("deploy_voltage", ("arms", "NS", "folds", 0, "reused_from"), "N", "timing reuse"),
])
def test_reject_changed_evidence(reports, source, path, value, match):
    row = reports[source]
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        ledger.build()


def test_zero_control_must_reproduce_the_same_threshold_errors(reports):
    # Equal marginal error counts, but a different set of wrong records.
    row = reports["voltage_pairs"]["class_decisions"]["Nzero"]["K"]["HYP"]
    row.update(wins=1, losses=1, both_wrong=row["both_wrong"]-1)
    with pytest.raises(ValueError, match="Nzero"):
        ledger.build()
