"""End-to-end I ledger checks from synthetic fold aggregates, with no file I/O."""

from copy import deepcopy
import csv
from io import StringIO

import numpy as np
import pytest

from scripts.next_hl import metrics, repolarization_ledger as ledger, repolarization_pairs as paired


@pytest.fixture(scope="module")
def evidence():
    rng = np.random.default_rng(802)
    folds = {k: [] for k in paired.MODELS}
    groups = {k: [] for k in ledger.GROUPS}
    for i in ledger.FOLDS:
        y = np.zeros((3414 + int(i < 2), 5), bool)
        y[:10, 1] = y[5:15, 2] = y[15:20, 3] = y[20:25, 4] = y[25:, 0] = True
        base, h = rng.random((2, *y.shape))
        # Iwave improves both targets. Irel ties Iwave and fails a strict contrast.
        perfect = .1 + .8 * y
        predictions = (base, h, base, perfect, base, perfect, base)
        for name, p in zip(paired.MODELS, predictions, strict=True):
            folds[name].append(dict(fold=i, scores_sha256="a"*64, probabilities_sha256="b"*64,
                                    grid=ledger.GRID, chosen=[1, 1], inner_macro_auroc=[.8] + [.7]*5,
                                    **metrics.compare(y, base, base, p, p)))
        for group, rows in groups.items():
            label, mask = metrics._groups(y)[group]
            col = metrics.SUPERCLASS_NAMES.index(label)
            scores = np.stack([p[mask, col] for p in predictions])
            rows.append(paired._fold(y[mask, col], scores, scores))
    folds["G"] = deepcopy(folds["C"])
    for name in ("C", "Hloop", *ledger.OUTPUTS[:4]):
        folds[name + "_joint"] = deepcopy(folds[name])
    summary = {k: ledger.summarize(rows) for k, rows in folds.items()}
    grouped = dict(folds=folds, summary=summary,
                   decisions={k: ledger.gate(summary, k) for k in ledger.CONTROLS},
                   residual_folds={k: ledger.trigger(folds["T"], k) for k in ("C", "D")},
                   contrasts={k+s: ledger.contrasts(summary, k, s)
                              for k in ledger.CONTROLS for s in ("", "_joint")})
    replay = dict(arms=8, outer_heads=40, held_out_records=len(y)*5+2, prediction_hashes_match=True,
                  selection_and_calibration_match=True,
                  max_abs_error=dict(ridge=1e-9, pair=0., mean=0., scores=1e-14, probability=1e-14))
    deploy = dict(phase="repolarization", split="fit", cpu_threads=1, rows_per_fold=32,
                  reverse_order_bitwise_equal=True, threshold_placeholders=[.5]*5, arms={})
    for name in ledger.OUTPUTS:
        reused = name.removesuffix("_joint") if name.endswith("_joint") else None
        records = [dict(outer=i, n=32, weights_sha256="d"*64, inference_bytes=100, weights_bytes=200,
                        thresholds_bytes=10, deployment_bytes=310, max_absolute_error=0.,
                        cpu_p95_ms=1.+i, reused_from=reused) for i in ledger.FOLDS]
        deploy["arms"][name] = dict(folds=records, max_deployment_bytes=310, inference_sha256="c"*64,
                                     mean_cpu_p95_ms=3., max_absolute_error=0.)
    return dict(grouped_repolarization=grouped, grouped_trajectory={"folds": deepcopy(folds)},
                repolarization_pairs=dict(models=list(paired.MODELS),
                                          groups={k: paired._summary(v) for k, v in groups.items()}),
                deploy_repolarization=deploy, repolarization_replay=replay)


def test_two_targets_strict_controls_and_unmeasured_intersections(evidence, monkeypatch):
    monkeypatch.setattr(ledger, "_read", evidence.__getitem__)
    rows = list(csv.DictReader(StringIO(ledger.build())))
    assert [r["arm"] for r in rows] == list(ledger.OUTPUTS)
    assert [r["role"] for r in rows] == ["candidate", "control"] * 2 + ["equal_penalty"] * 4
    assert [r["gate"] for r in rows] == ["advance", "", "stop", ""] + [""] * 4
    for row in rows:
        joint = row["arm"].endswith("_joint")
        assert row["hloop_reference"] == ("Hloop_joint" if joint else "Hloop")
        assert row["max_bytes"] == "310" and float(row["mean_fold_cpu_p95_ms"]) == 3.
        for group in ("mi_only", "sttc_mi"):
            assert bool(row[group + "_fixed_vs_T"])
            assert bool(row[group + "_fixed_vs_Hloop"]) == (not joint)
    for group in ("mi_only", "sttc_mi"):
        assert float(rows[0][group + "_rate"]) == 0.
        assert float(rows[0][group + "_delta_vs_Hloop"]) < 0.
        assert float(rows[0][group + "_retained_Hloop_fraction"]) == 1.
        assert float(rows[0][group + "_repaired_Hloop_new_fraction"]) == 1.


@pytest.mark.parametrize("source,path,value,match", [
    ("grouped_trajectory", ("folds", "Hloop", 0, "n"), 1, "Baseline"),
    ("grouped_repolarization", ("folds", "Irel_joint", 1, "chosen"), [1, 10], "selection"),
    ("grouped_repolarization", ("decisions", "Irel", "pass_fit"), True, "gate"),
    ("grouped_repolarization", ("contrasts", "Iwave_joint", "Isort_joint", "sttc"), 0., "contrasts"),
    ("repolarization_pairs", ("groups", "STTC_MI", "total", "arms", "Irel", "retained_hloop"), 99, "totals"),
    ("repolarization_pairs", ("groups", "MI_only", "folds", 2, "arms", "Iamp", "fp"), 50, "decision"),
    ("repolarization_replay", ("prediction_hashes_match",), False, "replay"),
    ("deploy_repolarization", ("arms", "Iamp", "folds", 3, "weights_bytes"), 1, "deployed fold"),
    ("deploy_repolarization", ("arms", "Iwave_joint", "folds", 1, "reused_from"), "Irel", "timing reuse"),
])
def test_rejects_changed_evidence(evidence, monkeypatch, source, path, value, match):
    data = deepcopy(evidence[source])
    current = data
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value
    monkeypatch.setattr(ledger, "_read", lambda name: data if name == source else evidence[name])
    with pytest.raises(ValueError, match=match):
        ledger.build()
