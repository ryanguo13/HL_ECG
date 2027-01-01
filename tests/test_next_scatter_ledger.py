"""Public AK replay and same-phase checks without training or private records."""

from copy import deepcopy

import pytest

from scripts.next_hl import scatter_ledger as ledger


def _replay():
    folds = {"T": [dict(fold=i, n=n) for i, n in enumerate((3414, 3414, 3414, 3415, 3415))]}
    controls = dict(off_AC=0., same_AG=0., unchanged_outputs=0., duplicate_scores=1e-14,
                    duplicate_penalty=1e-12)
    errors = dict(ridge=1e-10, mean=1e-13, scores=0., probability=0.)
    partitions = [dict(held=list(held), train=sum(r["n"] for r in folds["T"] if r["fold"] not in held),
                       missing_i=18, missing=26, controls=controls.copy(), max_error=errors.copy())
                  for held in ledger.PARTS]
    return dict(partitions=partitions, training_partitions_checked=15,
                max_abs_error=errors, all_grid_max_abs_error=controls), folds


@pytest.mark.parametrize("key", ["duplicate_scores", "duplicate_penalty"])
def test_duplicate_check_required_in_each_partition_and_in_summary(key):
    report, folds = _replay()
    ledger._partitions(report, folds)
    damaged = deepcopy(report)
    del damaged["partitions"][-1]["controls"][key]
    with pytest.raises(ValueError, match="controls"):
        ledger._partitions(damaged, folds)
    damaged = deepcopy(report)
    damaged["all_grid_max_abs_error"][key] = 0.
    with pytest.raises(ValueError, match="maximum"):
        ledger._partitions(damaged, folds)
    report["partitions"][0]["controls"][key] = 2e-10
    with pytest.raises(ValueError, match="tolerance"):
        ledger._partitions(report, folds)


def test_ak_same_phase_pairs_use_both_half_layers():
    joint = dict(models=["AKsame", "AK", "AKshift"], groups={"HYP": dict(
        patterns=[dict(rank2={"000": 9, "111": 1, "101": 1, "011": 3}),
                  dict(rank2={"100": 4, "010": 1, "001": 1})])})
    assert ledger._same_pairs(joint, "HYP", "AK") == (2.5, 2)
    assert ledger._same_pairs(joint, "HYP", "AKshift") == (2, 2)
    assert ledger._same_pairs(joint, "HYP", "AKsame") == (0, 0)


def test_same_phase_anchor_checks_joint_cohorts_even_with_equal_totals(monkeypatch):
    old = dict(models=["T", "K", "P", "AG", "AC"],
               tracked=dict(patterns=[dict(new_fn={"01000": 1, "01110": 1})]))
    joint = dict(models=["T", "K", "P", "AKsame", "AC", "AKoff"], groups={},
                 tracked=dict(patterns=[dict(new_fn={"010000": 1, "011100": 1})]))
    monkeypatch.setattr(ledger, "_read", lambda _: old)
    pairs = dict(groups={})
    monkeypatch.setattr(ledger.cases, "CLASSES", ())
    ledger._anchors(joint, pairs)
    joint["tracked"]["patterns"][0]["new_fn"] = {"010100": 1, "011000": 1}
    with pytest.raises(ValueError, match="J/K cohorts"):
        ledger._anchors(joint, pairs)
