"""Synthetic AC release checks and reconstruction from public grouped-fit reports only."""

import csv
from copy import deepcopy
from hashlib import sha256
from io import StringIO

import numpy as np
import pytest

from scripts.next_hl import constraint_pairs, cross_cases, cross_ledger as ledger


def _replay():
    folds = {"T": [dict(fold=i, n=100 + i) for i in ledger.FOLDS]}
    rows = []
    for i, held in enumerate(ledger.PARTS, 1):
        train = sum(r["n"] for r in folds["T"] if r["fold"] not in held)
        errors = dict(ridge=i*1e-10, mean=1e-14, scores=1e-15, probability=1e-16)
        controls = dict(off_ABoff=1e-13, unchanged_outputs=1e-14)
        rows.append(dict(held=list(held), train=train, missing=26, max_error=errors, controls=controls))
    return dict(training_partitions_checked=15, partitions=rows, max_abs_error=rows[-1]["max_error"].copy(),
                all_grid_max_abs_error=rows[-1]["controls"].copy()), folds


@pytest.mark.parametrize("change", ["training", "support", "ridge", "mean", "scores", "probability",
                                    "off_ABoff", "unchanged_outputs", "held", "maximum", "missing_control"])
def test_reject_incomplete_or_inconsistent_replay(change):
    replay, folds = _replay()
    ledger._partitions(replay, folds)
    row = replay["partitions"][-1]
    if change == "training":
        row["train"] += 1
    elif change == "support":
        row["missing"] -= 1
    elif change in row["max_error"]:
        row["max_error"][change] = 1e-7 if change == "ridge" else 2e-10
    elif change in row["controls"]:
        row["controls"][change] = 2e-10
    elif change == "held":
        row["held"].reverse()
    elif change == "maximum":
        replay["all_grid_max_abs_error"]["off_ABoff"] = 0.
    else:
        del row["controls"]["unchanged_outputs"]
    with pytest.raises(ValueError):
        ledger._partitions(replay, folds)


@pytest.mark.parametrize("change", ["digest", "width", "size", "threshold", "probability"])
def test_arm_specific_inference_source_and_size(monkeypatch, change):
    monkeypatch.setattr(ledger.design, "source", lambda k: k.encode())
    thresholds = len(ledger._npy(np.full(5, .5, dtype="<f8")))
    arms = {k: dict(inference_sha256=sha256(k.encode()).hexdigest(),
                    folds=[dict(inference_bytes=len(k), thresholds_bytes=thresholds, max_absolute_error=0.)])
            for k in ledger.NAMES}
    ledger._sources(dict(arms=arms))
    row = arms["ACcross"]["folds"][0]
    if change == "digest":
        arms["ACcross"]["inference_sha256"] = arms["ACdiag"]["inference_sha256"]
    elif change == "width":
        monkeypatch.setattr(ledger.design, "width", lambda name: 960)
    elif change == "size":
        row["inference_bytes"] += 1
    elif change == "threshold":
        row["thresholds_bytes"] -= 1
    else:
        row["max_absolute_error"] = 2e-10
    with pytest.raises(ValueError):
        ledger._sources(dict(arms=arms))


@pytest.mark.parametrize("field", ["rank2", "fn", "fp", "ties", "new_fn", "recovered_fn"])
def test_off_projection_preserves_joint_masks_even_at_equal_marginal_counts(field):
    # T and off both err once. The middle seven bits may change freely.
    hist = {"00000000000": 1, "10000000001": 1}
    part = dict(positive=2, negative=2, ties=[0]*11, rank2=dict.fromkeys(hist, 4), fn=hist, fp=hist)
    old = dict(models=list(cross_cases.codec.MODELS), groups={"MI": dict(patterns=[part])},
               tracked=dict(patterns=[dict(new_fn=hist, recovered_fn=hist)]))
    current = {"00011111110": 1, "10000000001": 1}
    row = dict(part, ties=[0]*11, rank2=dict.fromkeys(current, 4), fn=current, fp=current)
    cohort = dict(new_fn=current, recovered_fn=current)
    cases = dict(models=list(ledger.MODELS), groups={"MI": dict(patterns=[row])},
                 tracked=dict(patterns=[cohort]))
    ledger._off(cases, old)
    if field == "ties":
        row[field][-1] = 2
    else:
        target = cohort if field in cohort else row
        target[field] = dict.fromkeys(("00011111111", "10000000000"), 4 if field == "rank2" else 1)
    with pytest.raises(ValueError, match="ACoff"):
        ledger._off(cases, old)


def test_independent_k_counts_include_half_ties_and_class_intersections(monkeypatch):
    truth = np.array([True, True, False, False])
    values = np.array([[0., .5, .5, 1.], [0., 1., .5, .5], [1., .5, 0., .5]])
    scores = values[np.arange(len(ledger.MODELS)) % 3]
    part = cross_cases._partition(truth, scores, scores)
    panel = cross_cases._summary([part]*5)
    groups = {key: panel for key in (*cross_cases.CLASSES, "MI_only")}
    cases = dict(models=list(ledger.MODELS), groups=groups, tracked=dict(patterns=[]))
    old = dict(cases, models=list(cross_cases.codec.MODELS))
    monkeypatch.setattr(ledger, "_read", {"direction_cases": old}.__getitem__)
    row = constraint_pairs._fold(truth, scores, scores, ledger.MODELS, ("T", "K"))
    paired = constraint_pairs._summary([deepcopy(row) for _ in ledger.FOLDS])
    decisions = {k: {"K": {c: {f: 5*v for f, v in constraint_pairs._decide(truth, scores[1], scores[j]).items()}
                           for c in cross_cases.CLASSES}} for j, k in enumerate(ledger.MODELS)}
    pairs = dict(groups={"MI_only": paired}, class_decisions=decisions)
    assert "shared" not in paired["folds"][0]["arms"]["AC"]["vs"]["K"]
    ledger._anchors(cases, pairs)
    target = paired["folds"][0]["arms"]["AC"]["vs"]["K"]
    target["fixed"] += .5
    with pytest.raises(ValueError, match="K comparison"):
        ledger._anchors(cases, pairs)
    target["fixed"] -= .5
    # Totals against each arm stay fixed, while the claimed intersection changes.
    d = decisions["AC"]["K"]["MI"]
    assert d["both_wrong"] > 0
    d.update(wins=d["wins"]+1, losses=d["losses"]+1, both_wrong=d["both_wrong"]-1)
    with pytest.raises(ValueError, match="K class"):
        ledger._anchors(cases, pairs)


def test_rebuild_public_cross_release():
    text = ledger.build()
    assert (ledger.PUBLIC / "cross_lineage.csv").read_bytes() == text.encode("utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == ledger.NAMES
    assert [int(r["cross_columns"]) for r in rows] == [960]*5 + [384, 576, 0]
    assert [int(r["total_columns"]) for r in rows] == [4310]*5 + [3734, 3926, 3350]
    assert tuple(r["arm"] for r in rows if r["role"] == "pruned") == ledger.PRUNED
    assert tuple(r["arm"] for r in rows if r["mechanism_control"] == "True") == ledger.CONTROLS
    assert tuple(r["arm"] for r in rows if r["mi_only_control"] == "True") == ledger.ONLY_CONTROLS
    data, cases = ledger._read("grouped_cross"), ledger._read("cross_cases")
    decision = data["decisions"]["AC"]
    assert decision["pass_fit"] == all(decision["checks"].values())
    assert rows[0]["gate"] == ("advance" if decision["pass_fit"] else "stop")
    assert all(r["gate"] == "not_eligible" for r in rows[1:])
    assert "fit_index" not in str(cases) and "AB" not in str(cases)
    for key, pairs in (("MI_norm", 6336134), (ledger.HYP_NEG, 598154), (ledger.OTHER_REST, 1700826)):
        assert cases["groups"][key]["total"]["pairs"] == pairs
    for panel in cases["groups"].values():
        total = panel["total"]
        transitions = total["off_to_ac"]
        reverse = total["arms"]["ACoff"]["vs"]["AC"]
        assert transitions["fixed"]["AC"]["correct"] == reverse["introduced"]
        assert transitions["introduced"]["AC"]["wrong"] == reverse["fixed"]
        for k in ledger.NAMES:
            assert sum(v[k]["wrong"] for v in transitions.values()) == total["arms"][k]["loss"]
            assert sum(sum(v[k].values()) for v in transitions.values()) == total["pairs"]
    tracked = cases["tracked"]["total"]
    assert (tracked["new_fn"]["n"], tracked["recovered_fn"]["n"]) == (43, 11)
    for r in rows:
        name = r["arm"]
        vs = cases["groups"]["MI"]["total"]["arms"][name]["vs"]
        for base in ("P", "AC"):
            for field in ("fixed", "introduced"):
                cell = r[f"mi_{field}_vs_{base}"]
                if name == base:
                    assert cell == ""
                else:
                    assert float(cell) == vs[base][field]
        if name != "AC":
            assert float(r["mi_retained_AC_over_P"]) == vs["AC"]["retained_over_P"]
        assert int(r["hyp_recovered_JK_new_fn"]) == tracked["new_fn"][name]["tp"]
        assert int(r["hyp_relapsed_JK_recovered_fn"]) == tracked["recovered_fn"][name]["fn"]
        assert r["matched_10_10_mi_auroc"] == f"{data['matched_grid']['mean'][name]['MI']:.10f}"


def test_public_direct_checks_match_locked_held_out_support():
    from scripts.next_hl.cross_verify import validate

    direct, old = ledger._read("cross_verify"), ledger._read("direction_verify")
    assert validate(direct["folds"]) == direct["summary"]
    folds = ledger._read("grouped_cross")["folds"]["T"]
    for row, prior, ref in zip(direct["folds"], old["folds"], folds, strict=True):
        assert all(row[k] == prior[k] for k in ("outer", "direct", "support", "missing"))
        assert row["outer"] == ref["fold"]
        assert row["support"] + row["missing"] == ref["n"]
        assert row["errors"]["ACoff"] == 0
