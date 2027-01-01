"""Synthetic replay checks and a private-data-free rebuild of the AB public release."""

import csv
from hashlib import sha256
from io import StringIO

import numpy as np
import pytest

from scripts.next_hl import direction_ledger as ledger


def _replay():
    folds = {"T": [dict(fold=i, n=100 + i) for i in ledger.FOLDS]}
    rows = []
    for i, held in enumerate(ledger.PARTS, 1):
        train = sum(r["n"] for r in folds["T"] if r["fold"] not in held)
        errors = dict(ridge=i*1e-10, mean=1e-14, scores=1e-15, probability=1e-16)
        controls = dict(off_AAmi0=1e-13, unchanged_outputs=1e-14)
        rows.append(dict(held=list(held), train=train, missing=26, max_error=errors, controls=controls))
    return dict(training_partitions_checked=15, partitions=rows, max_abs_error=rows[-1]["max_error"].copy(),
                all_grid_max_abs_error=rows[-1]["controls"].copy()), folds


@pytest.mark.parametrize("change", ["training", "support", "ridge", "mean", "off", "other", "held", "maximum"])
def test_reject_incomplete_or_inconsistent_replay(change):
    replay, folds = _replay()
    ledger._partitions(replay, folds)
    row = replay["partitions"][-1]
    if change == "training":
        row["train"] += 1
    elif change == "support":
        row["missing"] -= 1
    elif change == "ridge":
        row["max_error"]["ridge"] = 1e-7
    elif change == "mean":
        row["max_error"]["mean"] = 2e-10
    elif change == "off":
        row["controls"]["off_AAmi0"] = 2e-10
    elif change == "other":
        del row["controls"]["unchanged_outputs"]
    elif change == "held":
        row["held"].reverse()
    else:
        replay["all_grid_max_abs_error"]["off_AAmi0"] = 0.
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
    row = arms["ABs"]["folds"][0]
    if change == "digest":
        arms["ABs"]["inference_sha256"] = arms["ABq"]["inference_sha256"]
    elif change == "width":
        monkeypatch.setattr(ledger.design, "width", lambda name: 408)
    elif change == "size":
        row["inference_bytes"] += 1
    elif change == "threshold":
        row["thresholds_bytes"] -= 1
    else:
        row["max_absolute_error"] = 2e-10
    with pytest.raises(ValueError):
        ledger._sources(dict(arms=arms))


def test_rebuild_public_direction_release():
    text = ledger.build()
    assert (ledger.PUBLIC / "direction_lineage.csv").read_bytes() == text.encode("utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == ledger.NAMES
    assert [int(r["direction_columns"]) for r in rows] == [408]*5 + [24, 384, 0]
    assert [int(r["total_columns"]) for r in rows] == [3758]*5 + [3374, 3734, 3350]
    assert tuple(r["arm"] for r in rows if r["role"] == "pruned") == ledger.PRUNED
    assert tuple(r["arm"] for r in rows if r["mechanism_control"] == "True") == ledger.CONTROLS
    data = ledger._read("grouped_direction")
    cases = ledger._read("direction_cases")
    decision = data["decisions"]["AB"]
    assert decision["pass_fit"] == all(decision["checks"].values())
    assert rows[0]["gate"] == ("advance" if decision["pass_fit"] else "stop")
    assert all(r["gate"] == "not_eligible" for r in rows[1:])
    assert "fit_index" not in str(cases)
    assert cases["groups"]["MI_norm"]["total"]["pairs"] == 6336134
    assert cases["groups"][ledger.HYP_NEG]["total"]["pairs"] == 598154
    assert cases["groups"][ledger.OTHER_REST]["total"]["pairs"] == 1700826
    for panel in cases["groups"].values():
        total = panel["total"]
        cross = total["off_to_ab"]
        reverse = total["arms"]["ABoff"]["vs"]["AB"]
        assert cross["fixed"]["AB"]["correct"] == reverse["introduced"]
        assert cross["introduced"]["AB"]["wrong"] == reverse["fixed"]
        for k in ledger.NAMES:
            assert sum(v[k]["wrong"] for v in cross.values()) == total["arms"][k]["loss"]
            assert sum(sum(v[k].values()) for v in cross.values()) == total["pairs"]
    for r in rows:
        name = r["arm"]
        vs = cases["groups"]["MI"]["total"]["arms"][name]["vs"]
        assert float(r["mi_fixed_vs_P"]) == vs["P"]["fixed"]
        if name != "AB":
            assert float(r["mi_retained_AB_over_P"]) == vs["AB"]["retained_over_P"]
        assert int(r["hyp_recovered_JK_new_fn"]) == cases["tracked"]["total"]["new_fn"][name]["tp"]


def test_direction_report_and_direct_checks():
    from scripts.next_hl.direction_verify import validate

    direct = ledger._read("direction_verify")
    assert validate(direct["folds"]) == direct["summary"]
    data, _, cases, _, _ = map(ledger._read, ledger.REPORTS)
    report = (ledger.PUBLIC / "direction_research.md").read_text(encoding="utf-8")
    lines = [line.split("|")[1:-1] for line in report.splitlines()
             if line.startswith("| ") and not line.startswith("| ---")]
    names = (*ledger.REFS, *ledger.NAMES)
    for name, cells in zip(names, lines[1:1+len(names)], strict=True):
        assert cells[0].strip().split("，")[0] == name
        mi = np.mean([r["classes"]["MI"]["auroc"] for r in data["folds"][name]])
        percentages = [f"{cases['groups'][g]['mean_rate'][name]:.5%}" for g in
                       ("MI_only", "MI_norm", "MI_only_HYP_neg")]
        assert [v.strip() for v in cells[1:]] == [
            f"{data['summary'][name]['auroc']:.8f}", f"{mi:.8f}", *percentages]
    for key, cells in zip(("MI", "MI_norm", "MI_only", "MI_only_HYP_neg", "MI_other_rest",
                           "STTC_MI", "HYP_no_STTC"), lines[2+len(names):], strict=True):
        arms = cases["groups"][key]["total"]["arms"]
        vs = arms["AB"]["vs"]["P"]
        observed = [int(s.replace(",", "").replace("−", "-")) for s in cells[1:]]
        assert observed == [vs["fixed"], vs["introduced"], *[
            arms[k]["loss"] - arms["AB"]["loss"] for k in ("ABs", "ABq", "ABoff")]]
