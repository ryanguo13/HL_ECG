"""AJ audit of the released artifacts, without fit files or waveform access."""

import csv
from io import StringIO

import numpy as np
import pytest

from scripts.next_hl import steady_ledger as ledger
from scripts.next_hl.steady import NAMES, gate
from scripts.next_hl.split import PUBLIC


def test_release_and_single_candidate():
    text = ledger.build()
    assert (PUBLIC / "steady_lineage.csv").read_bytes() == text.encode("utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == NAMES
    assert [r["arm"] for r in rows if r["role"] == "candidate"] == ["AJ"]
    assert all(r["gate"] == "not_eligible" for r in rows[1:])
    assert [int(r["total_columns"]) for r in rows] == [4646, 4646, 4646, 4646, 4502, 4454, 4310]
    assert [r["arm"] for r in rows if r["mechanism_control"] == "True"] == ["AJturn", "AJflat", "AJsame", "AJoff"]
    assert [r["arm"] for r in rows if r["sttc_mi_control"] == "True"] == ["AJsame", "AJoff"]
    assert [r["arm"] for r in rows if r["role"] == "pruned"] == ["AJq", "AJr", "AJoff"]
    data, cases = map(ledger._read, ("grouped_steady", "steady_cases"))
    decision = gate(data, cases)
    assert data["decisions"] == {"AJ": decision}
    assert rows[0]["gate"] == ("advance" if decision["pass_fit"] else "stop")
    for row in rows:
        arm = row["arm"]
        folds = data["folds"]
        delta = [a["macro"]["auroc"] - b["macro"]["auroc"]
                 for a, b in zip(folds[arm], folds["AC"], strict=True)]
        assert float(row["delta_vs_AC"]) == pytest.approx(np.mean(delta), abs=5.1e-11)
        assert int(row["folds_up_vs_AC"]) == sum(d > 0 for d in delta)
        same = data["matched_grid"]["mean"][arm]
        assert float(row["matched_10_10_sttc_hyp_auroc"]) == pytest.approx(
            (same["STTC"] + same["HYP"])/2, abs=5.1e-11)
        for group in ("STTC", "HYP", "STTC_MI", "HYP_no_STTC"):
            comparisons = cases["groups"][group]["total"]["arms"][arm]["vs"]
            for ref in ("P", "AC", "AJ"):
                for key in ("fixed", "introduced"):
                    count = row[f"{group}_{key}_vs_{ref}"]
                    if ref in comparisons:
                        assert float(count) == comparisons[ref][key]
                    else:
                        assert count == "" and arm == ref
            retained = row[group + "_retained_AJ_over_AC"]
            if arm == "AJ":
                assert retained == ""
            else:
                assert float(retained) == comparisons["AJ"]["retained_over_AC"]
            fixed, added = [float(row[f"{group}_{k}_vs_AJsame"]) for k in ("fixed", "introduced")]
            arms = cases["groups"][group]["total"]["arms"]
            assert fixed-added == arms["AJsame"]["loss"]-arms[arm]["loss"]
            if arm == "AJ":
                reverse = arms["AJsame"]["vs"]["AJ"]
                assert (fixed, added) == (reverse["introduced"], reverse["fixed"])
            if arm == "AJsame":
                assert fixed == added == 0


def test_deleted_arms_and_off_agree_on_identical_pairs():
    data, joint = map(ledger._read, ("grouped_steady", "steady_cases"))
    for group in joint["groups"].values():
        for row in group["folds"]:
            arms = row["arms"]
            for name in NAMES:
                vs = arms[name]["vs"]["AC"]
                assert vs["fixed"] + vs["shared"] == arms["AC"]["loss"]
                assert vs["introduced"] + vs["shared"] == arms[name]["loss"]
                if name != "AJ":
                    removed = arms[name]["vs"]["AJ"]
                    lost = arms["AJ"]["vs"]["AC"]["fixed"] - removed["retained_over_AC"]
                    assert 0 <= lost <= removed["introduced"]
            assert not any(arms["AJoff"]["vs"]["AC"][k] for k in ("fixed", "introduced", "wins", "losses"))
    assert [r["chosen"] for r in data["folds"]["AC"]] == [r["chosen"] for r in data["folds"]["AJoff"]]


@pytest.mark.parametrize("field", ["off_AC", "same_AG", "unchanged_outputs", "ridge", "scores", "mean", "probability"])
def test_partition_rejects_corruption(field):
    replay = ledger._read("steady_replay")
    folds = ledger._read("grouped_steady")["folds"]
    row = replay["partitions"][-1]
    key = "controls" if field in row["controls"] else "max_error"
    row[key][field] = 1e-7 if field == "ridge" else 2e-10
    with pytest.raises(ValueError, match="tolerance exceeded"):
        ledger._partitions(replay, folds)


def test_missing_fold_and_control():
    replay = ledger._read("steady_replay")
    folds = ledger._read("grouped_steady")["folds"]
    del replay["partitions"][0]["controls"]["off_AC"]
    with pytest.raises(ValueError, match="training support or controls"):
        ledger._partitions(replay, folds)
    replay["partitions"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        ledger._partitions(replay, folds)


def test_projection_retains_coincident_errors():
    assert ledger._projection({"100": 5, "101": 4, "010": 1}, [0, 1]) == {"10": 9, "01": 1}


def test_changed_irel_support_is_rejected():
    replay = ledger._read("steady_replay")
    folds = ledger._read("grouped_steady")["folds"]
    replay["partitions"][2]["missing_i"] += 1
    with pytest.raises(ValueError, match="I fallback"):
        ledger._partitions(replay, folds)
