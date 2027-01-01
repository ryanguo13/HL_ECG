"""Public consistency checks from the K diagnosis to the M pruning ledger."""

import json

import pytest

from scripts.next_hl import morphology as m, morphology_ledger
from scripts.next_hl.morphology_cases import COHORTS, FOLLOW
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import FOLDS, PUBLIC
from scripts.next_hl.trajectory_pairs import _sum_counts


def test_k_independent_diagnostics_agree():
    attrib = _read("k_attribution")
    cases = _read("k_cases")
    source = _read("k_source")
    parent = _read("grouped_constraint")["folds"]
    for i in FOLDS:
        for group, result in cases["folds"][i]["comparisons"]["J"].items():
            paired = attrib["groups"][group]["folds"][i]
            assert paired["net_fixed"] == result["net"]
            for state in ("fixed", "introduced"):
                assert paired[state]["mass"] == sum(r[state] for r in result["positive_ranking"].values())
            for k in ("J", "K"):
                assert paired[k + "_loss"] == parent[k][i]["groups"][group]["loss"]
            for state in ("fixed", "introduced", "shared"):
                cell = paired[state]
                if cell["mass"]:
                    change = cell["mean_margin_change"]
                    assert change["source"] + change["rest"] == pytest.approx(change["morphology"])
                    assert sum(v for k, v in change.items() if k not in ("morphology", "total")) == pytest.approx(
                        change["total"], abs=2e-10)
        src = source["folds"][i]
        assert src["fold"] == i
        j = cases["folds"][i]["comparisons"]["J"][m.GROUP]
        for key, state in (("new_fn", "losses"), ("recovered", "wins")):
            row = src[key]
            assert j["counts"]["positive"][state] == row["n"]
            assert sum(v for k, v in row.items() if k not in ("raw_sum", "n")) == pytest.approx(
                row["raw_sum"], abs=2e-10)
    for key, state in (("new_fn", "losses"), ("recovered", "wins")):
        stats = source["hyp_without_sttc"][key]
        cohort = cases["total"]["J"][m.GROUP]["matched"]["positive"][state]
        assert cohort["n"] == stats["n"] == sum(r[key]["n"] for r in source["folds"])
        assert stats["mean"]["raw_sum"] == pytest.approx(
            cohort["case"]["new_scores"] - cohort["case"]["old_scores"], abs=1e-7)


def test_m_independent_comparisons_and_ledger():
    grouped = _read("grouped_morphology")
    pairs = _read("morphology_pairs")
    extra = _read("morphology_cases")
    assert morphology_ledger.build().encode() == (PUBLIC / "morphology_lineage.csv").read_bytes()
    assert extra["models"] == pairs["models"]
    for key in (m.GROUP, "HYP_CD"):
        large, subgroup = (table["groups"][key] for table in (extra, pairs))
        assert large["mean_rate"] == subgroup["mean_rate"]
        for i in [*FOLDS, None]:
            row, base = (g["folds"][i] if i is not None else g["total"] for g in (large, subgroup))
            for name, arm in row["arms"].items():
                other = base["arms"][name]
                for field in ("loss", "fn", "fp"):
                    assert arm[field] == other[field]
                for ref in m.REFS:
                    if ref in arm["vs"]:
                        assert arm["vs"][ref] == other["vs"][ref]
            layers = row["repairs_from_T"]
            for ref in ("K", "M"):
                own = layers[ref + "_only"]
                for k in (own, layers["shared"]):
                    assert k["repaired"] == k["kept_by_pruned"] + k["lost_by_pruned"]
                assert own["repaired"] + layers["shared"]["repaired"] == row["arms"][ref]["vs"]["T"]["fixed"]
                assert (own["kept_by_pruned"] + layers["shared"]["kept_by_pruned"]
                        == row["arms"]["Mpruned"]["vs"][ref]["retained_over_T"])
    assert extra["threshold_relief"]["M"] == grouped["effects"]["threshold_improved"]
    tracked = extra["tracked"]
    assert tracked["total"] == _sum_counts(tracked["folds"])
    for cohort, size in COHORTS.items():
        counts = tracked["total"][cohort]
        assert counts["n"] == size
        for k in FOLLOW:
            assert counts[k]["tp"] + counts[k]["fn"] == size
            assert counts["both_missed"] <= counts[k]["fn"]
            assert counts["both_detected"] <= counts[k]["tp"]
    for name in FOLLOW:
        for cls, details in extra["class_decisions"][name]["K"].items():
            for k, value in pairs["class_decisions"][name]["K"][cls].items():
                assert details[k] == value
    for key in ("morphology_cases", "k_cases", "k_source", "k_attribution"):
        public = json.dumps(_read(key))
        assert all(f'"{k}":' not in public for k in ("fit_index", "patient_id", "ecg_id", "filename"))
