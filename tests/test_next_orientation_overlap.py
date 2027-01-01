import pytest

from scripts.next_hl.orientation_overlap import ARMS, audit, project, _read
from scripts.next_hl.split import PUBLIC


def test_tied_reference_shares_the_same_two_halves():
    # AC and pool tied, AE strictly right, sorted strictly wrong.
    row = dict(positive=1, negative=1, rank2={"0010": 1, "1011": 1})
    cells = project(("AC", *ARMS), row)
    assert cells["010"] == [0, 1] and cells["100"] == [1, 0]
    row["negative"] = 2
    with pytest.raises(ValueError, match="incomplete"):
        project(("AC", *ARMS), row)


def test_original_patterns_and_fixed_head_sensitivity():
    report = audit(_read("grouped_orientation"), _read("orientation_cases"))
    assert {**report, "flip_order": list(ARMS)} == _read("orientation_overlap")
    for group in report["groups"].values():
        for v in group["vs"].values():
            assert sum(v["leave_fold_out"])/5 == pytest.approx(v["mean"], abs=1e-15)
    mi = report["groups"]["STTC_MI"]
    assert sum(mi["vs"]["AEsort"]["net"]) == -4
    assert sum(mi["vs"]["AEpool"]["net"]) == 4


def test_decision_tables_match_published_fold_means_and_paired_counts():
    data, cases = _read("grouped_orientation"), _read("orientation_cases")
    report = (PUBLIC / "orientation_research.md").read_text(encoding="utf-8")
    rows = [[field.strip() for field in line.strip("|").split("|")]
            for line in report.splitlines() if line.startswith("| ")]
    scores = [r[1:] for r in rows if len(r) == 6][2:]
    groups = cases["groups"]
    for k, row in zip(("AC", "AE", "AEamp", "AEsort", "AEpool", "AEsym", "AEskew"), scores, strict=True):
        auc = [sum(r["classes"][c]["auroc"] for r in data["folds"][k])/5 for c in ("STTC", "HYP")]
        rates = [groups[c]["mean_rate"][k] for c in ("STTC_MI", "HYP_no_STTC")]
        assert row == [f"{x:.8f}" for x in (data["summary"][k]["auroc"], *auc)] + [f"{x:.5%}" for x in rates]
    changes = [r[1:] for r in rows if len(r) == 8][2:]
    for group, row in zip(GROUP_ORDER, changes, strict=True):
        arms = groups[group]["total"]["arms"]
        ac = arms["AE"]["vs"]["AC"]
        assert row[:3] == [f"{ac[k]:,.0f}" for k in ("fixed", "introduced", "shared")]
        assert row[3] == f"{ac['wins']} / {ac['losses']}"
        for k, text in zip(("AEsym", "AEskew", "AEoff"), row[4:], strict=True):
            removed = arms[k]["vs"]["AE"]
            assert int(text.replace("−", "-").replace(",", "")) == removed["introduced"]-removed["fixed"]


GROUP_ORDER = ("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC")
