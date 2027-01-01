"""Same-pair diagnostics across generations, including ties."""

import numpy as np
import pytest

from scripts.next_hl import alignment_overlap as audit
from scripts.next_hl.split import PUBLIC


def test_same_half_threshold_for_affected_arms():
    scores = np.zeros((8, 2))
    scores[1:3, 0] = [-1, 1]
    hist = audit._counts(np.array([True, False]), scores)
    assert hist == {"01000000": 1, "11011111": 1}
    row = audit.describe([hist])["AE"]
    assert row["net"] == [1]
    assert row["transitions"]["AF_only"] == [.5, 0.]
    assert row["transitions"]["control_only"] == [0., .5]


def test_rank_ties_and_fold_weights():
    x = audit.describe([{"01000000": 2}, {"10111111": 6}])["AE"]
    assert x["mean"] == 0 and x["net"] == [1, -3]
    with pytest.raises(ValueError):
        audit._project({"011": 1}, audit.ARMS, ("AC", "AE"))


def test_real_marginals_and_transition_counts():
    report = audit._read("alignment_overlap")
    audit.check_public(report)
    report["groups"]["STTC"]["vs"]["AE"]["net"][1] += .5
    with pytest.raises(ValueError, match="Transition"):
        audit.check_public(report)


def test_decision_tables_match_published_fold_means_and_paired_counts():
    data, cases = audit._read("grouped_alignment"), audit._read("alignment_cases")
    report = (PUBLIC / "alignment_research.md").read_text(encoding="utf-8")
    rows = [[field.strip() for field in line.strip("|").split("|")]
            for line in report.splitlines() if line.startswith("| ")]
    scores = [r[1:] for r in rows if len(r) == 6][2:]
    groups = cases["groups"]
    for k, row in zip(("AC", "AF", "AFturn", "AFqrank", "AFrrank", "AFdot", "AFwedge"), scores, strict=True):
        auc = [sum(r["classes"][c]["auroc"] for r in data["folds"][k])/5 for c in ("STTC", "HYP")]
        rates = [groups[c]["mean_rate"][k] for c in ("STTC_MI", "HYP_no_STTC")]
        assert row == [f"{x:.8f}" for x in (data["summary"][k]["auroc"], *auc)] + [f"{x:.5%}" for x in rates]
    changes = [r[1:] for r in rows if len(r) == 8][2:]
    for group, row in zip(GROUP_ORDER, changes, strict=True):
        arms = groups[group]["total"]["arms"]
        ac = arms["AF"]["vs"]["AC"]
        assert row[:3] == [f"{ac[k]:,.0f}" for k in ("fixed", "introduced", "shared")]
        assert row[3] == f"{ac['wins']} / {ac['losses']}"
        for k, text in zip(("AFdot", "AFwedge", "AFoff"), row[4:], strict=True):
            removed = arms[k]["vs"]["AF"]
            assert int(text.replace("−", "-").replace(",", "")) == removed["introduced"]-removed["fixed"]


GROUP_ORDER = ("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC")


def test_independent_af_flips_still_seen_in_controls():
    panels = audit._read("alignment_overlap")["groups"]
    report = (PUBLIC / "alignment_research.md").read_text(encoding="utf-8")
    lines = [r for r in report.splitlines() if r.startswith("| ") and r.count("|") == 8][2:]
    for name, row in zip(("STTC", "STTC_MI", "HYP", "HYP_no_STTC"), lines, strict=True):
        match = np.zeros((5, 6))
        for i, hist in enumerate(panels[name]["rank2"]):
            for bits, count in hist.items():
                if bits[0] == bits[1] != bits[2]:
                    mask = np.array(list(bits[2:])) == bits[2]
                    match[i, mask] += (int(bits[0]) - int(bits[2])) * count / 2
        values = [int(v.strip().replace(",", "").replace("−", "-")) for v in row.strip("|").split("|")[1:]]
        np.testing.assert_array_equal(values, match.sum(0))
        if name in ("STTC_MI", "HYP_no_STTC"):
            text = "、".join(f"{v:+.0f}".replace("-", "−") for v in match[:, 4])
            assert text in report
