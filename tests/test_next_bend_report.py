"""Reproduce the AI report from public grouped-fit aggregates, with no model access."""

import numpy as np

from scripts.next_hl.bend import NAMES, gate
from scripts.next_hl.bend_ledger import _read, _same_pairs
from scripts.next_hl.split import PUBLIC


GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC")


def _text():
    return (PUBLIC / "bend_research.md").read_text(encoding="utf-8").replace("−", "-")


def _tables():
    sections = [t for t in _text().split("\n\n") if t.startswith("| ")]
    return [[[s.replace(",", "") for s in line.strip("| ").split(" | ")]
             for line in t.splitlines()[2:]] for t in sections]


def test_registered_decision_and_small_differences():
    data, joint = map(_read, ("grouped_bend", "bend_cases"))
    text, folds, s = _text(), data["folds"], data["summary"]
    decision = gate(data, joint)
    failures = [k for k, ok in decision["checks"].items() if not ok]
    assert decision == data["decisions"]["AI"]
    assert not decision["pass_fit"] and "AC 仍为分组 fit 胜者" in text
    assert len(decision["checks"]) == 32 and "、".join(failures) in text
    assert failures == ["macro_AIsym", "sttc_hyp_AIsym", "fixed_sttc_hyp_AIsym", "sttc_mi_AIsame"]
    for ref in ("T", "AC", "AIshift", "AIsym"):
        delta = [a["macro"]["auroc"] - b["macro"]["auroc"]
                 for a, b in zip(folds["AI"], folds[ref], strict=True)]
        if ref != "T":
            assert "、".join(f"{d*1e6:+.2f}" for d in delta) in text
        if ref in ("T", "AC"):
            assert f"{sum(delta)/5:+.8f}" in text and min(delta) > 0
        else:
            change = [s["AI"]["by_class"][c] - s[ref]["by_class"][c] for c in ("STTC", "HYP")]
            assert "、".join(f"{v*1e6:+.4f}" for v in change) in text
            assert f"{abs(sum(delta)/5):.12f}" in text
            assert abs(sum(change) - sum(delta)) < 2e-15
    assert f"{s['AI']['auprc']:.8f}" in text
    for k in ("MI_only", "MI_norm"):
        rates = joint["groups"][k]["mean_rate"]
        assert rates["AI"] == rates["AC"] and f"{rates['AI']:.5%}" in text
    scores = _tables()[0]
    for name, line in zip(("AC", *NAMES), scores, strict=True):
        assert all(r["chosen"] == [10, 10] for r in folds[name])
        averages = [sum(r["classes"][c]["auroc"] for r in folds[name])/5 for c in ("STTC", "HYP")]
        rates = [joint["groups"][g]["mean_rate"][name] for g in ("STTC_MI", "HYP_no_STTC")]
        assert line == [name, f"{s[name]['auroc']:.8f}",
                        *(f"{v:.8f}" for v in averages), *(f"{v:.5%}" for v in rates)]


def test_half_pairs_deletions_and_joint_control_flips():
    joint = _read("bend_cases")
    groups, text = joint["groups"], _text()
    _, deletions, same, overlaps, strata = _tables()
    for group, line in zip((*GROUPS[:3], "HYP_CD", GROUPS[-1]), deletions, strict=True):
        assert not any(any(p["ties"]) for p in groups[group]["patterns"])
        arms = groups[group]["total"]["arms"]
        change = arms["AI"]["vs"]["AC"]
        assert list(map(int, line[1:4])) == [change[k] for k in ("fixed", "introduced", "shared")]
        assert list(map(int, line[4].split(" / "))) == [change[k] for k in ("wins", "losses")]
        assert list(map(int, line[5:])) == [arms[k]["loss"] - arms["AI"]["loss"]
                                          for k in ("AIr", "AIq", "AIoff")]
        if group == "STTC_MI":
            retained = [arms[k]["vs"]["AI"]["retained_over_AC"] for k in ("AIr", "AIq")]
            assert "、".join(f"{n:,.0f}" for n in retained) in text
    slots = [joint["models"].index(k) for k in ("AIsame", "AI", "AIshift", "AIsym")]
    for group, row, cells in zip(GROUPS, same, overlaps, strict=True):
        arms = groups[group]["total"]["arms"]
        fixed, added = _same_pairs(joint, group, "AI")
        assert list(map(int, row[1:4])) == [fixed, added, fixed-added]
        assert list(map(int, row[4:])) == [arms[k]["loss"]-arms["AI"]["loss"] for k in ("AIshift", "AIsym")]
        counts = np.zeros((4, 2), int)
        for part in groups[group]["patterns"]:
            for key, weight in part["rank2"].items():
                base, ai, shift, sym = [int(key[i]) for i in slots]
                if base != ai:
                    counts[2*(shift != base)+(sym != base), ai] += weight
        np.testing.assert_array_equal(counts/2, [list(map(int, v.split(" / "))) for v in cells[1:]])
        np.testing.assert_array_equal(counts.sum(0)/2, [fixed, added])
        if group in ("STTC_MI", "HYP_no_STTC"):
            rows = groups[group]["folds"]
            diffs = [r["arms"]["AIsame"]["loss"]-r["arms"]["AI"]["loss"] for r in rows]
            denom = [r["positive"]*r["negative"] for r in rows]
            assert "、".join(f"{n:,}" for n in denom) in text
            assert "、".join(f"{x:+.0f}" for x in diffs) in text
            delta = np.mean(np.divide(diffs, denom))
            assert f"{abs(delta)*1e6:.3f}" in text
    for bits, row in zip(("11", "01", "10", "00"), strata, strict=True):
        cell = joint["hyp_no_sttc_by_positive"][bits]
        assert int(row[1]) == cell["total"]["positive"]
        for offset, ref in ((2, "AC"), (4, "AIsame")):
            assert float(row[offset]) == cell["total"]["vs"][ref]["net"]
            assert row[offset+1] == f"{cell['mean_delta'][ref]*1000:+.3f}"


def test_waveform_scaling_and_tracked_intersections():
    text, verify = _text(), _read("bend_verify")
    result = verify["summary"]
    assert f"共核对 {result['total_checked']} 条" in text
    assert result["max_error"] < 3.78e-15 and result["missing_both"] == 0
    for name in ("AI", "AIshift", "AIsym"):
        energy = result["energy"][name]
        assert " / ".join(f"{energy[k]['max_gain']:.3f}" for k in ("Q", "R")) in text
        for arm in energy.values():
            assert arm["gain_cap"] == arm["tiny"] == arm["hits"] == 0
            assert f"{arm['beats']:,} 拍" in text and arm["max_error"] < 2.78e-16
    for name in ("AIshift", "AIsym", "AIsame"):
        rows = [r["perturbations"][name] for r in verify["folds"]]
        assert sum(r["changed"] for r in rows) == result["support"]
        assert f"{np.mean([r['rms_distance'] for r in rows]):.6f}" in text
    tracked = _read("bend_cases")["tracked"]["total"]
    for name in ("AC", "AIsame", "AI"):
        new = tracked["new_fn"][name]["tp"]
        repeat = tracked["recovered_fn"][name]["fn"]
        assert f"{name} 找回 {new} 条、重漏 {repeat} 条" in text
    assert tracked["new_fn"]["AIsame"]["both_tp_with_AI"] == 14
    assert tracked["recovered_fn"]["AIsame"]["both_fn_with_AI"] == 1


def test_replay_and_deployment():
    text, replay = _text(), _read("bend_replay")
    for value in (max(replay["all_grid_max_abs_error"].values()), replay["max_abs_error"]["ridge"]):
        assert f"{value:.3e}" in text
    deploy = _read("deploy_bend")["arms"]
    assert f"{deploy['AI']['mean_cpu_p95_ms']:.2f} ms" in text
    assert all(f"{deploy[k]['max_deployment_bytes']:,}" in text for k in ("AI", "AIq", "AIr"))
