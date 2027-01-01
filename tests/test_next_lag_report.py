"""Rebuild AH score, deletion, same-pair and CD subgroup tables from public summaries."""

from scripts.next_hl.split import PUBLIC
from scripts.next_hl.lag import NAMES
from scripts.next_hl.lag_ledger import _read, _same_pairs


def test_lag_report_tables_and_decision():
    data, joint = map(_read, ("grouped_lag", "lag_cases"))
    text = (PUBLIC / "lag_research.md").read_text(encoding="utf-8")
    table = [[x.strip().replace(",", "").replace("−", "-") for x in line.strip("|").split("|")]
             for line in text.splitlines() if line.startswith("| ")]
    groups, folds = joint["groups"], data["folds"]
    decision = data["decisions"]["AH"]
    failures = [k for k, passed in decision["checks"].items() if not passed]
    assert decision["pass_fit"] == (not failures)
    assert "、".join(failures) in text
    delta = [a["macro"]["auroc"] - b["macro"]["auroc"]
             for a, b in zip(folds["AH"], folds["AC"], strict=True)]
    assert "、".join(f"{d*1e6:+.2f}" for d in delta) in text
    assert f"{sum(delta)/5:.8f}" in text and f"{data['summary']['AH']['auprc']:.8f}" in text
    deploy = _read("deploy_lag")["arms"]
    assert f"{deploy['AH']['mean_cpu_p95_ms']:.2f} ms" in text
    assert all(f"{deploy[k]['max_deployment_bytes']:,}" in text for k in ("AH", "AHq", "AHr"))
    for name, line in zip(("AC", *NAMES), table[2:10], strict=True):
        averages = [sum(r["classes"][c]["auroc"] for r in folds[name])/5 for c in ("STTC", "HYP")]
        rates = [groups[g]["mean_rate"][name] for g in ("STTC_MI", "HYP_no_STTC")]
        assert line == [name, f"{data['summary'][name]['auroc']:.8f}",
                        *(f"{v:.8f}" for v in averages), *(f"{v:.5%}" for v in rates)]
    for group, line in zip(("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC"), table[12:17], strict=True):
        arms = groups[group]["total"]["arms"]
        change = arms["AH"]["vs"]["AC"]
        assert list(map(float, line[1:4])) == [change[k] for k in ("fixed", "introduced", "shared")]
        assert list(map(int, line[4].split(" / "))) == [change[k] for k in ("wins", "losses")]
        assert list(map(float, line[5:])) == [arms[k]["loss"] - arms["AH"]["loss"] for k in ("AHr", "AHq", "AHoff")]
    for group, line in zip(("STTC", "STTC_MI", "HYP", "HYP_no_STTC"), table[19:23], strict=True):
        fixed, added = _same_pairs(joint, group, "AH")
        assert list(map(float, line[1:4])) == [fixed, added, fixed-added]
        assert list(map(float, line[4:])) == [groups[group]["total"]["arms"][k]["loss"]
                                               - groups[group]["total"]["arms"]["AH"]["loss"]
                                               for k in ("AHrev", "AHjump")]
    for bits, line in zip(("11", "01", "10", "00"), table[25:29], strict=True):
        cell = joint["hyp_no_sttc_by_positive"][bits]
        assert int(line[1]) == cell["total"]["positive"]
        for offset, ref in ((2, "AC"), (4, "AHsame")):
            assert float(line[offset]) == cell["total"]["vs"][ref]["net"]
            assert line[offset+1] == f"{cell['mean_delta'][ref]*1000:+.3f}"


def test_report_replay_attenuation_and_tracked_outcomes():
    text = (PUBLIC / "lag_research.md").read_text(encoding="utf-8")
    result = _read("lag_verify")["summary"]
    assert f"共核对 {result['total_checked']} 条" in text
    energy = result["energy"]["AHjump"]["Q"]
    assert f"{energy['strips']} 条记录的 {energy['hits']} 拍" in text
    assert f"{energy['target_fraction']:.6%}" in text and f"{energy['max_error']:.6f}" in text
    replay = _read("lag_replay")
    for val in (max(replay["all_grid_max_abs_error"].values()), replay["max_abs_error"]["ridge"]):
        assert f"{val:.3e}" in text
    tracked = _read("lag_cases")["tracked"]["total"]
    for name in ("AC", "AHsame", "AH"):
        new = tracked["new_fn"][name]["tp"]
        repeat = tracked["recovered_fn"][name]["fn"]
        assert f"{name} 找回 {new} 条、重漏 {repeat} 条" in text
