"""Rebuild both AG report tables from the released grouped-fit aggregates."""

from scripts.next_hl.split import PUBLIC
from scripts.next_hl.transfer import NAMES
from scripts.next_hl.transfer_ledger import _read


def test_transfer_report_tables_and_decision():
    data, joint = map(_read, ("grouped_transfer", "transfer_cases"))
    text = (PUBLIC / "transfer_research.md").read_text(encoding="utf-8")
    table = [[x.strip().replace(",", "").replace("−", "-") for x in line.strip("|").split("|")]
             for line in text.splitlines() if line.startswith("| ")]
    groups, folds = joint["groups"], data["folds"]
    assert [k for k, v in data["decisions"]["AG"]["checks"].items() if not v] == ["macro_AC"]
    assert not data["decisions"]["AG"]["pass_fit"]
    delta = [a["macro"]["auroc"] - b["macro"]["auroc"]
             for a, b in zip(folds["AG"], folds["AC"], strict=True)]
    assert "、".join(f"{d*1e6:+.2f}" for d in delta) in text
    assert f"{sum(delta)/5:.8f}" in text and f"{data['summary']['AG']['auprc']:.8f}" in text
    deploy = _read("deploy_transfer")["arms"]
    assert f"{deploy['AG']['mean_cpu_p95_ms']:.2f} ms" in text
    assert all(f"{deploy[k]['max_deployment_bytes']:,}" in text for k in ("AG", "AGq", "AGr"))
    for name, line in zip(("AC", *NAMES), table[2:10], strict=True):
        assert all(r["chosen"] == [10, 10] for r in folds[name])
        averages = [sum(r["classes"][c]["auroc"] for r in folds[name])/5 for c in ("STTC", "HYP")]
        rates = [groups[g]["mean_rate"][name] for g in ("STTC_MI", "HYP_no_STTC")]
        assert line == [name, f"{data['summary'][name]['auroc']:.8f}",
                        *(f"{v:.8f}" for v in averages), *(f"{v:.5%}" for v in rates)]
    for group, line in zip(("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC"), table[12:], strict=True):
        arms = groups[group]["total"]["arms"]
        change = arms["AG"]["vs"]["AC"]
        assert list(map(int, line[1:4])) == [change[k] for k in ("fixed", "introduced", "shared")]
        assert list(map(int, line[4].split(" / "))) == [change[k] for k in ("wins", "losses")]
        assert list(map(int, line[5:])) == [arms[k]["loss"] - arms["AG"]["loss"] for k in ("AGr", "AGq", "AGoff")]
