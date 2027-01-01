"""Reconstruct AL report tables from the grouped-fit releases without private data."""

from statistics import mean

import numpy as np

from scripts.next_hl import warp, warp_ledger as ledger
from scripts.next_hl.split import PUBLIC


def _numbers(*args):
    return " / ".join(f"{x:,.0f}" for x in args)


def _change(x):
    return f"{x:+,.0f}" if x else "0"


def _tables(data, joint):
    folds, summary = data["folds"], data["summary"]
    groups = joint["groups"]
    scores, comparisons, deletion, intersection, strata = [], [], [], [], []
    for name in (*warp.REFS, *warp.NAMES):
        score = summary[name]
        classes = [mean(row["classes"][k]["auroc"] for row in folds[name]) for k in ("STTC", "HYP")]
        rates = [groups[g]["mean_rate"][name] for g in ("STTC_MI", "HYP_no_STTC")]
        scores.append([name, f"{score['auroc']:.8f}", *[f"{x:.8f}" for x in classes],
                       *[f"{x:.5%}" for x in rates]])
    for g in ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD",
              "MI_only_HYP_neg", "MI_other_rest"):
        arms = groups[g]["total"]["arms"]
        al = arms["AL"]
        for ref in warp.REFS if g in ("STTC_MI", "HYP_no_STTC") else ("AC",):
            vs = al["vs"][ref]
            comparisons.append([g, ref, _numbers(vs["fixed"], vs["introduced"]), _numbers(vs["shared"]),
                                _change(vs["fixed"]-vs["introduced"]), _numbers(vs["wins"], vs["losses"]),
                                _numbers(vs["both_wrong"])])
        if g.startswith("MI_"):
            continue
        removed = [arms[name]["vs"]["AL"] for name in ("ALr", "ALq", "ALoff")]
        deletion.append([g, _numbers(al["vs"]["AC"]["fixed"]),
                         *[_numbers(row["retained_over_AC"]) for row in removed[:2]],
                         *[_change(row["introduced"]-row["fixed"]) for row in removed]])
        bins = np.zeros((4, 2), np.int64)
        indices = [joint["models"].index(name) for name in ("ALsame", "AL", "ALshift", "ALflip")]
        for row in groups[g]["patterns"]:
            for bits, mass in row["rank2"].items():
                base, candidate, shift, flip = (int(bits[i]) for i in indices)
                if base != candidate:
                    bins[2*(shift^base)+(flip^base), candidate] += mass
        assert not (bins % 2).any()
        assert tuple(bins.sum(0)/2) == ledger._same_pairs(joint, g, "AL")
        intersection.append([g, *[_numbers(*row) for row in bins/2],
                             _change(arms["ALsame"]["loss"]-al["loss"])])
    for code in ("00", "01", "10", "11"):
        cell = joint["hyp_no_sttc_by_positive"][code]
        by = cell["total"]["vs"]
        deltas = [r["vs"]["ALsame"]["net"] for r in cell["folds"]]
        strata.append([code, str(cell["total"]["positive"]), _change(by["AC"]["net"]),
                       _change(by["ALsame"]["net"]), " / ".join(map(_change, deltas)),
                       f"{1e6*mean(v/r['pairs'] for v,r in zip(deltas, cell['folds'], strict=True)):+.2f}"])
    return scores, comparisons, deletion, intersection, strata


def test_report_tables():
    data, cases = map(ledger._read, ("grouped_warp", "warp_cases"))
    expected = _tables(data, cases)
    doc = (PUBLIC / "warp_research.md").read_text(encoding="utf8").replace("−", "-")
    tables = [p for p in doc.split("\n\n") if p.startswith("| ")]
    actual = [[[cell.strip() for cell in row.strip("|").split("|")] for row in p.splitlines()[2:]]
              for p in tables]
    assert actual == list(expected)


def test_all_registered_gates_and_cohorts():
    data, cases = map(ledger._read, ("grouped_warp", "warp_cases"))
    result = warp.gate(data, cases)
    assert data["decisions"] == {"AL": result}
    checks = result["checks"]
    assert len(checks) == 33
    assert checks["hyp_no_sttc_AC"] == (cases["groups"]["HYP_no_STTC"]["mean_rate"]["AL"]
                                       <= cases["groups"]["HYP_no_STTC"]["mean_rate"]["AC"])
    doc = (PUBLIC / "warp_research.md").read_text(encoding="utf8")
    assert f"{data['summary']['AL']['auroc']:.8f}" in doc
    assert f"{sum(not flag for flag in checks.values())} 项未过" in doc
    for key, count in (("new_fn", 43), ("recovered_fn", 11)):
        tracked = cases["tracked"]["total"][key]
        for k in warp.NAMES:
            assert tracked[k]["tp"] + tracked[k]["fn"] == count
    for row in cases["hyp_no_sttc_by_positive"].values():
        assert len(row["folds"]) == 5
        for ref in ("AC", "ALsame"):
            assert sum(f["vs"][ref]["net"] for f in row["folds"]) == row["total"]["vs"][ref]["net"]
