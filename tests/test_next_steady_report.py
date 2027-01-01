"""Reconstruct AJ report tables from the grouped-fit releases without private data."""

from statistics import mean

import numpy as np

from scripts.next_hl import steady, steady_ledger as ledger
from scripts.next_hl.split import PUBLIC


def _numbers(*args):
    return " / ".join(f"{x:,.0f}" for x in args)


def _change(x):
    return f"{x:+,.0f}" if x else "0"


def _tables(data, joint, verification):
    folds, summary = data["folds"], data["summary"]
    groups = joint["groups"]
    scores, comparisons, deletion, intersection, strata, energy = [], [], [], [], [], []
    for name in (*steady.REFS, *steady.NAMES):
        score = summary[name]
        classes = [mean(row["classes"][k]["auroc"] for row in folds[name]) for k in ("STTC", "HYP")]
        rates = [groups[g]["mean_rate"][name] for g in ("STTC_MI", "HYP_no_STTC")]
        scores.append([name, f"{score['auroc']:.8f}", *[f"{x:.8f}" for x in classes],
                       *[f"{x:.5%}" for x in rates]])
    for g in ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD",
              "MI_only_HYP_neg", "MI_other_rest"):
        arms = groups[g]["total"]["arms"]
        aj = arms["AJ"]
        for ref in steady.REFS if g in ("STTC_MI", "HYP_no_STTC") else ("AC",):
            vs = aj["vs"][ref]
            comparisons.append([g, ref, _numbers(vs["fixed"], vs["introduced"]), _numbers(vs["shared"]),
                                _change(vs["fixed"]-vs["introduced"]), _numbers(vs["wins"], vs["losses"]),
                                _numbers(vs["both_wrong"])])
        if g.startswith("MI_"):
            continue
        removed = [arms[name]["vs"]["AJ"] for name in ("AJr", "AJq", "AJoff")]
        deletion.append([g, _numbers(aj["vs"]["AC"]["fixed"]),
                         *[_numbers(row["retained_over_AC"]) for row in removed[:2]],
                         *[_change(row["introduced"]-row["fixed"]) for row in removed]])
        bins = np.zeros((4, 2), np.int64)
        indices = [joint["models"].index(name) for name in ("AJsame", "AJ", "AJturn", "AJflat")]
        for row in groups[g]["patterns"]:
            for bits, mass in row["rank2"].items():
                base, candidate, turn, flat = (int(bits[i]) for i in indices)
                if base != candidate:
                    bins[2*(turn^base)+(flat^base), candidate] += mass
        assert not (bins % 2).any()
        assert tuple(bins.sum(0)/2) == ledger._same_pairs(joint, g, "AJ")
        intersection.append([g, *[_numbers(*row) for row in bins/2],
                             _change(arms["AJsame"]["loss"]-aj["loss"])])
    for code in ("00", "01", "10", "11"):
        cell = joint["hyp_no_sttc_by_positive"][code]
        by = cell["total"]["vs"]
        deltas = [r["vs"]["AJsame"]["net"] for r in cell["folds"]]
        strata.append([code, str(cell["total"]["positive"]), _change(by["AC"]["net"]),
                       _change(by["AJsame"]["net"]), " / ".join(map(_change, deltas)),
                       f"{1e6*mean(v/r['pairs'] for v,r in zip(deltas, cell['folds'], strict=True)):+.2f}"])
    for name in ("AJturn", "AJflat"):
        for block in ("Q", "R"):
            e = verification["summary"]["energy"][name][block]
            fractions = [e[p+"actual"]/e[p+"target"]-1 for p in ("", "median_", "code_")]
            energy.append([name, block, _numbers(e["gain_cap"]), _numbers(e["strips"]),
                           f"{e['target']-e['actual']:.3f}", *[f"{x:+.3%}" for x in fractions]])
    return scores, comparisons, deletion, intersection, strata, energy


def test_six_tables_match_the_public_evidence():
    reports = map(ledger._read, ("grouped_steady", "steady_cases", "steady_verify"))
    md = (PUBLIC / "steady_research.md").read_text(encoding="utf8").replace("−", "-")
    actual = [[[s.strip() for s in line.strip("|").split("|")] for line in table.splitlines()[2:]]
              for table in md.split("\n\n") if table.startswith("| ")]
    assert actual == list(_tables(*reports))


def test_registered_failure_and_historical_cohorts():
    data, cases = map(ledger._read, ("grouped_steady", "steady_cases"))
    checks = steady.gate(data, cases)["checks"]
    assert len(checks) == 32
    assert {k for k, passed in checks.items() if not passed} == {
        "macro_AC", "sttc_AC", "sttc_mi_AJsame",
        *(metric+"_"+arm for metric in ("macro", "sttc_hyp", "fixed_sttc_hyp")
          for arm in ("AJturn", "AJsame"))}
    folds = data["folds"]
    assert all(r["chosen"] == [10, 10] for k in ("AC", *steady.NAMES) for r in folds[k])
    assert all(a["macro"]["auroc"] < b["macro"]["auroc"]
               for a, b in zip(folds["AJ"], folds["AJsame"], strict=True))
    new = cases["tracked"]["total"]["new_fn"]
    assert [new[k]["tp"] for k in ("AC", "AJsame", "AJ")] == [13, 14, 18]
    assert new["AJsame"]["both_tp_with_AJ"] == 14
    assert cases["tracked"]["total"]["recovered_fn"]["AJsame"]["both_fn_with_AJ"] == 1
    assert all(not r["ties"] for g in cases["groups"].values() for r in g["total"]["arms"].values())
