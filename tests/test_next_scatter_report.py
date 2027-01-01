"""Reconstruct AK report tables from the grouped-fit releases without private data."""

from statistics import mean

import numpy as np

from scripts.next_hl import scatter, scatter_ledger as ledger
from scripts.next_hl.split import PUBLIC


def _numbers(*args):
    return " / ".join(f"{x:,.0f}" for x in args)


def _change(x):
    return f"{x:+,.0f}" if x else "0"


def _tables(data, joint, verification):
    folds, summary = data["folds"], data["summary"]
    groups = joint["groups"]
    scores, comparisons, deletion, intersection, strata, energy = [], [], [], [], [], []
    for name in (*scatter.REFS, *scatter.NAMES):
        score = summary[name]
        classes = [mean(row["classes"][k]["auroc"] for row in folds[name]) for k in ("STTC", "HYP")]
        rates = [groups[g]["mean_rate"][name] for g in ("STTC_MI", "HYP_no_STTC")]
        scores.append([name, f"{score['auroc']:.8f}", *[f"{x:.8f}" for x in classes],
                       *[f"{x:.5%}" for x in rates]])
    for g in ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD",
              "MI_only_HYP_neg", "MI_other_rest"):
        arms = groups[g]["total"]["arms"]
        ak = arms["AK"]
        for ref in scatter.REFS if g in ("STTC_MI", "HYP_no_STTC") else ("AC",):
            vs = ak["vs"][ref]
            comparisons.append([g, ref, _numbers(vs["fixed"], vs["introduced"]), _numbers(vs["shared"]),
                                _change(vs["fixed"]-vs["introduced"]), _numbers(vs["wins"], vs["losses"]),
                                _numbers(vs["both_wrong"])])
        if g.startswith("MI_"):
            continue
        removed = [arms[name]["vs"]["AK"] for name in ("AKr", "AKq", "AKoff")]
        deletion.append([g, _numbers(ak["vs"]["AC"]["fixed"]),
                         *[_numbers(row["retained_over_AC"]) for row in removed[:2]],
                         *[_change(row["introduced"]-row["fixed"]) for row in removed]])
        bins = np.zeros((4, 2), np.int64)
        indices = [joint["models"].index(name) for name in ("AKsame", "AK", "AKshift", "AKdiag")]
        for row in groups[g]["patterns"]:
            for bits, mass in row["rank2"].items():
                base, candidate, shift, diag = (int(bits[i]) for i in indices)
                if base != candidate:
                    bins[2*(shift^base)+(diag^base), candidate] += mass
        assert not (bins % 2).any()
        assert tuple(bins.sum(0)/2) == ledger._same_pairs(joint, g, "AK")
        intersection.append([g, *[_numbers(*row) for row in bins/2],
                             _change(arms["AKsame"]["loss"]-ak["loss"])])
    for code in ("00", "01", "10", "11"):
        cell = joint["hyp_no_sttc_by_positive"][code]
        by = cell["total"]["vs"]
        deltas = [r["vs"]["AKsame"]["net"] for r in cell["folds"]]
        strata.append([code, str(cell["total"]["positive"]), _change(by["AC"]["net"]),
                       _change(by["AKsame"]["net"]), " / ".join(map(_change, deltas)),
                       f"{1e6*mean(v/r['pairs'] for v,r in zip(deltas, cell['folds'], strict=True)):+.2f}"])
    for name in ("AK", "AKshift", "AKdiag"):
        for block in ("Q", "R"):
            e = verification["summary"]["energy"][name][block]
            rms = np.sqrt(e["delta2"]/verification["summary"]["support"])
            energy.append([name, block, f"{e['min_ratio']:.5f}", f"{e['max_ratio']:.6f}",
                           f"{e['actual']:,.3f}", f"{e['delta2']:.5f}", f"{rms:.6f}"])
    return scores, energy, comparisons, deletion, intersection, strata


def test_six_tables_match_the_public_evidence():
    reports = map(ledger._read, ("grouped_scatter", "scatter_cases", "scatter_verify"))
    md = (PUBLIC / "scatter_research.md").read_text(encoding="utf8").replace("−", "-")
    actual = [[[s.strip() for s in line.strip("|").split("|")] for line in table.splitlines()[2:]]
              for table in md.split("\n\n") if table.startswith("| ")]
    assert actual == list(_tables(*reports))


def test_registered_failure_and_historical_cohorts():
    data, cases = map(ledger._read, ("grouped_scatter", "scatter_cases"))
    checks = scatter.gate(data, cases)["checks"]
    assert len(checks) == 33 and checks["hyp_no_sttc_AC"]
    assert {k for k, passed in checks.items() if not passed} == {
        "macro_AC", "sttc_mi_AKsame",
        *(metric+"_"+arm for metric in ("macro", "sttc_hyp", "fixed_sttc_hyp")
          for arm in ("AKshift", "AKdiag", "AKsame"))}
    folds = data["folds"]
    assert all(r["chosen"] == [10, 10] for k in ("AC", *scatter.NAMES) for r in folds[k])
    for ref in ("AC", "AKshift", "AKdiag", "AKsame"):
        diffs = [a["macro"]["auroc"] - b["macro"]["auroc"]
                 for a, b in zip(folds["AK"], folds[ref], strict=True)]
        if ref == "AC":
            assert min(diffs) > 0 and f"{mean(diffs):.8f}" == "0.00009543"
        else:
            assert [i for i, d in enumerate(diffs) if d < 0] == [2, 4] and mean(diffs) < 0
    new = cases["tracked"]["total"]["new_fn"]
    assert [new[k]["tp"] for k in ("AC", "AKsame", "AK")] == [13, 14, 14]
    assert new["AKsame"]["both_tp_with_AK"] == 14 and new["AC"]["both_tp_with_AK"] == 13
    old = cases["tracked"]["total"]["recovered_fn"]
    assert [old[k]["fn"] for k in ("AC", "AKsame", "AK")] == [0, 1, 1]
    assert old["AKsame"]["both_fn_with_AK"] == 1
    assert all(not r["ties"] for g in cases["groups"].values() for r in g["total"]["arms"].values())


def test_equal_final_energies_and_unequal_distances_to_same_phase():
    verification = ledger._read("scatter_verify")
    summary = verification["summary"]
    assert [summary[k] for k in ("support", "direct", "missing", "short", "ac_missing", "checked")] == [
        17054, 160, 18, 21, 26, 225]
    for block in ("Q", "R"):
        ak, shift, diag = [summary["energy"][name][block] for name in ("AK", "AKshift", "AKdiag")]
        for row in (ak, shift, diag):
            assert row["target"] == ak["target"]
            assert abs(row["actual"] - ak["target"]) < 2e-10
            assert row["max_energy_error"] < 2.78e-16
            assert .5 <= row["min_ratio"] <= row["max_ratio"] <= 1.
        assert ak["delta2"] > shift["delta2"] > diag["delta2"] > 0
        assert shift["marginal_error"] == 0.
        assert shift["diagonal_error"] < 8.68e-19 and shift["trace_error"] < 1.39e-17


def test_unique_changes_split_into_returns_to_ac_and_new_flips():
    cases = ledger._read("scatter_cases")
    ids = [cases["models"].index(k) for k in ("AC", "AKsame", "AK", "AKshift", "AKdiag")]
    for group, expected in (("STTC_MI", [[132, 157], [147, 159]]),
                            ("HYP_no_STTC", [[564, 535], [353, 299]])):
        counts = np.zeros((2, 2), np.int64)
        for row in cases["groups"][group]["patterns"]:
            for bits, count in row["rank2"].items():
                ac, same, ak, shift, diag = [int(bits[i]) for i in ids]
                if ak != same == shift == diag:
                    counts[int(ac != ak), ak] += count
        np.testing.assert_array_equal(counts, 2*np.array(expected))
