"""Rebuild the AO report from public grouped-fit releases only."""

import csv
from collections import Counter
from math import isclose
from statistics import mean

from scripts.next_hl import innovation
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


GROUPS = ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD")
BASE = "AObase"
DOC = PUBLIC / "innovation_research.md"


def _counts(*values):
    return " / ".join(f"{v:,.0f}" if v % 1 == 0 else f"{v:,.1f}" for v in values)


def _net(x):
    return ("+" if x > 0 else "") + _counts(x)


def _intersections(cases, group):
    """From AL's ranking, which AO flips also occur with another beat or sorted residuals?"""
    indices = [cases["models"].index(k) for k in (BASE, "AO", "AOshift", "AOsort")]
    bins = [[0, 0] for _ in range(4)]
    for row in cases["groups"][group]["patterns"]:
        for bits, mass in row["rank2"].items():
            al, ao, shift, ordered = (int(bits[i]) for i in indices)
            if al != ao:
                bins[2*(shift ^ al) + (ordered ^ al)][ao] += mass / 2
    change = cases["groups"][group]["total"]["arms"]["AO"]["vs"][BASE]
    assert [sum(col) for col in zip(*bins)] == [change["fixed"], change["introduced"]]
    return [group, *[_counts(*b) for b in bins], _net(change["fixed"]-change["introduced"])]


def _benchmarks(data, groups):
    """Positive means better for AO, including the two within-group loss rates."""
    result = []
    for ref, label, floor, required in (("T", "T", .001, 4), ("AC", "AC", .0001, 3),
                                        (BASE, "AL", .0001, 3)):
        rows = list(zip(data["folds"]["AO"], data["folds"][ref], strict=True))
        delta = [r["macro"]["auroc"]-b["macro"]["auroc"] for r, b in rows]
        by = [mean(r["classes"][c]["auroc"]-b["classes"][c]["auroc"] for r, b in rows)
              for c in ("MI", "STTC", "HYP")]
        rates = [mean((r["arms"][ref]["loss"]-r["arms"]["AO"]["loss"])/r["pairs"]
                      for r in groups[g]["folds"]) for g in GROUPS[:2]]
        result.append([label, f"+{floor:.5f}", f"{mean(delta):+.8f}",
                       f"{sum(d > 0 for d in delta)} / {required}",
                       *[f"{x*1e6:+.2f}" for x in (*by, *rates)]])
    return result


def _mechanisms(data):
    result = []
    for name in innovation.NAMES:
        rows = data["folds"][name]
        grid = data["matched_grid"]["folds"][name]
        actual = mean(r["classes"][c]["auroc"] for r in rows for c in ("STTC", "HYP"))
        fixed = mean(r[c] for r in grid for c in ("STTC", "HYP"))
        delta = mean(a["macro"]["auroc"]-b["macro"]["auroc"]
                     for a, b in zip(data["folds"]["AO"], rows, strict=True))
        result.append([name, f"{actual:.8f}", f"{fixed:.8f}", f"{delta*1e6:+.3f}"])
    return result


def _sizes(deploy):
    sizes = []
    for name in innovation.NAMES:
        folds = deploy["arms"][name]["folds"]
        size = max(sum(r[k+"_bytes"] for k in ("inference", "weights", "thresholds")) for r in folds)
        assert size == deploy["arms"][name]["max_deployment_bytes"] < 64*1024**2
        sizes.append([name, _counts(size), f"{mean(r['cpu_p95_ms'] for r in folds):.2f}"])
    return sizes


def _tables(data, cases, history, deploy):
    scores, comparisons, deletion, intersection, strata, reversals = [], [], [], [], [], []
    groups = cases["groups"]
    for name in (*innovation.REFS, *innovation.NAMES):
        rows = data["folds"][name]
        auc = mean(r["macro"]["auroc"] for r in rows)
        classes = [mean(r["classes"][k]["auroc"] for r in rows) for k in ("STTC", "HYP")]
        rates = [mean(r["arms"][name]["loss"]/r["pairs"] for r in groups[g]["folds"])
                 for g in GROUPS[:2]]
        scores.append([name, *[f"{x:.8f}" for x in (auc, *classes)], *[f"{x:.5%}" for x in rates]])
    for group in (*GROUPS, "MI_only", "MI_norm", "MI_only_HYP_neg", "MI_other_rest"):
        total = groups[group]["total"]
        arms = total["arms"]
        ao = arms["AO"]["vs"]
        refs = (*innovation.REFS, BASE) if group in GROUPS[:2] else (BASE,)
        for ref in refs:
            v = ao[ref]
            comparisons.append([group, "AL" if ref == BASE else ref, _counts(v["fixed"], v["introduced"]),
                                _counts(v["shared"]), _net(v["fixed"]-v["introduced"]),
                                _counts(v["wins"], v["losses"]), _counts(v["both_wrong"])])
        if group not in GROUPS:
            continue
        retained, extra = [], []
        for name in ("AOr", "AOq", BASE, "AOoff"):
            v = arms[name]["vs"]["AO"]
            extra.append(_net(v["introduced"]-v["fixed"]))
            if name in ("AOr", "AOq"):
                kept = total["base_to_ao"]["fixed"][name]["correct"]
                assert kept == v["retained_over_AObase"]
                retained.append(_counts(kept))
        deletion.append([group, _counts(ao[BASE]["fixed"]), *retained, *extra])
        intersection.append(_intersections(cases, group))
    for key in ("00", "01", "10", "11"):
        cell = cases["hyp_no_sttc_by_positive"][key]
        total = cell["total"]
        deltas = [r["vs"][BASE]["net"] for r in cell["folds"]]
        rate = mean(x/r["pairs"] for x, r in zip(deltas, cell["folds"], strict=True))
        strata.append([key, str(total["positive"]), _net(total["vs"]["AC"]["net"]), _net(sum(deltas)),
                       " / ".join(map(_net, deltas)), f"{1e6*rate:+.2f}"])
    for pool, label in (("all", "全部"), ("norm", "单标 NORM")):
        for name in innovation.NAMES:
            v = sum((Counter(r[pool]["arms"][name]) for r in history["folds"]), Counter())
            net = v["recovered"] - v["lost"]
            overall = v["fixed"] - v["added"]
            reversals.append([label, name, _counts(v["recovered"], v["lost"]), _net(net),
                              _net(overall-net), _net(overall)])
    return [scores, _benchmarks(data, groups), _mechanisms(data), comparisons, deletion,
            intersection, strata, reversals, _sizes(deploy)]


def test_report_tables():
    data, cases, history = map(_read, ("grouped_innovation", "innovation_cases", "innovation_history"))
    doc = DOC.read_text(encoding="utf8").replace("−", "-")
    actual = [[[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines()[2:]]
              for part in doc.split("\n\n") if part.startswith("| ")]
    assert actual == _tables(data, cases, history, _read("deploy_innovation"))
    with (PUBLIC / "innovation_lineage.csv").open(encoding="utf8", newline="") as f:
        ledger = list(csv.DictReader(f))
    assert [r["arm"] for r in ledger] == list(innovation.NAMES)
    for published, score, timing in zip(ledger, actual[0][len(innovation.REFS):], actual[-1], strict=True):
        assert published["arm"] == score[0] == timing[0]
        assert isclose(float(published["fit_group_macro_auroc"]), float(score[1]), abs_tol=5.1e-9)
        assert int(published["max_bytes"]) == int(timing[1].replace(",", ""))
        assert abs(float(published["mean_fold_cpu_p95_ms"])-float(timing[2])) < .00501


def test_registered_decision_and_reference_folds():
    d, c = _read("grouped_innovation"), _read("innovation_cases")
    decision = innovation.gate(d, c)
    assert d["decisions"] == {"AO": decision}
    assert not decision["pass_fit"] and len(decision["checks"]) == 42
    assert {k for k, v in decision["checks"].items() if not v} == {
        "macro_AL", *(prefix + arm for prefix in ("macro_", "sttc_hyp_", "fixed_sttc_hyp_")
                      for arm in ("AOshift", "AOsort"))}
    assert all(row["chosen"] == [10, 10] for name in ("AC", *innovation.NAMES)
               for row in d["folds"][name])
    assert round(d["summary"]["AO"]["auprc"], 8) == .84309163
    assert [round((a["macro"]["auroc"]-b["macro"]["auroc"])*1e6, 2) for a, b in
            zip(d["folds"]["AO"], d["folds"][BASE], strict=True)] == [
                105.27, -12.97, 80.39, -34.23, 131.15]


def test_history_both_endpoints_and_original_queues():
    hist = _read("innovation_history")["by_support"]
    rows = [hist[k]["total"] for k in ("00", "01", "10", "11")]
    assert [r["pairs"] for r in rows] == [35, 19205, 1109, 543399]
    assert [r["vs_al"]["net"] for r in rows] == [-1, 123, -13, 536]
    assert [r["drop_r"]["net"] for r in rows] == [0, -25, 3, -518]
    tracked = _read("innovation_cases")["tracked"]["folds"]
    for label, expected in (("new_fn", [14, 15, 13]), ("recovered_fn", [10, 9, 9])):
        assert [sum(r[label][arm][key] for r in tracked) for arm, key in
                ((BASE, "tp"), ("AO", "tp"), ("AO", "both_tp_with_AObase"))] == expected


def test_explicit_holdout_and_energy_accounting():
    summary = _read("innovation_verify")["summary"]
    assert [summary[k] for k in ("checked", "direct", "short", "missing", "ac_missing",
                                 "fallback")] == [225, 160, 21, 18, 26, 0]
    assert summary["max_error"] < 2.71e-13
    for side, target in (("Q", [6472.26, 1954.72, 581.74, 3233.38]),
                         ("R", [5132.99, 3256.58, 1371.23, 5580.96])):
        e = summary["energy"]
        assert e["AO"][side]["eligible_beats"] == 195667
        values = [e["AO"][side][k] for k in ("prediction2", "residual2")]
        values.extend(e[k][side]["delta2"] for k in ("AOshift", "AOsort"))
        assert [round(x, 2) for x in values] == target
    replay = _read("innovation_replay")
    assert replay["outer_heads"] == 35 and replay["training_partitions_checked"] == 15
    assert replay["max_abs_error"]["ridge"] < 1.09e-11
    for k, limit in zip(("base_AL", "off_AC", "unchanged_outputs", "duplicate_scores",
                         "duplicate_penalty"), (4.62e-14, 6.08e-14, 6.09e-14, 2.45e-15, 1.25e-14),
                        strict=True):
        assert replay["all_grid_max_abs_error"][k] < limit
