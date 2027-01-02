"""Recompute AP's report tables from the public grouped-fit ledgers."""

import csv
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean


PUBLIC = Path(__file__).resolve().parents[1] / "arena" / "next"
ARMS = ("AP", "APabs", "APsort", "APbase", "APq", "APr", "APoff")
REFS = ("T", "K", "P", "AC")
GROUPS = ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD")
BITS = ("00", "01", "10", "11")
POOLS = (("by_support_all", "全组"), ("by_support", "235 条"), ("by_support_other", "其余三组"))


def _read(name):
    return json.loads((PUBLIC / (name + ".json")).read_text(encoding="utf8"))


def _count(*values):
    return " / ".join(f"{x:,.1f}" if x % 1 else f"{x:,.0f}" for x in values)


def _net(x):
    return ("+" if x > 0 else "") + _count(x)


def _scores(data, groups):
    scores, benchmarks, controls = [], [], []
    for name in (*REFS, *ARMS):
        rows = data["folds"][name]
        assert [r["fold"] for r in rows] == list(range(5))
        metrics = [mean(r["macro"][k] for r in rows) for k in ("auroc", "auprc")]
        metrics.extend(mean(r["classes"][k]["auroc"] for r in rows) for k in ("STTC", "HYP"))
        rates = [mean(r["arms"][name]["loss"] / r["pairs"] for r in groups[g]["folds"])
                 for g in GROUPS[:2]]
        scores.append([name, *[f"{x:.8f}" for x in metrics], *[f"{x:.5%}" for x in rates]])
        paired = list(zip(data["folds"]["AP"], rows, strict=True))
        delta = [a["macro"]["auroc"] - b["macro"]["auroc"] for a, b in paired]
        if name in ("T", "AC", "APbase"):
            classes = [mean(a["classes"][c]["auroc"] - b["classes"][c]["auroc"] for a, b in paired)
                       for c in ("MI", "STTC", "HYP")]
            gains = [mean((r["arms"][name]["loss"] - r["arms"]["AP"]["loss"]) / r["pairs"]
                          for r in groups[g]["folds"]) for g in GROUPS[:2]]
            floor, needed = (.001, 4) if name == "T" else (.0001, 3)
            benchmarks.append(["AL" if name == "APbase" else name, f"+{floor:.5f}",
                               f"{mean(delta):+.8f}", f"{sum(x > 0 for x in delta)} / {needed}",
                               *[f"{1e6*x:+.2f}" for x in (*classes, *gains)]])
        if name in ARMS:
            grid = data["matched_grid"]["folds"][name]
            fixed = mean(r[c] for r in grid for c in ("STTC", "HYP"))
            controls.append([name, f"{mean(metrics[2:]):.8f}", f"{fixed:.8f}", f"{1e6*mean(delta):+.3f}"])
    return scores, benchmarks, controls


def _overlap(models, patterns):
    """AL to AP changes, classified by whether the two controls also changed."""
    indices = [models.index(k) for k in ("APbase", "AP", "APabs", "APsort")]
    bins = [[0, 0] for _ in BITS]
    for row in patterns:
        for word, mass in row["rank2"].items():
            base, ap, amplitude, ordered = (int(word[i]) for i in indices)
            if base != ap:
                bins[2 * (base ^ amplitude) + (base ^ ordered)][ap] += mass / 2
    return bins


def _changes(cases):
    comparisons, deletion, shared = [], [], []
    for group in (*GROUPS, "MI_only", "MI_norm", "MI_only_HYP_neg", "MI_other_rest"):
        panel = cases["groups"][group]
        total, arms = panel["total"], panel["total"]["arms"]
        ap = arms["AP"]["vs"]
        for ref in ((*REFS, "APbase") if group in GROUPS[:2] else ("APbase",)):
            v = ap[ref]
            comparisons.append([group, "AL" if ref == "APbase" else ref, _count(v["fixed"], v["introduced"]),
                                _count(v["shared"]), _net(v["fixed"]-v["introduced"]),
                                _count(v["wins"], v["losses"]), _count(v["both_wrong"])])
        if group not in GROUPS:
            continue
        kept, added = [], []
        for name in ("APr", "APq", "APbase", "APoff"):
            v = arms[name]["vs"]["AP"]
            added.append(_net(v["introduced"]-v["fixed"]))
            if name in ("APr", "APq"):
                fixed = total["base_to_ap"]["fixed"][name]["correct"]
                assert fixed == v["retained_over_APbase"]
                kept.append(_count(fixed))
        original = ap["APbase"]
        deletion.append([group, _count(original["fixed"]), *kept, *added])
        bins = _overlap(cases["models"], panel["patterns"])
        assert [sum(x) for x in zip(*bins)] == [original["fixed"], original["introduced"]]
        shared.append([group, *[_count(*b) for b in bins], _net(original["fixed"]-original["introduced"])])
    return comparisons, deletion, shared


def _history(cases, history):
    strata, old = [], []
    for key in BITS:
        cell = cases["hyp_no_sttc_by_positive"][key]
        rows, total = cell["folds"], cell["total"]
        net = [r["vs"]["APbase"]["net"] for r in rows]
        rate = mean(x/r["pairs"] for x, r in zip(net, rows, strict=True))
        strata.append([key, _count(total["positive"]), _net(total["vs"]["AC"]["net"]),
                       _net(sum(net)), " / ".join(map(_net, net)), f"{rate*1e6:+.2f}"])
    for pool, label in (("all", "全部"), ("norm", "单标 NORM")):
        for name in ARMS:
            rows = [f[pool]["arms"][name] for f in history["folds"]]
            fixed, lost, overall, added = (sum(r[k] for r in rows)
                                           for k in ("recovered", "lost", "fixed", "added"))
            net = overall - added
            old.append([label, name, _count(fixed, lost), _net(fixed-lost), _net(net-fixed+lost), _net(net)])
    return strata, old


def _support(rows):
    """Read AL, AP, APq bits directly, counting ties in half-pair units."""
    assert len(rows) == 5
    losses = []
    for row in rows:
        hist = row["rank2"]
        assert len(hist) == 8 and sum(hist) == 2 * row["pairs"]
        losses.append([sum(v for i, v in enumerate(hist) if i & bit) for bit in (4, 2, 1)])
    a, b, c = [sum(s) / 2 for s in zip(*losses)]
    rates = None
    if all(row["pairs"] for row in rows):
        rates = [mean(Fraction(n, 2*r["pairs"]) for n, r in zip(col, rows, strict=True))
                 for col in zip(*losses)]
    return [sum(r["pairs"] for r in rows), a-b, b-c], rates


def _support_tables(history):
    table, sensitivity = [], []
    for pool, label in POOLS:
        for key in BITS:
            panel = history[pool][key]
            (n, net, drop), rates = _support(panel["folds"])
            total = panel["total"]
            assert [n, net, drop] == [total["pairs"], total["vs_al"]["net"], total["drop_r"]["net"]]
            table.append([label, key, _count(n), _net(net), _net(drop)])
            if key == "11":
                assert [float(x) for x in rates] == [panel["mean_rate"][k] for k in ("AL", "AP", "APq")]
                a, b, c = rates
                sensitivity.append([label, *[f"{float(x):.5%}" for x in rates],
                                    *[f"{1e6*float(x):+.2f}" for x in (a-b, b-c)]])
    return table, sensitivity


def _audit_tables(verify, deploy):
    energy, timings = [], []
    for side in ("Q", "R"):
        blocks = [verify["summary"]["energy"][arm][side] for arm in ARMS[:3]]
        main = blocks[0]
        values = [main["prediction2"], main["allocation2"], *[b["delta2"] for b in blocks[1:]]]
        energy.append([side, *[f"{x:,.2f}" for x in values]])
    for name in ARMS:
        rows = deploy["arms"][name]["folds"]
        size = max(sum(r[k+"_bytes"] for k in ("inference", "weights", "thresholds")) for r in rows)
        assert size == deploy["arms"][name]["max_deployment_bytes"] < 64*1024**2
        timings.append([name, _count(size), f"{mean(r['cpu_p95_ms'] for r in rows):.2f}"])
    return energy, timings


def _tables():
    data, cases, hist = map(_read, ("grouped_allocation", "allocation_cases", "allocation_history"))
    return [*_scores(data, cases["groups"]), *_changes(cases), *_history(cases, hist),
            *_support_tables(hist), *_audit_tables(_read("allocation_verify"), _read("deploy_allocation"))]


def test_synthetic_half_pairs_and_unbalanced_support():
    models = ("APbase", "AP", "APabs", "APsort")
    bins = _overlap(models, [{"rank2": {"1011": 1, "1001": 2, "0101": 3, "0111": 4, "1111": 2}}])
    assert bins == [[.5, 0], [0, 1.5], [1, 0], [0, 2]]
    a = dict(pairs=1, rank2=[1, 0, 0, 0, 1, 0, 0, 0])
    b = dict(pairs=10, rank2=[0, 0, 20, 0, 0, 0, 0, 0])
    empty = dict(pairs=0, rank2=[0]*8)
    assert _support([a]*4+[b]) == ([14, -8, 10], [Fraction(2, 5), Fraction(1, 5), 0])
    assert _support([a]*4+[empty]) == ([4, 2, 0], None)


def test_public_report_tables_and_ledger():
    doc = (PUBLIC / "allocation_research.md").read_text(encoding="utf8").replace("−", "-")
    tables = [[[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines()[2:]]
              for part in doc.split("\n\n") if part.startswith("| ")]
    assert tables == _tables()
    with (PUBLIC / "allocation_lineage.csv").open(encoding="utf8", newline="") as f:
        for row, score, timing in zip(csv.DictReader(f), tables[0][len(REFS):], tables[-1], strict=True):
            assert row["arm"] == score[0] == timing[0]
            assert abs(float(row["fit_group_macro_auroc"])-float(score[1])) < 5.1e-9
            assert int(row["max_bytes"]) == int(timing[1].replace(",", ""))
            assert abs(float(row["mean_fold_cpu_p95_ms"])-float(timing[2])) < .00501


def test_registered_rejection_and_fold_differences():
    data = _read("grouped_allocation")
    decision = data["decisions"]["AP"]
    checks = decision["checks"]
    assert len(checks) == 42 and not decision["pass_fit"]
    assert {k for k, passed in checks.items() if not passed} == {
        "macro_AL", *(prefix + name for prefix in ("macro_", "sttc_hyp_", "fixed_sttc_hyp_")
                      for name in ("APabs", "APsort"))}
    folds = data["folds"]
    assert all(row["chosen"] == [10, 10] for arm in ("AC", *ARMS) for row in folds[arm])
    for arm in ARMS:
        for actual, ref in zip(folds[arm], folds["AC"], strict=True):
            assert all(actual["classes"][k] == ref["classes"][k] for k in ("NORM", "MI", "CD"))

    def gains(ref):
        return [(a["macro"]["auroc"] - b["macro"]["auroc"])*1e6
                for a, b in zip(folds["AP"], folds[ref], strict=True)]

    assert [round(x, 2) for x in gains("APbase")] == [176.08, 21.24, 108.22, 38.13, 83.21]
    assert round(100 - mean(gains("APbase")), 3) == 14.625
    for control in ("APabs", "APsort"):
        assert [i for i, x in enumerate(gains(control)) if x < 0] == [2, 3, 4]


def test_two_endpoint_reversal_and_threshold_cohorts():
    cases, history = map(_read, ("allocation_cases", "allocation_history"))
    summary = _read("grouped_allocation")["summary"]
    for group, counts, net in (("STTC_MI", [293, 597, 291, 596], [49, 15]),
                               ("HYP_no_STTC", [592, 222, 591, 223], [-18, -104])):
        assert [summary[k]["groups"][group][field] for k in ("APbase", "AP")
                for field in ("fn", "fp")] == counts
        arms = cases["groups"][group]["total"]["arms"]
        assert [arms[k]["loss"] - arms["AP"]["loss"] for k in ("APabs", "APsort")] == net
    for label, expected, n in (("new_fn", 14, 43), ("recovered_fn", 10, 11)):
        rows = [f[label] for f in cases["tracked"]["folds"]]
        assert sum(r["AP"]["tp"] + r["AP"]["fn"] for r in rows) == n
        assert sum(r["AP"]["both_tp_with_APbase"] for r in rows) == expected
        assert all(r["AP"]["tp"] == r["APbase"]["tp"] == r["AP"]["both_tp_with_APbase"]
                   for r in rows)
    panel = history["by_support"]
    assert panel["00"]["total"]["positive"] == panel["01"]["total"]["positive"] == 8
    assert sum(panel[k]["total"]["vs_al"]["net"] for k in ("00", "01")) == 161
    assert [r["vs_al"]["net"] for r in panel["11"]["folds"]] == [144, 85, -5, -137, -143]
    prior = _read("innovation_history")["by_support"]["11"]
    assert prior["total"]["vs_al"]["net"] == 536
    for now, previous in zip(panel["11"]["folds"], prior["folds"], strict=True):
        assert all(now[k] == previous[k] for k in ("positive", "negative", "pairs"))
    for step, expected in (("vs_al", [311, 85, 226]), ("drop_r", [-119, -168, 49])):
        assert [sum(history[pool][k]["total"][step]["net"] for k in BITS)
                for pool, _ in POOLS] == expected
    for group, ref, expected in (
        ("HYP_no_STTC", "APbase", [317, 188, -56, -18, -120]),
        ("STTC_MI", "APbase", [154, 59, 127, 55, 211]),
        ("STTC_MI", "APq", [180, 91, 128, 73, 202]),
    ):
        assert [r["arms"][ref]["loss"] - r["arms"]["AP"]["loss"]
                for r in cases["groups"][group]["folds"]] == expected


def test_explicit_leave_one_beat_out_and_channel_energies():
    summary = _read("allocation_verify")["summary"]
    assert [summary[k] for k in ("checked", "direct", "missing", "short", "ac_missing",
                                 "fallback")] == [225, 160, 18, 21, 26, 0]
    assert summary["max_error"] < 1.96e-13
    assert summary["support"] - summary["short"] == 17033
    assert summary["near_zero_threshold"] == 1e-8
    for side in ("Q", "R"):
        main = summary["energy"]["AP"][side]
        for arm in ARMS[:3]:
            block = summary["energy"][arm][side]
            assert block["eligible_beats"] == 195667
            assert block["near_zero_prediction"] == block["near_zero_allocation"] == 0
            assert max(block["max_row_error"], block["max_column_error"]) < 6.22e-15
            assert max(block["max_prediction_error"], block["max_allocation_error"]) < 2e-16
            assert all(abs(block[k] - main[k]) < 2e-10 for k in ("prediction2", "allocation2"))
            assert abs(block["actual"] - block["prediction2"] - block["allocation2"]) < 2e-10


def test_replay_accuracy_across_training_partitions():
    replay = _read("allocation_replay")
    assert replay["held_out_records"] == 17072 and replay["arms"] == 7
    assert replay["outer_heads"] == 35 and replay["training_partitions_checked"] == 15
    assert all(replay[key] for key in ("prediction_hashes_match", "selection_and_calibration_match",
                                       "exact_zeros"))
    controls = replay["all_grid_max_abs_error"]
    for k, limit in (("base_AL", 4.62e-14), ("off_AC", 6.08e-14), ("unchanged_outputs", 6.09e-14),
                     ("duplicate_scores", 2.45e-15), ("duplicate_penalty", 1.07e-14)):
        assert max(row["controls"][k] for row in replay["partitions"]) == controls[k] < limit
    assert replay["max_abs_error"]["ridge"] < 1.09e-11
