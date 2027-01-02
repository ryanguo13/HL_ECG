"""Recompute AR's report tables from the public grouped-fit ledgers."""

import csv
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean


PUBLIC = Path(__file__).resolve().parents[1] / "arena" / "next"
ARMS = ("AR", "ARwithin", "ARshift", "ARbase", "ARq", "ARr", "ARoff")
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
        paired = list(zip(data["folds"]["AR"], rows, strict=True))
        delta = [a["macro"]["auroc"] - b["macro"]["auroc"] for a, b in paired]
        if name in ("T", "AC", "ARbase"):
            classes = [mean(a["classes"][c]["auroc"] - b["classes"][c]["auroc"] for a, b in paired)
                       for c in ("MI", "STTC", "HYP")]
            gains = [mean((r["arms"][name]["loss"] - r["arms"]["AR"]["loss"]) / r["pairs"]
                          for r in groups[g]["folds"]) for g in GROUPS[:2]]
            floor, needed = (.001, 4) if name == "T" else (.0001, 3)
            benchmarks.append(["AL" if name == "ARbase" else name, f"+{floor:.5f}",
                               f"{mean(delta):+.8f}", f"{sum(x > 0 for x in delta)} / {needed}",
                               *[f"{1e6*x:+.2f}" for x in (*classes, *gains)]])
        if name in ARMS:
            grid = data["matched_grid"]["folds"][name]
            fixed = mean(r[c] for r in grid for c in ("STTC", "HYP"))
            controls.append([name, f"{mean(metrics[2:]):.8f}", f"{fixed:.8f}", f"{1e6*mean(delta):+.3f}"])
    return scores, benchmarks, controls


def _overlap(models, patterns):
    """AL to AR changes, classified by whether the two controls also changed."""
    indices = [models.index(k) for k in ("ARbase", "AR", "ARwithin", "ARshift")]
    bins = [[0, 0] for _ in BITS]
    for row in patterns:
        for word, mass in row["rank2"].items():
            base, ar, within, shifted = (int(word[i]) for i in indices)
            if base != ar:
                bins[2 * (base ^ within) + (base ^ shifted)][ar] += mass / 2
    return bins


def _changes(cases):
    comparisons, deletion, shared = [], [], []
    for group in (*GROUPS, "MI_only", "MI_norm", "MI_only_HYP_neg", "MI_other_rest"):
        panel = cases["groups"][group]
        total, arms = panel["total"], panel["total"]["arms"]
        ar = arms["AR"]["vs"]
        for ref in ((*REFS, "ARbase") if group in GROUPS[:2] else ("ARbase",)):
            v = ar[ref]
            comparisons.append([group, "AL" if ref == "ARbase" else ref, _count(v["fixed"], v["introduced"]),
                                _count(v["shared"]), _net(v["fixed"]-v["introduced"]),
                                _count(v["wins"], v["losses"]), _count(v["both_wrong"])])
        if group not in GROUPS:
            continue
        kept, added = [], []
        for name in ("ARr", "ARq", "ARbase", "ARoff"):
            v = arms[name]["vs"]["AR"]
            added.append(_net(v["introduced"]-v["fixed"]))
            if name in ("ARr", "ARq"):
                fixed = total["base_to_ar"]["fixed"][name]["correct"]
                assert fixed == v["retained_over_ARbase"]
                kept.append(_count(fixed))
        original = ar["ARbase"]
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
        net = [r["vs"]["ARbase"]["net"] for r in rows]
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
    """Read AL, AR, ARq bits directly, counting ties in half-pair units."""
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
                assert [float(x) for x in rates] == [panel["mean_rate"][k] for k in ("AL", "AR", "ARq")]
                a, b, c = rates
                sensitivity.append([label, *[f"{float(x):.5%}" for x in rates],
                                    *[f"{1e6*float(x):+.2f}" for x in (a-b, b-c)]])
    return table, sensitivity


def _audit_tables(verify, deploy):
    energy, timings = [], []
    for side in ("Q", "R"):
        for arm in ARMS[:3]:
            block = verify["summary"]["energy"][arm][side]
            values = [block[k] for k in ("raw_prediction2", "raw_reconstruction2",
                                         "prediction2", "reconstruction2", "actual", "delta2")]
            energy.append([side, arm, *[f"{x:,.4f}" for x in values]])
    for name in ARMS:
        rows = deploy["arms"][name]["folds"]
        size = max(sum(r[k+"_bytes"] for k in ("inference", "weights", "thresholds")) for r in rows)
        assert size == deploy["arms"][name]["max_deployment_bytes"] < 64*1024**2
        timings.append([name, _count(size), f"{mean(r['cpu_p95_ms'] for r in rows):.2f}"])
    return energy, timings


def _tables():
    data, cases, hist = map(_read, ("grouped_replicate", "replicate_cases", "replicate_history"))
    return [*_scores(data, cases["groups"]), *_changes(cases), *_history(cases, hist),
            *_support_tables(hist), *_audit_tables(_read("replicate_verify"), _read("deploy_replicate"))]


def test_synthetic_half_pairs_and_unbalanced_support():
    models = ("ARbase", "AR", "ARwithin", "ARshift")
    bins = _overlap(models, [{"rank2": {"1011": 1, "1001": 2, "0101": 3, "0111": 4, "1111": 2}}])
    assert bins == [[.5, 0], [0, 1.5], [1, 0], [0, 2]]
    a = dict(pairs=1, rank2=[1, 0, 0, 0, 1, 0, 0, 0])
    b = dict(pairs=10, rank2=[0, 0, 20, 0, 0, 0, 0, 0])
    empty = dict(pairs=0, rank2=[0]*8)
    assert _support([a]*4+[b]) == ([14, -8, 10], [Fraction(2, 5), Fraction(1, 5), 0])
    assert _support([a]*4+[empty]) == ([4, 2, 0], None)


def test_public_report_tables_and_ledger():
    doc = (PUBLIC / "replicate_research.md").read_text(encoding="utf8").replace("−", "-")
    tables = [[[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines()[2:]]
              for part in doc.split("\n\n") if part.startswith("| ")]
    assert tables == _tables()
    with (PUBLIC / "replicate_lineage.csv").open(encoding="utf8", newline="") as f:
        for row, score, timing in zip(csv.DictReader(f), tables[0][len(REFS):], tables[-1], strict=True):
            assert row["arm"] == score[0] == timing[0]
            assert abs(float(row["fit_group_macro_auroc"])-float(score[1])) < 5.1e-9
            assert int(row["max_bytes"]) == int(timing[1].replace(",", ""))
            assert abs(float(row["mean_fold_cpu_p95_ms"])-float(timing[2])) < .00501


def test_decision_and_paired_folds():
    data = _read("grouped_replicate")
    doc = (PUBLIC / "replicate_research.md").read_text(encoding="utf8").replace("−", "-")
    assert list(data["decisions"]) == ["AR"]
    decision = data["decisions"]["AR"]
    checks = decision["checks"]
    assert len(checks) == 42 and all(type(v) is bool for v in checks.values())
    failed = sorted(k for k, passed in checks.items() if not passed)
    assert failed == ["fixed_sttc_hyp_ARwithin", "hyp_no_sttc_AL", "macro_AL",
                      "macro_ARwithin", "sttc_hyp_ARwithin"]
    assert decision["pass_fit"] == (not failed)
    assert f"42 项判据中有 {len(failed)} 项未通过" in doc
    if failed:
        assert "、".join(f"`{k}`" for k in failed) in doc
    folds = data["folds"]
    for name in ARMS:
        for row, ac in zip(folds[name], folds["AC"], strict=True):
            assert row["chosen"] == ac["chosen"] == [10, 10]
            assert all(row["classes"][k] == ac["classes"][k] for k in ("NORM", "MI", "CD"))
    for name in ("ARbase", "ARwithin", "ARshift"):
        delta = [(a["macro"]["auroc"] - b["macro"]["auroc"])*1e6
                 for a, b in zip(folds["AR"], folds[name], strict=True)]
        assert "、".join(f"{x:+.2f}" for x in delta) in doc


def test_threshold_cohorts_and_two_endpoint_sensitivity():
    cases, history = map(_read, ("replicate_cases", "replicate_history"))
    doc = (PUBLIC / "replicate_research.md").read_text(encoding="utf8").replace("−", "-")
    for g, controls, expected in (
        ("STTC_MI", [-53, -98], [140, 52, 64, 48, 175]),
        ("HYP_no_STTC", [-235, 173], [322, -193, -125, -23, -83]),
    ):
        rows = cases["groups"][g]["folds"]
        net = [r["arms"]["ARbase"]["loss"] - r["arms"]["AR"]["loss"] for r in rows]
        assert net == expected
        assert [sum(r["arms"][k]["loss"] - r["arms"]["AR"]["loss"] for r in rows)
                for k in ("ARwithin", "ARshift")] == controls
        assert "、".join(map(_net, net)) in doc
        for field, caption in (("fn", "漏报"), ("fp", "误报")):
            old, new = [sum(r["arms"][k][field] for r in rows) for k in ("ARbase", "AR")]
            assert f"{caption} {old} → {new}" in doc
    for pool, n in (("new_fn", 43), ("recovered_fn", 11)):
        rows = [f[pool] for f in cases["tracked"]["folds"]]
        assert sum(r["AR"]["tp"] + r["AR"]["fn"] for r in rows) == n
        a, b = [sum(r[k]["tp"] for r in rows) for k in ("ARbase", "AR")]
        both = sum(r["AR"]["both_tp_with_ARbase"] for r in rows)
        assert f"{n} 条中，AL 命中 {a} 条，AR 命中 {b} 条，共同命中 {both} 条" in doc
    panel = history["by_support"]["11"]
    assert panel["total"]["positive"] == 227
    assert [r["vs_al"]["net"] for r in panel["folds"]] == [167, -40, -44, -93, -221]
    assert [r["vs_al"]["net"] for r in history["by_support_other"]["11"]["folds"]] == [
        118, -166, -103, 31, 139]
    assert "、".join(_net(r["vs_al"]["net"]) for r in panel["folds"]) in doc
    for prior, net in (("passage_history", -180), ("allocation_history", -56),
                       ("innovation_history", 536)):
        earlier = _read(prior)["by_support"]["11"]
        assert earlier["total"]["vs_al"]["net"] == net
        for a, b in zip(panel["folds"], earlier["folds"], strict=True):
            assert all(a[k] == b[k] for k in ("positive", "negative", "pairs"))


def test_shared_prediction_and_individually_normalized_reconstructions():
    verify = _read("replicate_verify")
    summary = verify["summary"]
    assert [summary[k] for k in ("checked", "direct", "missing", "short", "ac_missing",
                                 "fallback")] == [225, 160, 18, 21, 26, 0]
    assert summary["support"] - summary["short"] == 17033
    assert summary["max_error"] < 1.96e-13
    for side in ("Q", "R"):
        main = summary["energy"]["AR"][side]
        for name in ARMS[:3]:
            block = summary["energy"][name][side]
            pieces = [row["energy"][name][side] for row in verify["folds"]]
            for key in ("raw_prediction2", "raw_reconstruction2", "prediction2", "reconstruction2",
                        "target", "actual", "delta2"):
                assert sum(b[key] for b in pieces) == block[key]
            assert block["eligible_beats"] == 195667
            assert abs(block["actual"] - block["prediction2"] - block["reconstruction2"]) < 2e-10
            assert abs(block["target"] - block["actual"]) < 2e-10
            # Only P is common. Its compressed channel shares a denominator
            # with W, so neither channel's final energy is forced to match.
            assert block["raw_prediction2"] == main["raw_prediction2"]
            assert (block["delta2"] > 0) == (name != "AR")
            for key in ("max_energy_error", "max_shared_error"):
                assert max(b[key] for b in pieces) == block[key] < 2e-10
        within, shifted = [summary["energy"][name][side] for name in ARMS[1:3]]
        assert shifted["raw_reconstruction2"] < .5 * main["raw_reconstruction2"]
        assert shifted["delta2"] > within["delta2"] > 0


def test_replay_accuracy_across_training_partitions():
    replay = _read("replicate_replay")
    assert replay["held_out_records"] == 17072 and replay["arms"] == 7
    assert replay["outer_heads"] == 35 and replay["training_partitions_checked"] == 15
    assert all(replay[key] for key in ("prediction_hashes_match", "selection_and_calibration_match",
                                       "exact_zeros"))
    assert set(replay["all_grid_max_abs_error"]) == {
        "base_AL", "off_AC", "unchanged_outputs", "duplicate_scores", "duplicate_penalty"}
    assert "ridge" in replay["max_abs_error"]
    for field, result in (("controls", "all_grid_max_abs_error"), ("max_error", "max_abs_error")):
        for key, value in replay[result].items():
            assert max(row[field][key] for row in replay["partitions"]) == value
            assert 0 <= value < (1e-7 if key == "ridge" else 2e-10)
