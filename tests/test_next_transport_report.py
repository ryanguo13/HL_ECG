"""Rebuild the AN report from public grouped-fit releases only."""

import csv
from collections import Counter
from math import isclose
from statistics import mean

from scripts.next_hl import transport
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


GROUPS = ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD")
BASE = "ANbase"
DOC = PUBLIC / "transport_research.md"


def _counts(*values):
    return " / ".join(f"{v:,.0f}" if v % 1 == 0 else f"{v:,.1f}" for v in values)


def _net(x):
    return ("+" if x > 0 else "") + _counts(x)


def _intersections(cases, group):
    """From AL's ranking, which AN flips also occur with wrong leads or centroid-only graphs?"""
    indices = [cases["models"].index(k) for k in (BASE, "AN", "ANturn", "ANflat")]
    bins = [[0, 0] for _ in range(4)]
    for row in cases["groups"][group]["patterns"]:
        for bits, mass in row["rank2"].items():
            al, an, turn, flat = (int(bits[i]) for i in indices)
            if al != an:
                bins[2*(turn ^ al) + (flat ^ al)][an] += mass / 2
    change = cases["groups"][group]["total"]["arms"]["AN"]["vs"][BASE]
    assert [sum(col) for col in zip(*bins)] == [change["fixed"], change["introduced"]]
    return [group, *[_counts(*b) for b in bins], _net(change["fixed"]-change["introduced"])]


def _benchmarks(data, groups):
    """Positive means better for AN, including the two within-group loss rates."""
    result = []
    for ref, label, floor, required in (("T", "T", .001, 4), ("AC", "AC", .0001, 3),
                                        (BASE, "AL", .0001, 3)):
        rows = list(zip(data["folds"]["AN"], data["folds"][ref], strict=True))
        delta = [r["macro"]["auroc"]-b["macro"]["auroc"] for r, b in rows]
        by = [mean(r["classes"][c]["auroc"]-b["classes"][c]["auroc"] for r, b in rows)
              for c in ("MI", "STTC", "HYP")]
        rates = [mean((r["arms"][ref]["loss"]-r["arms"]["AN"]["loss"])/r["pairs"]
                      for r in groups[g]["folds"]) for g in GROUPS[:2]]
        result.append([label, f"+{floor:.5f}", f"{mean(delta):+.8f}",
                       f"{sum(d > 0 for d in delta)} / {required}",
                       *[f"{x*1e6:+.2f}" for x in (*by, *rates)]])
    return result


def _mechanisms(data):
    result = []
    for name in transport.NAMES:
        rows = data["folds"][name]
        grid = data["matched_grid"]["folds"][name]
        actual = mean(r["classes"][c]["auroc"] for r in rows for c in ("STTC", "HYP"))
        fixed = mean(r[c] for r in grid for c in ("STTC", "HYP"))
        delta = mean(a["macro"]["auroc"]-b["macro"]["auroc"]
                     for a, b in zip(data["folds"]["AN"], rows, strict=True))
        result.append([name, f"{actual:.8f}", f"{fixed:.8f}", f"{delta*1e6:+.3f}"])
    return result


def _evidence(verification, deploy):
    graph, sizes = [], []
    for side in ("Q", "R"):
        rows = verification["folds"]
        edge = [sum(r["graphs"][side][k] for r in rows) for k in ("weight", "flat_weight")]
        target = sum(r["energy"]["AN"][side]["actual"] for r in rows)
        controls = []
        for name in ("ANturn", "ANflat"):
            changed = sum(r["perturbations"][name][side.lower()+"_changed"] for r in rows)
            distance = sum(r["energy"][name][side]["delta2"] for r in rows)
            assert isclose(distance, sum(r["perturbations"][name][side.lower()+"_rms_distance"]**2
                                         * r["support"] for r in rows), abs_tol=2e-10)
            controls.extend([_counts(changed), f"{distance:,.2f}"])
        graph.append([side, *[f"{x:,.2f}" for x in (*edge, target)], *controls])
    for name in transport.NAMES:
        folds = deploy["arms"][name]["folds"]
        size = max(sum(r[k+"_bytes"] for k in ("inference", "weights", "thresholds")) for r in folds)
        assert size == deploy["arms"][name]["max_deployment_bytes"] < 64*1024**2
        sizes.append([name, _counts(size), f"{mean(r['cpu_p95_ms'] for r in folds):.2f}"])
    return graph, sizes


def _tables(data, cases, history, verification, deploy):
    scores, comparisons, deletion, intersection, strata, reversals = [], [], [], [], [], []
    groups = cases["groups"]
    for name in (*transport.REFS, *transport.NAMES):
        rows = data["folds"][name]
        auc = mean(r["macro"]["auroc"] for r in rows)
        classes = [mean(r["classes"][k]["auroc"] for r in rows) for k in ("STTC", "HYP")]
        rates = [mean(r["arms"][name]["loss"]/r["pairs"] for r in groups[g]["folds"])
                 for g in GROUPS[:2]]
        scores.append([name, *[f"{x:.8f}" for x in (auc, *classes)], *[f"{x:.5%}" for x in rates]])
    for group in (*GROUPS, "MI_only", "MI_norm", "MI_only_HYP_neg", "MI_other_rest"):
        total = groups[group]["total"]
        arms = total["arms"]
        an = arms["AN"]["vs"]
        refs = (*transport.REFS, BASE) if group in GROUPS[:2] else (BASE,)
        for ref in refs:
            v = an[ref]
            comparisons.append([group, "AL" if ref == BASE else ref, _counts(v["fixed"], v["introduced"]),
                                _counts(v["shared"]), _net(v["fixed"]-v["introduced"]),
                                _counts(v["wins"], v["losses"]), _counts(v["both_wrong"])])
        if group not in GROUPS:
            continue
        retained, extra = [], []
        for name in ("ANr", "ANq", BASE, "ANoff"):
            v = arms[name]["vs"]["AN"]
            extra.append(_net(v["introduced"]-v["fixed"]))
            if name in ("ANr", "ANq"):
                kept = total["base_to_an"]["fixed"][name]["correct"]
                assert kept == v["retained_over_ANbase"]
                retained.append(_counts(kept))
        deletion.append([group, _counts(an[BASE]["fixed"]), *retained, *extra])
        intersection.append(_intersections(cases, group))
    for key in ("00", "01", "10", "11"):
        cell = cases["hyp_no_sttc_by_positive"][key]
        total = cell["total"]
        deltas = [r["vs"][BASE]["net"] for r in cell["folds"]]
        rate = mean(x/r["pairs"] for x, r in zip(deltas, cell["folds"], strict=True))
        strata.append([key, str(total["positive"]), _net(total["vs"]["AC"]["net"]), _net(sum(deltas)),
                       " / ".join(map(_net, deltas)), f"{1e6*rate:+.2f}"])
    for pool, label in (("all", "全部"), ("norm", "单标 NORM")):
        for name in transport.NAMES:
            v = sum((Counter(r[pool]["arms"][name]) for r in history["folds"]), Counter())
            net = v["recovered"] - v["lost"]
            overall = v["fixed"] - v["added"]
            reversals.append([label, name, _counts(v["recovered"], v["lost"]), _net(net),
                              _net(overall-net), _net(overall)])
    return [scores, _benchmarks(data, groups), _mechanisms(data), comparisons, deletion,
            intersection, strata, reversals, *_evidence(verification, deploy)]


def test_report_tables():
    data, cases, history = map(_read, ("grouped_transport", "transport_cases", "transport_history"))
    doc = DOC.read_text(encoding="utf8").replace("−", "-")
    actual = [[[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines()[2:]]
              for part in doc.split("\n\n") if part.startswith("| ")]
    assert actual == _tables(data, cases, history, _read("transport_verify"), _read("deploy_transport"))
    with (PUBLIC / "transport_lineage.csv").open(encoding="utf8", newline="") as f:
        ledger = list(csv.DictReader(f))
    assert [r["arm"] for r in ledger] == list(transport.NAMES)
    for published, score, timing in zip(ledger, actual[0][len(transport.REFS):], actual[-1], strict=True):
        assert published["arm"] == score[0] == timing[0]
        assert isclose(float(published["fit_group_macro_auroc"]), float(score[1]), abs_tol=5.1e-9)
        assert int(published["max_bytes"]) == int(timing[1].replace(",", ""))
        assert abs(float(published["mean_fold_cpu_p95_ms"])-float(timing[2])) < .00501


def test_refitted_al_and_cohorts():
    data, cases, old = map(_read, ("grouped_transport", "transport_cases", "grouped_warp"))
    assert data["decisions"] == {"AN": transport.gate(data, cases)}
    gates = data["decisions"]["AN"]["checks"]
    assert len(gates) == 42
    assert not data["decisions"]["AN"]["pass_fit"]
    assert {k for k, ok in gates.items() if not ok} == {
        "macro_AC", "hyp_no_sttc_AC", "macro_AL", "folds_AL", "hyp_AL", "hyp_no_sttc_AL",
        *(metric + arm for arm in ("ANturn", "ANbase")
          for metric in ("macro_", "sttc_hyp_", "fixed_sttc_hyp_"))}
    assert all(r["chosen"] == [10, 10] for k in ("AC", *transport.NAMES) for r in data["folds"][k])
    doc = DOC.read_text(encoding="utf8")
    assert "5645a73" in doc and "不能确认独立 Tier 3" in doc
    assert f"{sum(not x for x in gates.values())} 项未过" in doc
    assert f"{data['summary']['AN']['auprc']:.8f}" in doc
    assert data["summary"][BASE] == old["summary"]["AL"]
    assert f"{mean(r['classes']['MI']['auroc'] for r in data['folds']['AN']):.8f}" in doc
    for group in ("MI_only", "MI_norm"):
        assert f"{cases['groups'][group]['mean_rate']['AN']:.5%}" in doc
    for a, b in zip(data["folds"][BASE], old["folds"]["AL"], strict=True):
        for field in ("fold", "chosen", "classes", "groups", "macro", "decisions"):
            assert a[field] == b[field]
    previous = _read("warp_cases")
    for key, n in (("new_fn", 43), ("recovered_fn", 11)):
        cohort = cases["tracked"]["total"][key]
        for name in transport.NAMES:
            assert cohort[name]["tp"] + cohort[name]["fn"] == n
        for field in ("tp", "fn"):
            assert cohort[BASE][field] == previous["tracked"]["total"][key]["AL"][field]
    new = cases["tracked"]["total"]["new_fn"]
    shared = new["AN"]["both_tp_with_ANbase"]
    assert f"AL 找回 {new[BASE]['tp']} 条，AN 找回 {new['AN']['tp']} 条" in doc
    assert f"共同找回 {shared} 条" in doc
    recovered = cases["tracked"]["total"]["recovered_fn"]
    assert f"AL 重漏 {recovered[BASE]['fn']} 条，AN 重漏 {recovered['AN']['fn']} 条" in doc
    for group, panel in cases["groups"].items():
        for row, prior in zip(panel["folds"], previous["groups"][group]["folds"], strict=True):
            a, b = row["arms"][BASE], prior["arms"]["AL"]
            for field in ("loss", "ties", "fn", "fp"):
                assert a[field] == b[field]
            for ref in transport.REFS:
                for key in ("fixed", "introduced", "shared", "wins", "losses", "both_wrong"):
                    assert a["vs"][ref][key] == b["vs"][ref][key]


def test_original_235_reversals_and_al_pair_totals():
    """Bind the 'fresh' subset to Gen-23's earlier AL audit, including pure NORM negatives."""
    history, cases, old = map(_read, ("transport_history", "transport_cases", "al_pairs"))
    stratum = cases["hyp_no_sttc_by_positive"]["01"]
    assert stratum["total"]["positive"] == 235
    for now, cell, then in zip(history["folds"], stratum["folds"], old["folds"], strict=True):
        for pool, key in (("all", "HYP_001_0"), ("norm", "HYP_001_norm")):
            assert now[pool]["positive"] == then["HYP"]["positive"][1] == cell["positive"]
            neg = then["HYP"]["negative"]
            assert now[pool]["negative"] == (sum(neg[:4]) if pool == "all" else neg[0])
            fixes, added = then["endpoints"][key]["fresh"][0][4:6]
            for arm in now[pool]["arms"].values():
                assert [2*arm["old_fixed"], 2*arm["old_added"]] == [fixes, added]
        full = now["all"]["arms"]["AN"]
        for a, b in (("fixed", "fixed"), ("added", "introduced"), ("shared", "shared")):
            assert full[a] == cell["vs"][BASE][b]


def test_report_replay_and_deployment():
    replay, deploy, audit = map(_read, ("transport_replay", "deploy_transport", "transport_verify"))
    doc = DOC.read_text(encoding="utf8")
    errors = replay["all_grid_max_abs_error"]
    for k in ("base_AL", "off_AC", "unchanged_outputs", "duplicate_scores", "duplicate_penalty"):
        assert errors[k] == max(r["controls"][k] for r in replay["partitions"]) < 2e-10
        assert f"{errors[k]:.3e}" in doc
    assert replay["max_abs_error"]["ridge"] < 1e-7
    assert f"{replay['max_abs_error']['ridge']:.3e}" in doc
    assert deploy["reverse_order_bitwise_equal"] and deploy["cpu_threads"] == 1
    assert deploy["rows_per_fold"] == 32
    summary = audit["summary"]
    assert f"{summary['checked']} 条" in doc and f"{summary['max_error']:.3e}" in doc
    assert f"{summary['support']-summary['short']:,} 条" in doc
    assert f"退化回退 {summary['fallback']} 条" in doc


def test_hyp_deletion_and_fold_concentration():
    history, cases = map(_read, ("transport_history", "transport_cases"))
    doc = DOC.read_text(encoding="utf8")
    totals = {}
    for name in ("AN", "ANq"):
        rows = [r["all"]["arms"][name] for r in history["folds"]]
        fresh = sum(r["recovered"]-r["lost"] for r in rows)
        all_pairs = sum(r["fixed"]-r["added"] for r in rows)
        totals[name] = all_pairs, all_pairs-fresh
    gain, other = [int(q-full) for q, full in zip(totals["ANq"], totals["AN"], strict=True)]
    assert f"净修复的 {gain} 对中，{other} 对来自" in doc
    by_fold = [r["arms"]["AN"]["vs"][BASE] for r in cases["groups"]["HYP_no_STTC"]["folds"]]
    loss = [int(r["introduced"]-r["fixed"]) for r in by_fold]
    assert all(c["folds"][4]["vs"][BASE]["net"] < 0 for c in cases["hyp_no_sttc_by_positive"].values())
    assert f"共净多错 {loss[4]} 对，其余四折合计净多错 {sum(loss[:4])} 对" in doc
