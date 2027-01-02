"""Rebuild the AM report from public grouped-fit releases only."""

from collections import Counter
from statistics import mean

from scripts.next_hl import clock
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


GROUPS = ("STTC_MI", "HYP_no_STTC", "STTC", "HYP", "HYP_CD")
BASE = "AMbase"


def _counts(*values):
    return " / ".join(f"{v:,.0f}" if v % 1 == 0 else f"{v:,.1f}" for v in values)


def _net(x):
    return ("+" if x > 0 else "") + _counts(x)


def _intersections(cases, group):
    """From AL's ranking, which AM flips also occur with wrong leads or unsigned times?"""
    indices = [cases["models"].index(k) for k in (BASE, "AM", "AMturn", "AMabs")]
    bins = [[0, 0] for _ in range(4)]
    for row in cases["groups"][group]["patterns"]:
        for bits, mass in row["rank2"].items():
            al, am, turn, unsigned = (int(bits[i]) for i in indices)
            if al != am:
                bins[2*(turn ^ al) + (unsigned ^ al)][am] += mass / 2
    change = cases["groups"][group]["total"]["arms"]["AM"]["vs"][BASE]
    assert [sum(col) for col in zip(*bins)] == [change["fixed"], change["introduced"]]
    return [group, *[_counts(*b) for b in bins], _net(change["fixed"]-change["introduced"])]


def _tables(data, cases, history):
    scores, comparisons, deletion, intersection, strata, reversals = [], [], [], [], [], []
    groups = cases["groups"]
    for name in (*clock.REFS, *clock.NAMES):
        rows = data["folds"][name]
        auc = mean(r["macro"]["auroc"] for r in rows)
        classes = [mean(r["classes"][k]["auroc"] for r in rows) for k in ("STTC", "HYP")]
        rates = [mean(r["arms"][name]["loss"]/r["pairs"] for r in groups[g]["folds"])
                 for g in GROUPS[:2]]
        scores.append([name, *[f"{x:.8f}" for x in (auc, *classes)], *[f"{x:.5%}" for x in rates]])
    for group in (*GROUPS, "MI_only_HYP_neg", "MI_other_rest"):
        total = groups[group]["total"]
        arms = total["arms"]
        am = arms["AM"]["vs"]
        refs = (*clock.REFS, BASE) if group in GROUPS[:2] else (BASE,)
        for ref in refs:
            v = am[ref]
            comparisons.append([group, "AL" if ref == BASE else ref, _counts(v["fixed"], v["introduced"]),
                                _counts(v["shared"]), _net(v["fixed"]-v["introduced"]),
                                _counts(v["wins"], v["losses"]), _counts(v["both_wrong"])])
        if group not in GROUPS:
            continue
        retained, extra = [], []
        for name in ("AMr", "AMq", BASE, "AMoff"):
            v = arms[name]["vs"]["AM"]
            extra.append(_net(v["introduced"]-v["fixed"]))
            if name in ("AMr", "AMq"):
                kept = total["base_to_am"]["fixed"][name]["correct"]
                assert kept == v["retained_over_AMbase"]
                retained.append(_counts(kept))
        deletion.append([group, _counts(am[BASE]["fixed"]), *retained, *extra])
        intersection.append(_intersections(cases, group))
    for key in ("00", "01", "10", "11"):
        cell = cases["hyp_no_sttc_by_positive"][key]
        total = cell["total"]
        deltas = [r["vs"][BASE]["net"] for r in cell["folds"]]
        rate = mean(x/r["pairs"] for x, r in zip(deltas, cell["folds"], strict=True))
        strata.append([key, str(total["positive"]), _net(total["vs"]["AC"]["net"]), _net(sum(deltas)),
                       " / ".join(map(_net, deltas)), f"{1e6*rate:+.2f}"])
    for pool, label in (("all", "全部"), ("norm", "单标 NORM")):
        for name in clock.NAMES:
            v = sum((Counter(r[pool]["arms"][name]) for r in history["folds"]), Counter())
            net = v["recovered"] - v["lost"]
            overall = v["fixed"] - v["added"]
            reversals.append([label, name, _counts(v["recovered"], v["lost"]), _net(net),
                              _net(overall-net), _net(overall)])
    return [scores, comparisons, deletion, intersection, strata, reversals]


def test_report_tables():
    data, cases, history = map(_read, ("grouped_clock", "clock_cases", "clock_history"))
    doc = (PUBLIC / "clock_research.md").read_text(encoding="utf8").replace("−", "-")
    actual = [[[c.strip() for c in line.strip("|").split("|")] for line in part.splitlines()[2:]]
              for part in doc.split("\n\n") if part.startswith("| ")]
    assert actual == _tables(data, cases, history)


def test_refitted_al_and_cohorts():
    data, cases, old = map(_read, ("grouped_clock", "clock_cases", "grouped_warp"))
    assert data["decisions"] == {"AM": clock.gate(data, cases)}
    gates = data["decisions"]["AM"]["checks"]
    assert len(gates) == 42
    doc = (PUBLIC / "clock_research.md").read_text(encoding="utf8")
    assert f"{sum(not x for x in gates.values())} 项未过" in doc
    assert f"{data['summary']['AM']['auprc']:.8f}" in doc
    assert data["summary"][BASE] == old["summary"]["AL"]
    for a, b in zip(data["folds"][BASE], old["folds"]["AL"], strict=True):
        for field in ("fold", "chosen", "classes", "groups", "macro", "decisions"):
            assert a[field] == b[field]
    previous = _read("warp_cases")
    for key, n in (("new_fn", 43), ("recovered_fn", 11)):
        cohort = cases["tracked"]["total"][key]
        for name in clock.NAMES:
            assert cohort[name]["tp"] + cohort[name]["fn"] == n
        for field in ("tp", "fn"):
            assert cohort[BASE][field] == previous["tracked"]["total"][key]["AL"][field]
    new = cases["tracked"]["total"]["new_fn"]
    shared = new["AM"]["both_tp_with_AMbase"]
    assert f"AL 找回 {new[BASE]['tp']} 条，AM 找回 {new['AM']['tp']} 条" in doc
    assert f"共同找回 {shared} 条" in doc
    for group, panel in cases["groups"].items():
        for row, prior in zip(panel["folds"], previous["groups"][group]["folds"], strict=True):
            a, b = row["arms"][BASE], prior["arms"]["AL"]
            for field in ("loss", "ties", "fn", "fp"):
                assert a[field] == b[field]
            for ref in clock.REFS:
                for key in ("fixed", "introduced", "shared", "wins", "losses", "both_wrong"):
                    assert a["vs"][ref][key] == b["vs"][ref][key]


def test_original_235_reversals_and_al_pair_totals():
    """Bind the 'fresh' subset to Gen-23's earlier AL audit, including pure NORM negatives."""
    history, cases, old = map(_read, ("clock_history", "clock_cases", "al_pairs"))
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
        full = now["all"]["arms"]["AM"]
        for a, b in (("fixed", "fixed"), ("added", "introduced"), ("shared", "shared")):
            assert full[a] == cell["vs"][BASE][b]


def test_report_replay_and_deployment():
    replay, deploy = map(_read, ("clock_replay", "deploy_clock"))
    doc = (PUBLIC / "clock_research.md").read_text(encoding="utf8")
    errors = replay["all_grid_max_abs_error"]
    assert errors["base_AL"] < 4.62e-14 and errors["off_AC"] < 6.08e-14
    assert errors["unchanged_outputs"] < 6.09e-14
    assert errors["duplicate_scores"] < 2.45e-15 and errors["duplicate_penalty"] < 8e-15
    assert replay["max_abs_error"]["ridge"] < 1.09e-11
    assert deploy["reverse_order_bitwise_equal"] and deploy["cpu_threads"] == 1
    arm = deploy["arms"]["AM"]
    assert f"{arm['max_deployment_bytes']:,} 字节" in doc
    assert f"{mean(r['cpu_p95_ms'] for r in arm['folds']):.2f} 毫秒" in doc
