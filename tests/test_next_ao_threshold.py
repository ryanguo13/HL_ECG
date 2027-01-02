"""Synthetic and public grouped-fit checks for the AO endpoint review."""
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl import ao_threshold as a
from scripts.next_hl.order_ledger import _read


def net(x):
    return x[-2] - x[-1]


def test_incident_half_ties_and_intersecting_extremes():
    d = np.array([[-1, -2], [-2, 2]], dtype=np.int8)
    m = np.array([True, False])
    r = a._incident(d, m, ~m, ~m, m)
    assert r["counts"] == [1, 2.5]
    assert [net(x) for x in r["shared"]] == [-1, 1, -.5, -1]
    assert [net(x) for x in r["support"]] == [-1, -.5, 1, -1]
    assert r["worst"]["joint"] == -.5 and r["worst"]["remaining"] == 1
    assert r["best"]["joint"] == 1 and r["best"]["remaining"] == -.5
    assert r["best"]["shared"] == [False, True]
    assert "best" not in a._incident(d[:0], m[:0], m, m[:0], m)
    with pytest.raises(ValueError):
        a._incident(d, m, ~m, m[:0], m)


def test_shared_extremum_tie_and_strict_cut():
    m = np.array([False, True])
    r = a._incident(np.zeros((2, 2)), ~m, m, m, m)
    assert r["worst"]["shared"] == r["best"]["shared"] == [True, False]
    assert a._strict(m, np.array([.5, .5]), np.array([.6, .6]), .5, .6) == [
        [1, 0], [0, 1], [1, 0], [1, 0]]
    assert a._association(np.array([-1, 0]), np.array([1, -2]))["-+"] == [1, -.5, .5]


@pytest.fixture(scope="module")
def public():
    return tuple(_read(k) for k in ("ao_threshold", "innovation_cases", "an_threshold",
                                      "innovation_history", "transport_cases"))


@pytest.mark.parametrize("i", range(5))
def test_public_pool_partitions_and_shared_endpoints(public, i):
    table, cases, prev, hist, _ = public
    r = table["folds"][i]
    a._check(r, cases, prev["folds"][i], i)
    groups = r["groups"]
    for g, panel in groups.items():
        for name in panel.keys() - {"corners"}:
            pool = panel[name]
            assert pool["pairs"] == pool["positive"] * pool["negative"]
            assert pool["full"]["counts"] == pool["arms"]["AO"]
            for tag in a.STEPS:
                v = pool[tag]
                delta = net(v["counts"])
                for key in ("support", "shared", "decisions"):
                    if key != "decisions" or name == "all":
                        assert np.sum(v[key], axis=0).tolist() == [pool["pairs"], *v["counts"]]
                if pool["pairs"]:
                    for q in ("best", "worst"):
                        extreme = v[q]
                        assert extreme["remaining"] == delta-sum(extreme["net"])+extreme["joint"]
                        assert (extreme["net"][0] * pool["positive"] - delta) * (
                            1 if q == "best" else -1) >= 0
                if g == a.H:
                    parts = [groups[k][name] for k in a.BITS]
                    assert all(v["negative"] == pool["negative"] for v in parts)
                    assert np.sum([x[tag]["counts"] for x in parts], axis=0).tolist() == v["counts"]
                if g == "01" and name == "all":
                    for k, s in zip(a.BITS, v["support"], strict=True):
                        ref = hist["by_support"][k]["folds"][i]
                        ch = ref["vs_al" if tag == "full" else tag]
                        assert s == [ref["pairs"], ch["fixed"], ch["added"]]
                if tag == "drop_r":
                    assert delta == net(pool["arms"]["AOq"])-net(pool["arms"]["AO"])
        if g in a.BITS:
            x = cases["hyp_no_sttc_by_positive"][g]["folds"][i]["vs"][a.BASE]
            assert panel["all"]["full"]["counts"] == [x["fixed"], x["introduced"]]
    for tag in a.STEPS:
        h, s = (groups[g]["all"][tag] for g in (a.H, a.S))
        assert sum(x[2] for x in r["shared"][tag].values()) == net(s["counts"])
        for key in ("vs_an_positive", "vs_an_negative", "negative"):
            count, prev_net, current = np.sum(list(r["contrast"][tag][key].values()), axis=0)
            assert count == groups[a.H]["all"]["positive" if key == "vs_an_positive" else "negative"]
            if key == "negative":
                assert prev_net == net(groups["01"]["all"][tag]["counts"])
                assert current+prev_net == net(h["counts"])
            else:
                assert prev_net == net(prev["folds"][i]["groups"][a.H]["all"][tag]["counts"])
                assert current == net(h["counts"])


@pytest.mark.parametrize("i", range(5))
def test_public_joint_queue_and_costs(public, i):
    table, cases, prev, _, old_cases = public
    for label, cells in table["folds"][i]["queue"].items():
        ao, an = (d["tracked"]["folds"][i][label] for d in (cases, old_cases))
        assert sum(x["n"] for x in cells.values()) == ao["n"] == an["n"]
        for j, k in enumerate(a.HITS):
            ref = (an if k == "AN" else ao)[k]
            hit = [v for mask, v in cells.items() if mask[j] == "1"]
            assert sum(v["n"] for v in hit) == ref["tp"]
            if k != "AN":
                assert sum(v["hits"]["AO"] for v in hit) == ref["both_tp_with_AO"]
        for k in ("AN", "ANq"):
            assert sum(x["hits"][k] for x in cells.values()) == an[k]["tp"]
        for mask, cell in cells.items():
            for tag, (m, n) in a.STEPS.items():
                for j, name in ((0, m), (-1, n)):
                    assert cell["fn"][tag][j] == (mask[a.HITS.index(name)] == "0")*cell["n"]
        for key, ref in prev["folds"][i]["queue"][label].items():
            for role in ("no_sttc", "with_sttc", "as_negative"):
                costs = [x[role] for mask, x in cells.items() if mask.startswith(key)]
                joint = [[x["pairs"], *x["an"], *x["an_drop_r"]] for x in costs]
                assert (np.sum(joint, axis=0).tolist() if joint else [0]*5) == ref[role]
                assert all(net(x["full"])-net(x["an"]) == net(x["vs_an"]) for x in costs)


def test_support_shift_and_two_focus_folds(public):
    rows = public[0]["folds"]
    h = [v["groups"][a.H]["all"] for v in rows]
    assert sum(net(x["full"]["counts"]) for x in h) == 43
    assert sum(net(x["full"]["support"][-1]) for x in h) == -58
    assert h[4]["full"]["best"]["remaining"] == 152
    assert rows[4]["contrast"]["full"]["vs_an_positive"]["-+"] == [25, -486, 441]
    x = rows[2]["unavailable"]["short"]["all"]
    assert x["positive"] == 1
    assert [net(x[t]) for t in ("an", "an_drop_r", "full", "drop_r")] == [-241, 229, 79, -43]
    for key, target in (("new_fn", (14, 22, -2)), ("recovered_fn", (9, -3, 1))):
        q = [(mask, x) for row in rows for mask, x in row["queue"][key].items()]
        assert (sum(x["n"] for mask, x in q if mask[1:3] == "11"),
                *(sum(net(x["no_sttc"][t]) for _, x in q) for t in a.STEPS)) == target


def test_report_counts_denominators_and_equal_fold_weighting(public):
    rows = public[0]["folds"]
    report = Path(__file__).parents[1] / "arena/next/ao_threshold.md"
    content = report.read_text(encoding="utf-8").replace("−", "-").splitlines()
    for name, group in (("伴 MI 的 STTC", a.S), ("无 STTC 的 HYP", a.H),
                        *((k, k) for k in a.BITS)):
        parts = [r["groups"][group] for r in rows]
        pools = [r["all"] for r in parts]
        def change(t):
            return sum(net(p[t]["counts"]) / p["pairs"] for p in pools) * 1e6 / len(rows)
        def summary(pool):
            return " / ".join(f'{int(sum(net(p[t]["counts"]) for p in pool)):+}' for t in a.STEPS)
        counts = [str(sum(p[k] for p in pools)) for k in ("positive", "pairs")]
        support = [p["full"]["support"][3] for p in pools]
        both = " / ".join(f'{int(sum(net(p[t]["support"][3]) for p in pools)):+}' for t in a.STEPS)
        rates = " / ".join(f"{change(t):+.2f}" for t in a.STEPS)
        expected = [name, *counts, summary(pools), str(sum(x[0] for x in support)), both, rates]
        assert "| " + " | ".join(expected) + " |" in content
        tiny = [name]
        for k in ("tiny", "norm", "tiny_norm"):
            cells = [r[k] for r in parts if k in r]
            tiny.append(f'{sum(p["pairs"] for p in cells)} / {summary(cells)}' if cells else "不适用")
        assert "| " + " | ".join(tiny) + " |" in content
