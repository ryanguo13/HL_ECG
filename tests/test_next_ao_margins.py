"""Synthetic AO score identities and public grouped-fit reconciliation only."""
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl import ao_margins as m
from scripts.next_hl.order_ledger import _read


def test_physical_columns_include_rms_and_do_not_mix_prediction_and_error():
    np.testing.assert_array_equal(np.sort(np.concatenate(m.COLUMNS)), np.arange(336))
    assert [len(s) for s in m.COLUMNS] == [90, 6, 90, 6, 66, 6, 66, 6]
    x = np.arange(3*336).reshape(3, 336).astype(float)
    w = np.column_stack((np.arange(336), np.arange(336)[::-1]))
    result = m._parts(x, w)
    np.testing.assert_array_equal(result.sum(2), x @ w)
    for side, a in enumerate((slice(0, 192), slice(192, 336))):
        values = (x[:, a, None]*w[None, a]).reshape(3, -1, 2, 6, 2)
        for channel in (0, 1):
            j = side*4+channel*2
            np.testing.assert_array_equal(result[:, :, j], values[:, :-1, channel].sum((1, 2)))
            np.testing.assert_array_equal(result[:, :, j+1], values[:, -1, channel].sum(1))
    with pytest.raises(ValueError):
        m._parts(x[:, :-1], w)


@pytest.mark.parametrize("name,keep", (("AO", m.FULL), ("AOq", m.FULL[:192]),
                                       ("AOr", m.FULL[192:]), ("AObase", m.FULL[:0])))
def test_compact_heads_expand_by_physical_side(name, keep):
    w = np.ones((4646+len(keep), 2))
    w[2711:3671] = 0
    w[4007:-639] = (keep+1)[:, None]
    old, extra = m._weights(name, w, np.full(3350, .5))
    assert (old[:3350] == 2).all() and (old[3350:] == 1).all()
    expected = np.zeros((336, 2))
    expected[keep] = (keep+1)[:, None]
    np.testing.assert_array_equal(extra, expected)
    with pytest.raises(ValueError, match="constant-column"):
        m._weights(name, w, np.zeros(3350))
    w[2711, 0] = 1
    with pytest.raises(ValueError, match="MI-only"):
        m._weights(name, w, np.ones(3350))


def test_control_displacements_and_fallback():
    x = np.zeros((3, 672))
    x[0, [342, 534]] = .5
    x[1, [336, 528]] = .25
    data = dict(AO=x, AOshift=-x, AOsort=x.copy(), AObase=x[:, :336])
    data["AOsort"][0, [342, 354]] = 0, .5
    stats = np.zeros((3, 3, 2, 10))
    stats[:, :, :, 0] = np.array([5, 6, 3])[:, None, None]
    stats[2, :, :, 1] = 1
    stats[:2, 1, :, 5] = np.array([1, .25])[:, None]
    stats[0, 2, 0, 5] = .5
    lengths, summary = m._geometry(data, stats)
    np.testing.assert_array_equal(lengths, [[.5, .5], [.25, .25], [0, 0]])
    assert sum(summary["AOshift"]["delta2"]) == 2.5
    assert summary["AOsort"]["delta2"] == [0, 0, .5, 0, 0, 0, 0, 0]
    data["AOsort"][1, 336] = -.25
    with pytest.raises(ValueError, match="predictions or RMS"):
        m._geometry(data, stats)
    stats[2, 0, 0, :2] = [5, 0]
    with pytest.raises(ValueError, match="support"):
        m._geometry(data, stats)


def test_fixed_switch_keeps_other_inputs_at_each_head():
    truth = np.array([True, False])
    before, after = np.array([-.5, 0.]), np.array([2., 0.])
    delta = np.zeros((2, 8, 2))
    delta[0, 0] = [2., 1.]
    delta[0, 7] = [1., -.5]
    result = m._switch(truth, before, after, delta)
    assert result["both"] == [1, .5]
    assert result["P"] == result["time"] == result["Q"] == [.5, 1]
    assert result["E"] == result["rms"] == result["R"] == [0, 0]


def test_half_ties_follow_the_same_control_layer_and_both_support_bits():
    truth = np.array([True, True, False, False, False])
    present = np.array([False, True, False, False, True])
    start = np.array([1., 0., 1., 0., 1.])
    end = np.array([0., 1., 1., 1., 0.])
    controls = (np.array([1., 0., 0., 1., 2.]), np.array([2., 1., 1., 0., 0.]))
    d = np.zeros((len(truth), 16))
    d[:, 0], d[:, 8] = 2*(end-start), start-end
    rows = m._flips(truth, start, end, d, present, controls)
    for bits in m.SUPPORT:
        for field in ("controls", "support"):
            expected = {"repair": 0, "new": 0}
            for p, n, cmp in product((0, 1), (2, 3, 4), (np.less, np.less_equal)):
                old, new, shift, sort = (cmp(a[p], a[n]) for a in (start, end, *controls))
                cell = (shift != old, sort != old) if field == "controls" else (present[p], present[n])
                if old != new and "".join(str(int(v)) for v in cell) == bits:
                    expected["new" if new else "repair"] += .5
            for key, n in expected.items():
                row = rows[field][bits][key]
                assert row["n"] == row["opposite"] == n
                assert sum(row["sums"][:-1]) == row["sums"][-1]
    assert sum(r["pairs"] for r in rows["support"].values()) == 6
    same = m._flips(truth, start, start, np.zeros_like(d), present)
    assert "controls" not in same and same["all"]["new"]["n"] == 0


@pytest.fixture(scope="module")
def audit():
    return _read("ao_margins")


def test_public_layout_and_replay(audit):
    assert audit["split"] == "fit" and audit["n"] == 17072 and audit["supported"] == 17033
    assert audit["grid"] == list(m.CELL) and audit["terms"] == list(m.TERMS)
    assert audit["channels"] == list(m.CHANNELS) and audit["detail"] == list(m.DETAIL)
    geom = audit["geometry"]
    assert sum(geom["AO"]["delta2"]) == 0
    for name, expected in (("AOshift", [581.74, 1371.23]), ("AOsort", [3233.38, 5580.96])):
        assert geom[name]["length_error"] < m.ATOL
        d = np.array(geom[name]["delta2"]).reshape(2, 4)
        np.testing.assert_allclose(d.sum(1), expected, atol=.005, rtol=0)
        if name == "AOsort":
            assert not d[:, [0, 1, 3]].any()
    assert sum(r["held"] for r in audit["partitions"]) == audit["n"]
    assert sum(r["missing_i"] for r in audit["partitions"]) == 18
    assert sum(r["missing_ac"] for r in audit["partitions"]) == 26
    for i, row in enumerate(audit["partitions"]):
        assert row["outer"] == i and row["train"]+row["held"] == audit["n"]
        assert max(row["errors"].values()) < m.ATOL
        for name, s in row["sharing"].items():
            for item in (s, s["with_kept"]) if "with_kept" in s else (s,):
                assert item["normal"] < 1.e-7 and item["energy_error"] < m.ATOL
                assert np.asarray(item["by_old"]).shape == (2, 8 if item is s else 9)
                np.testing.assert_allclose(np.sum(item["by_old"], axis=1), item["shared"], atol=1e-12, rtol=0)


@pytest.mark.parametrize("group", m.GROUPS)
def test_public_fold_balance(audit, group):
    rows = audit["groups"][group]
    assert len(rows) == 5
    for row in rows:
        assert row["positive"]*row["negative"] == row["pairs"]
        for end, start in m.COMPARISONS:
            d = row["comparisons"][end+"-"+start]
            assert len(d["contributions"]) == 10
            assert abs(sum(d["contributions"])-d["net"]) < 1e-6
            if end in m.CONTROLS:
                for which in ("fixed_input", "fixed_uniform"):
                    switches = d[which]
                    assert set(switches) == set(m.SUBSETS)
                    if end == "AOsort":
                        assert switches["both"] == switches["E"] == switches["time"]
                        assert switches["P"] == switches["rms"] == [0, 0]
            if end not in ("AO", "AOq"):
                continue
            for field, count in (("channel", 5), ("detail", 9)):
                assert len(d[field]) == count and abs(sum(d[field])-d["net"]) < 1e-6
            f = d["flips"]
            assert sum(r["pairs"] for r in f["support"].values()) == row["pairs"]
            assert f["all"]["repair"]["n"]-f["all"]["new"]["n"] == d["net"]
            for key in ("repair", "new"):
                actual = f["all"][key]
                assert len(actual["sums"]) == 18 and actual["opposite"] <= actual["n"]
                assert abs(sum(actual["sums"][:-1])-actual["sums"][-1]) < 1e-9
                for field in ("support", "controls") if end == "AO" else ("support",):
                    assert sum(s[key]["n"] for s in f[field].values()) == actual["n"]
                    np.testing.assert_allclose(np.sum([s[key]["sums"] for s in f[field].values()], axis=0),
                                               actual["sums"], atol=1e-9, rtol=0)
        for name, k in zip(m.DELETIONS, ("Q", "R", "both"), strict=True):
            d = row["deletion"][name]
            assert d["fixed"] == row["fixed_drop"][k]
            for field in ("fixed", "refit"):
                wins, losses = np.add(d["both"], d[field+"_only"])
                assert wins-losses == d[field]
            key = "AO-AObase" if name == "AObase" else name+"-AO"
            assert d["refit"] == row["comparisons"][key]["net"]*(-1 if name == "AObase" else 1)


def test_public_four_groups_support_and_control_intersections(audit):
    groups = audit["groups"]
    prior, history = _read("innovation_cases"), _read("innovation_history")
    for i in range(5):
        whole = groups["HYP_no_STTC"][i]
        cells = [groups["HYP_no_STTC_"+k][i] for k in m.cases.STRATA]
        assert sum(r["positive"] for r in cells) == whole["positive"]
        assert all(r["negative"] == whole["negative"] for r in cells)
        for key in whole["comparisons"]:
            ds = [r["comparisons"][key] for r in cells]
            assert sum(r["net"] for r in ds) == whole["comparisons"][key]["net"]
            np.testing.assert_allclose(np.sum([r["contributions"] for r in ds], axis=0),
                                       whole["comparisons"][key]["contributions"], atol=1e-6, rtol=0)
        for k, cell in zip(m.cases.STRATA, cells, strict=True):
            ref = prior["hyp_no_sttc_by_positive"][k]["folds"][i]
            assert ref["vs"]["AObase"]["net"] == cell["comparisons"]["AO-AObase"]["net"]
        m._check_support(cells[1], history, i)
        for group in m.GROUPS[:2]:
            panel = prior["groups"][group]["patterns"][i]["rank2"]
            idx = [prior["models"].index(k) for k in ("AObase", "AO", *m.CONTROLS)]
            result = groups[group][i]["comparisons"]["AO-AObase"]["flips"]["controls"]
            for key, keyrow in result.items():
                expected = {"repair": 0, "new": 0}
                for bits, n in panel.items():
                    old, new, a, b = (bits[j] for j in idx)
                    if old != new and f"{int(a != old)}{int(b != old)}" == key:
                        expected["repair" if old == "1" else "new"] += n/2
                assert {k: keyrow[k]["n"] for k in expected} == expected


def test_report_numeric_tables(audit):
    path = Path(__file__).resolve().parents[1] / "arena/next/ao_margins.md"
    tables = []
    for paragraph in path.read_text(encoding="utf-8").split("\n\n"):
        if paragraph.startswith("|"):
            tables.append([[s.strip() for s in line.strip("|").split("|")] for line in paragraph.splitlines()[2:]])
    sizes, deletes, overlap, channels, detail, old, controls, swaps, support = tables

    def check(row, expected, skip=1):
        actual = [float(x.replace(",", "").replace("−", "-")) for cell in row[skip:]
                  for x in cell.split(" / ") if x != "无配对"]
        np.testing.assert_allclose(actual, expected, atol=.005001, rtol=0)

    for i, group in enumerate(m.GROUPS):
        rows = audit["groups"][group]
        add = [r["comparisons"]["AO-AObase"] for r in rows]
        drop = [r["comparisons"]["AOq-AO"] for r in rows]
        den = np.array([r["pairs"] for r in rows])
        check(sizes[i], [sum(r[k] for r in rows) for k in ("positive", "negative")]+[*den, den.sum()])
        check(deletes[i], [sum(x["net"] for x in add),
                           *(sum(r["fixed_drop"][k] for r in rows) for k in ("Q", "R", "both")),
                           *(sum(r["deletion"][k]["refit"] for r in rows) for k in ("AOr", "AOq")),
                           *(x["net"] for x in drop)])
        check(overlap[i], [v for key in ("both", "fixed_only", "refit_only")
                           for v in np.sum([r["deletion"]["AOq"][key] for r in rows], axis=0)])
        for table, field, comparisons in ((channels, "channel", add), (detail, "detail", add),
                                          (old, "contributions", drop)):
            values = np.mean(np.array([x[field] for x in comparisons])/den[:, None], axis=0)*1e6
            check(table[i], [*values, values.sum()] if field != "detail" else values)

        def net(items, field, key):
            cells = [v["flips"][field][key] for v in items]
            return sum(c["repair"]["n"]-c["new"]["n"] for c in cells)

        check(controls[i], [net(add, "controls", k) for k in ("00", "10", "01", "11")])
        check(support[i], [net(items, "support", k) for k in m.SUPPORT
                           if sum(x["flips"]["support"][k]["pairs"] for x in add) for items in (add, drop)])
    for i, (group, arm) in enumerate(product((m.GROUPS[0], m.GROUPS[1], m.GROUPS[3]), m.CONTROLS)):
        rows = [r["comparisons"][arm+"-AO"] for r in audit["groups"][group]]
        vals = [v for field, k in (("fixed_input", "P"), ("fixed_input", "E"),
                                   ("fixed_input", "both"), ("fixed_uniform", "both"))
                for v in np.sum([r[field][k] for r in rows], axis=0)]
        check(swaps[i], [*vals, sum(r["net"] for r in rows)], skip=2)
