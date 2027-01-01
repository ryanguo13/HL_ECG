"""Public and synthetic checks for the grouped-fit AJ threshold audit."""

from statistics import mean

import numpy as np
import pytest

from scripts.next_hl.aj_threshold import (
    ARMS, HYP, SPECIAL, _group, _match, _pool, _rank, _read,
)
from scripts.next_hl.split import PUBLIC


def test_half_losses_and_two_endpoint_orders():
    x = np.array([[0, 2], [0, 1], [1, 0]])
    y = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 1]])
    for base in (0, 1):
        def loss(a, b):
            return np.array([[1. if u < v else .5 if u == v else 0. for v in y[b]] for u in x[a]])
        before, after = loss(base, base), loss(2, 2)
        change = before - after
        row = _rank(x, y, base)
        assert row["positive_effect"] == ((before - loss(2, base) + loss(base, 2) - after)/2).sum()
        assert row["net"] == row["positive"]["net"] == row["negative"]["net"] == change.sum()
        assert row["shared"] == np.minimum(before, after).sum()
        assert row["fixed"] == np.maximum(change, 0).sum()
        assert row["introduced"] == np.maximum(-change, 0).sum()
    assert _rank(x[:, :0], y, 0)["positive"]["n"] == 0


def test_common_tiny_pool_inclusive_limits_and_control_independence():
    raw = np.zeros((7, 6, 5))
    pos = np.arange(6) < 3
    p = np.full_like(raw, .5)
    p[1, :3, HYP] = [.05, .051, .05]
    p[0, 2, HYP] = p[2, 3, HYP] = .51
    p[3:, :, HYP] = 1
    raw[2, 0, HYP] = 2
    for base in (0, 1):
        q = _pool(raw, p, HYP, pos, ~pos, base)
        assert q["all"]["pairs"] == 9 and q["tiny"]["pairs"] == 2
        assert q["tiny"]["net"] == 1 and q["tiny"]["positive"]["n"] == 1


def test_strict_cut_and_rank_accounting_with_crossings():
    raw = np.zeros((3, 2, 5))
    raw[2, :, HYP] = [1, 2]
    cuts = np.zeros((3, 5))
    cuts[2, HYP] = 1
    pos = np.array([True, False])
    q = _group(raw, np.zeros_like(raw), cuts, HYP, pos, ~pos, 0, None)
    assert q["by_positive"]["00"] == dict(n=1, net=-.5)
    assert q["bands"]["crossing"] == -.5
    assert q["corners"]["mean_score_effect"] == dict(fn=-.5, fp=1)
    assert q["corners"]["mean_cut_effect"] == dict(fn=.5, fp=0)
    with pytest.raises(ValueError, match="support"):
        _group(raw, np.zeros_like(raw), cuts, HYP, pos, pos, 0, None)


def test_matching_no_reuse_maximum_exact_coverage_and_empty_pool():
    x = np.array([.3, .2, .1, .19, .18, -.7])
    left, right = np.arange(6) < 3, np.arange(6) >= 3
    labels = np.array([[0], [0], [1], [0], [1], [1]])
    i, j, d = _match(x, left, right, labels)
    assert i.tolist() == [1, 2] and j.tolist() == [3, 4]
    np.testing.assert_allclose(d, [.01, .08])
    assert len(_match(x, left, np.zeros(6, bool))[0]) == 0
    i, j, d = _match(x, left, right)
    assert np.all(np.diff(x[i]) > 0) and np.all(np.diff(x[j]) > 0)
    assert len(set(j)) == 3
    with pytest.raises(ValueError, match="match itself"):
        _match(x, left, left)


@pytest.fixture(scope="module")
def public():
    return _read("aj_threshold"), _read("steady_cases")


@pytest.mark.parametrize("base", ARMS[:2])
@pytest.mark.parametrize("g", ("HYP", "HYP_no_STTC", SPECIAL, "HYP_CD", "STTC", "STTC_MI"))
def test_folds_decisions_extremes_and_released_ranks(public, base, g):
    data, release = public
    folds = data["comparisons"][base]
    assert len(folds) == 5
    for i, f in enumerate(folds):
        r = f["groups"][g]
        c, full = r["corners"], r["all"]
        for outcome in ("fn", "fp"):
            assert c["mean_score_effect"][outcome] == (
                c["score_only"][outcome]-c["old"][outcome]+c["new"][outcome]-c["cut_only"][outcome])/2
            assert c["mean_cut_effect"][outcome] + c["mean_score_effect"][outcome] == (
                c["new"][outcome] - c["old"][outcome])
        assert sum(v["n"] for v in r["by_positive"].values()) == full["positive"]["n"]
        assert sum(v["net"] for v in r["by_positive"].values()) == full["net"]
        assert r["bands"]["opposite"] == 0
        assert sum(r["bands"][k] for k in ("low", "high", "crossing")) == full["net"]
        for key in ("all", "tiny"):
            a = r[key]
            assert a["pairs"] == a["positive"]["n"]*a["negative"]["n"]
            assert a["net"] == a["fixed"] - a["introduced"]
            for side in ("positive", "negative"):
                e = a[side]
                assert e["n"] == data["comparisons"]["AC"][i]["groups"][g][key][side]["n"]
                assert e["net"] == e["gain"] + e["damage"] == a["net"]
                assert e["better"] + e["worse"] <= e["n"]
            for k in ("pairs", "fixed", "introduced", "shared"):
                assert a[k] <= full[k]
            if g in f["cells"]:
                for k in ("pairs", "fixed", "introduced", "shared", "positive_effect"):
                    assert sum(v[key][k] for v in f["cells"][g].values()) == a[k]
        if g == SPECIAL:
            ref = release["hyp_no_sttc_by_positive"]["01"]["folds"][i]
            assert full["negative"]["n"] == f["groups"]["HYP_no_STTC"]["all"]["negative"]["n"]
            assert all(full[k] == v for k, v in ref["vs"][base].items())
            continue
        panel = release["groups"][g]
        row = panel["folds"][i]
        assert full["pairs"] == row["pairs"]
        for key, name in (("old", base), ("new", "AJ")):
            assert c[key] == {k: row["arms"][name][k] for k in ("fn", "fp")}
        a, b = [release["models"].index(name) for name in (base, "AJ")]
        for key, code in (("fixed", "10"), ("introduced", "01"), ("shared", "11")):
            assert 2*full[key] == sum(n for bits, n in panel["patterns"][i]["rank2"].items()
                                      if bits[a]+bits[b] == code)
        if g in ("STTC_MI", "HYP_no_STTC"):
            target, digits = ("STTC", "11") if g == "STTC_MI" else ("HYP", "00")
            for key in ("all", "tiny"):
                assert r[key] == f["cells"][target][digits][key]


def test_historical_intersection_and_matched_negative_support(public):
    data, release = public
    assert data["arms"] == list(ARMS)
    slots = [release["models"].index(k) for k in ARMS]
    for i, f in enumerate(data["comparisons"]["AJsame"]):
        h = f["history"]
        for cohort, key in (("history43", "new_fn"), ("history11", "recovered_fn")):
            hist = release["tracked"]["patterns"][i][key]
            assert h[cohort]["n"] == sum(hist.values())
            assert h[cohort]["hits"] == [sum(n for b, n in hist.items() if b[j] == "0") for j in slots]
        parts = ("retained", "extra", "still_missed", "dropped")
        for k, bits in zip(parts, ("00", "10", "11", "01"), strict=True):
            hist = release["tracked"]["patterns"][i]["new_fn"]
            assert h[k]["n"] == sum(n for b, n in hist.items() if b[slots[1]]+b[slots[2]] == bits)
        assert h["extra"]["n"] == f["groups"]["HYP_no_STTC"]["by_positive"]["01"]["n"]
        assert h["extra"]["fn"]["mean_cut_effect"] == h["dropped"]["n"] == 0
        for pool in ("no_sttc", "with_sttc", "as_sttc_negative"):
            for k in h["history43"][pool]:
                assert sum(h[p][pool][k] for p in parts) == h["history43"][pool][k]
        for pool in ("no_sttc", "with_sttc"):
            assert h["extra"][pool]["pairs"] == h["historic"][pool]["pairs"] == h["expanded_exact"][pool]["pairs"]
            assert h["historic_exact"][pool]["pairs"] == h["historic_exact_anchors"][pool]["pairs"]
    for key, r in data["proximity"].items():
        if key in data["matches"]:
            m = data["matches"][key]
            assert m["n"] == r["n"] and m["gap"] <= r["n"] * m["max_gap"]
            if "exact" in key:
                assert m["same_labels"] == r["n"]
        np.testing.assert_allclose(r["margin"][2] - np.array(r["margin"][:2]),
                                   np.array(r["raw_change"]) - r["cut_change"], atol=1e-14)
    assert data["matches"]["historic_exact"]["n"] == 3
    assert data["proximity"]["expanded_exact"]["in_historic_match"] == 1


def test_report_tables(public):
    data, _ = public
    report = (PUBLIC / "aj_threshold.md").read_text(encoding="utf-8")
    folds = data["comparisons"]
    labels = {"HYP": "HYP", "无 STTC 的 HYP": "HYP_no_STTC", "235 条子组": SPECIAL,
              "STTC": "STTC", "伴 MI 的 STTC": "STTC_MI"}
    history = {"两头都找回": "retained", "仅 AJ 找回": "extra", "两头都漏报": "still_missed", "合计": "history43"}
    matched = {"额外找回": "extra", "历史近分对照": "historic", "扩大后同标签对照": "expanded_exact",
               "历史内可匹配的找回者": "historic_exact_anchors", "历史内同标签对照": "historic_exact"}
    count = 0
    for line in report.splitlines():
        if not line.startswith("| "):
            continue
        cells = [q.strip().replace("−", "-").replace(",", "") for q in line.split("|")[1:-1]]
        a, b = cells[:2]
        if a in history:
            for i, base in enumerate(ARMS[:2]):
                rows = [f["history"][history[a]] for f in folds[base]]
                assert int(b) == sum(r["n"] for r in rows)
                assert list(map(int, cells[2].split("/"))) == [sum(r["hits"][j] for r in rows) for j in range(3)]
                assert list(map(int, cells[i+3].split("/"))) == [
                    sum(r[k]["net"] for r in rows) for k in ("no_sttc", "with_sttc")]
        elif a in matched:
            key = matched[a]
            r = data["proximity"][key]
            assert int(b) == r["n"]
            assert list(map(float, cells[2:5])) == pytest.approx(
                [r["margin"][1], r["raw_change"][1], r["margin"][2]], abs=.5e-6)
            rows = [f["history"][key]["no_sttc"] for f in folds["AJsame"]]
            assert list(map(int, cells[5].split("/"))) == [
                sum(t[k] for t in rows) for k in ("fixed", "introduced")]
            assert int(cells[6]) == sum(t["net"] for t in rows)
        elif a in ("HYP", "STTC"):
            for i, base in enumerate(ARMS[:2]):
                rows = [f["cells"][a][b] for f in folds[base]]
                assert list(map(int, cells[2:4])) == [sum(r[k]["pairs"] for r in rows) for k in ("all", "tiny")]
                v, z = [int(sum(r[k]["net"] for r in rows)) for k in ("all", "tiny")]
                assert cells[4+2*i] == f"{v:+d}（{z:+d}）"
                rates = [f["cells"][a][b]["all"]["net"]/f["groups"][a]["all"]["pairs"] for f in folds[base]]
                assert cells[5+2*i] == f"{1e6*mean(rates):+.2f}"
        elif a.isdigit():
            r = folds["AJsame"][int(a)]["groups"][SPECIAL]
            v = r["all"]
            assert list(map(int, b.split("/"))) == [v["positive"]["n"], v["negative"]["n"]]
            low = v["positive"]["lowest"]
            assert list(map(int, cells[2:])) == [v["net"], r["tiny"]["net"], low, v["net"]-low]
        elif a in folds:
            rows = [f["groups"][labels[b]]["corners"] for f in folds[a]]
            for k, value in zip(("old", "score_only", "cut_only", "new", "mean_score_effect",
                                 "mean_cut_effect"), cells[2:], strict=True):
                assert list(map(float, value.split("/"))) == [sum(r[k][m] for r in rows) for m in ("fn", "fp")]
        else:
            continue
        count += 1
    assert count == 32
