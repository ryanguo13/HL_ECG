"""Reconcile AK thresholds against the earlier low-score pool and released bitmaps."""

from statistics import mean

import numpy as np
import pytest

from scripts.next_hl.ak_threshold import ARMS, BASES, HYP, SPECIAL, _endpoints, _panel, _read
from scripts.next_hl.split import PUBLIC


def test_ak_cannot_select_tiny_endpoints():
    raw = np.zeros((4, 4, 5))
    p = np.full_like(raw, .5)
    p[1, :2, HYP] = [.05, .051]
    p[2, -1, HYP] = .51
    p[3] = 1.
    raw[3, 0, HYP] = 2
    pos = np.arange(4) < 2
    r = _panel(raw, p, np.zeros((4, 5)), pos, ~pos, HYP, pos)
    assert r["tiny"]["crossed"] == [1, 1]
    assert r["tiny"]["AJ"]["fixed"] == .5
    assert r["tiny_norm"]["AC"]["pairs"] == 0
    with pytest.raises(ValueError):
        _panel(raw, p, np.zeros((4, 5)), pos, pos, HYP, None)


def test_opposite_rank_changes_same_positive():
    x = np.array([[1], [1], [0], [2]])
    r = _endpoints(x, np.array([[.5, 1.5]] * 4))
    assert r["positive"]["lost"]["aj"] == -1
    assert r["positive"]["lost"]["ak"] == 1
    assert r["negative"]["lost"]["ak"] == 0
    assert r["AJ"]["net"] == 2


@pytest.fixture(scope="module")
def folds():
    data = _read("ak_threshold")
    assert data["arms"] == list(ARMS)
    assert len(data["folds"]) == 5
    return data["folds"]


@pytest.mark.parametrize("g", ("HYP", "HYP_no_STTC", SPECIAL, "STTC", "STTC_MI"))
def test_fixed_pools_and_signed_changes(folds, g):
    old = _read("aj_threshold")["comparisons"]["AJsame"]
    for i, f in enumerate(folds):
        for pool, r in f["groups"][g].items():
            if pool == "corners":
                for c in r.values():
                    for key in ("fn", "fp"):
                        assert c["mean_score_effect"][key] + c["mean_cut_effect"][key] == (
                            c["new"][key] - c["old"][key])
                continue
            same = r["AKsame"]
            for side in ("positive", "negative"):
                assert sum(t["n"] for t in r[side].values()) == same[side]["n"]
                assert sum(t["ak"] for t in r[side].values()) == same["net"]
                assert sum(t["aj"] for t in r[side].values()) == same["net"] - r["AJ"]["net"]
                if pool in ("all", "tiny"):
                    prior = old[i]["groups"][g][pool]
                    assert prior["pairs"] == same["pairs"]
                    assert prior["net"] == same["net"] - r["AJ"]["net"]
                    assert prior[side]["worse"] == r[side]["lost"]["n"]
            for b in BASES:
                assert r[b]["net"] == r[b]["fixed"] - r[b]["introduced"]
                assert r[b]["pairs"] == same["positive"]["n"] * same["negative"]["n"]


def test_historical_queue_intersections(folds):
    for i, f in enumerate(folds):
        h = f["history"]
        for cohort, slot in (("history43", "new_fn"), ("history11", "recovered_fn")):
            for release, names, take in (("steady_cases", ("AC", "AJsame", "AJ"), [0, 1, 2]),
                                         ("scatter_cases", ("AC", "AKsame", "AK"), [0, 1, 3])):
                ref = _read(release)
                hist = ref["tracked"]["patterns"][i][slot]
                assert h[cohort]["n"] == sum(hist.values())
                for k, j in zip(names, take, strict=True):
                    assert h[cohort]["hits"][j] == sum(n for bits, n in hist.items()
                                                       if bits[ref["models"].index(k)] == "0")
        assert h["cd235"]["no_sttc"] == {
            b: {k: v for k, v in f["groups"][SPECIAL]["all"][b].items()
                if k not in ("positive", "negative")} for b in BASES}
        assert sum(v["n"] for k, v in h.items() if k.startswith("hits")) == h["history43"]["n"]
        if "hits010" in h:
            c = h["hits010"]["corners"]
            assert c["cut_only"]["fn"] == 0
            assert c["score_only"]["fn"] == h["hits010"]["n"]
    assert sum(f["history"].get("hits010", {}).get("n", 0) for f in folds) == 4


def test_printed_tables(folds):
    rows = (PUBLIC / "ak_threshold.md").read_text(encoding="utf8").splitlines()
    groups = {"无 STTC 的 HYP": "HYP_no_STTC", "235 条子组": SPECIAL, "伴 MI 的 STTC": "STTC_MI"}
    n = 0
    for line in rows:
        if not line.startswith("| "):
            continue
        a, b, *tail = [v.strip().replace("−", "-") for v in line.split("|")[1:-1]]
        if a in groups:
            pool = {"全部": "all", "极低分": "tiny", "单标 NORM": "norm", "两者交集": "tiny_norm"}[b]
            r = [f["groups"][groups[a]] for f in folds]
            assert int(tail[0]) == sum(z[pool]["AC"]["pairs"] for z in r)
            assert list(map(int, tail[1:4])) == [sum(z[pool][k]["net"] for z in r) for k in BASES]
            delta = mean(z[pool]["AKsame"]["net"]/z["all"]["AKsame"]["pairs"] for z in r)
            assert tail[-1] == f"{1e6*delta:+.2f}"
        elif a in ("净输", "持平", "净赢"):
            key = {"净输": "lost", "持平": "even", "净赢": "won"}[a]
            r = [f["groups"][SPECIAL]["all"]["positive"][key] for f in folds]
            assert list(map(int, [b] + tail)) == [sum(z[k] for z in r)
                for k in ("n", "aj", "ak", "ak_wins", "ak_losses")]
        elif a in ("AC", "同相", "AJ"):
            r = [f["groups"][groups[b]]["corners"]["AKsame" if a == "同相" else a] for f in folds]
            for c, v in zip(("old", "score_only", "cut_only", "new"), tail, strict=True):
                assert list(map(int, v.split("/"))) == [sum(z[c][m] for z in r) for m in ("fn", "fp")]
        else:
            continue
        n += 1
    assert n == 19
