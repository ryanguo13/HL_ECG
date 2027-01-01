"""AL held-out audit. All fixtures are synthetic or aggregate grouped-fit counts."""
from collections import Counter

import numpy as np
import pytest

from scripts.next_hl import al_threshold as a
from scripts.next_hl.order_ledger import _read


def test_tiny_is_frozen_before_ak_al():
    p = np.array([[.5, .3, .1, .4], [.05, .051, .1, .4], [.2, .1, .5, .51],
                  [.9]*4, [.8]*4])
    pos = np.array([True, True, False, False])
    pools = a._pools(p, pos, ~pos, ~pos)
    assert [v.tolist() for v in pools["tiny_norm"]] == [[True, False, False, False],
                                                          [False, False, True, False]]
    with pytest.raises(ValueError):
        a._pools(p, pos, pos, None)


def test_same_endpoint_ties():
    x = np.array([[1], [0], [1], [2], [1]])
    out = a._common(x, np.ones((5, 2)))
    assert out["positive"]["won"] == dict(n=1, ak=2, al=1, won=1, lost=0)
    assert out["negative"]["won"] == dict(n=2, ak=2, al=1, won=2, lost=0)


def test_shared_two_roles():
    y = np.array([[0,1,0,1,1], [0,1,1,0,0], [1,0,0,0,0]], bool)
    raw = np.zeros((5, 3, 5))
    raw[4, 0, [a.HYP, a.STTC]] = 1
    row = a._shared(y, raw, raw, 0)
    assert row["cd"] == row["all"]
    assert row["cd"]["trade"] == 1 and row["no_cd"]["n"] == 0
    assert row["cd"]["hyp"] == .5 and row["cd"]["sttc"] == -.5


@pytest.mark.parametrize("i", range(5))
def test_frozen_fold(i):
    r = _read("al_threshold")["folds"][i]
    old = _read("ak_threshold")["folds"][i]
    case = _read("warp_cases")
    for g, row in r["groups"].items():
        for name, pool in row.items():
            if name == "corners":
                continue
            v = old["groups"][g][name]["AKsame"]
            assert pool["ALsame"]["pairs"] == v["pairs"]
            assert pool["ALsame"]["net"] == pool["AK"]["net"] + v["net"]
            for side, cells in pool["endpoints"].items():
                assert sum(c["al"] for c in cells.values()) == pool["ALsame"]["net"]
                assert sum(c["ak"] for c in cells.values()) == v["net"]
                assert sum(c["n"] for c in cells.values()) == v[side]["n"]
        if g == a.SPECIAL:
            part = case["hyp_no_sttc_by_positive"]["01"]["folds"][i]
            want = part["vs"]["ALsame"]["net"]
        else:
            part = case["groups"][g]["folds"][i]["arms"]
            want = part["ALsame"]["loss"] - part["AL"]["loss"]
            for ref, table in row["corners"].items():
                for name, arm in (("new", "AL"), ("old", ref)):
                    if arm in part:
                        assert table[name] == {k: part[arm][k] for k in ("fn", "fp")}
        assert row["all"]["ALsame"]["net"] == want
    for ref, shared in r["shared"].items():
        for key in ("n", "hyp", "sttc", "same_gain", "same_loss", "trade"):
            assert shared["all"][key] == shared["cd"][key] + shared["no_cd"][key]
        assert sum(shared["all"]["patterns"].values()) == shared["all"]["n"]


def test_exact_hit_intersection():
    rows = _read("al_threshold")["folds"]
    for key, n, missed in (("new_fn", 43, 29), ("recovered_fn", 11, 1)):
        hist = sum((Counter(r["history"][key]["patterns"]) for r in rows), Counter())
        assert sum(hist.values()) == n
        assert sum(v for b, v in hist.items() if b[-1] == "0") == missed
        assert all(b[-2] == b[-1] for b in hist)
