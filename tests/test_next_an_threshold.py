"""Public aggregate checks for the AN endpoint review."""
import numpy as np
import pytest

from scripts.next_hl import an_threshold as a
from scripts.next_hl.order_ledger import _read


def test_tied_intersection_in_union_of_worst_endpoints():
    d = np.array([[-1, -2], [-2, 2]], np.int8)
    shared = np.array([True, False])
    result = a._incident(d, shared, ~shared)
    assert result["by_shared"] == [-1, 1, -.5, -1]
    assert result["worst_shared"] == [True, False]
    assert result["intersection"] == -.5 and result["without_both"] == 1
    with pytest.raises(ValueError):
        a._incident(d[:0], shared[:0], shared)


def test_half_tie_in_opposing_roles():
    y = np.array([[0, 1, 0, 1, 1], [0, 1, 0, 0, 0], [0, 1, 1, 0, 0]], bool)
    raw = {"a": np.zeros_like(y, float), "b": np.zeros_like(y, float)}
    raw["b"][0, [a.HYP, a.STTC]] = 1
    v = a._common(y, raw, "a", "b")
    assert v["pos_1"] == [1, .5, -.5, 0, 0, 1]
    assert v["neg_0"] == [1, .5, 0, 0, 0, 0]


@pytest.fixture(scope="module")
def public():
    return _read("an_threshold")["folds"], _read("transport_cases"), _read("am_threshold")["folds"]


@pytest.mark.parametrize("i", range(5))
def test_fixed_pools_shared_roles_and_deletions(public, i):
    rows, cases, prev = public
    r = rows[i]
    for g, table in r["groups"].items():
        for key in table.keys() - {"corners"}:
            pool = table[key]
            assert pool["pairs"] == pool["negative"] * pool["positive"] == prev[i]["groups"][g][key]["pairs"]
            full = pool["arms"]["AN"]
            assert full == pool["full"]["counts"]
            fixed, added = pool["arms"]["ANq"]
            for tag in ("full", "drop_r"):
                x = pool[tag]
                net = x["counts"][0] - x["counts"][1]
                assert net == sum(x["by_shared"])
                assert net - sum(v[-1] for v in x["extremes"]) + x["intersection"] == x["without_both"]
                if tag == "drop_r":
                    assert net == fixed - added - full[0] + full[1]
                if key == "all" and g == a.S:
                    assert net == sum(v[2] for v in r[tag].values())
        assert np.sum(table["all"]["decisions"], 0).tolist() == table["all"]["arms"]["AN"]
        if g != a.SPECIAL:
            ref = cases["groups"][g]["folds"][i]["arms"]
            for name in a.ARMS:
                v = ref[name]["vs"][a.BASE]
                assert table["all"]["arms"][name] == [v["fixed"], v["introduced"]]
                assert table["corners"][name][-1] == [ref[name]["fn"], ref[name]["fp"]]
    for label, cells in r["queue"].items():
        q = cases["tracked"]["folds"][i][label]
        assert sum(v["n"] for v in cells.values()) == q["n"]
        for b, name in enumerate((a.BASE, "AN")):
            assert sum(v["n"] for k, v in cells.items() if k[b] == "1") == q[name]["tp"]


def test_focus_fold_and_historical_cost(public):
    rows = public[0]
    x = rows[4]["groups"][a.H]["all"]
    assert x["full"]["by_shared"] == [-364, -82, -94, -12]
    assert x["full"]["without_both"] == -429
    assert sum(x["drop_r"]["by_shared"]) == 461
    for key, net in (("new_fn", -33), ("recovered_fn", -2)):
        assert sum(v["no_sttc"][1]-v["no_sttc"][2]
                   for r in rows for v in r["queue"][key].values()) == net
