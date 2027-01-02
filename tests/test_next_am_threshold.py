"""Synthetic half ties and checks against public grouped-fit summaries. No private files."""
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import am_threshold as a
from scripts.next_hl.order_ledger import _read


def test_strict_cut_including_equalities():
    truth = np.array([True, False, True, False])
    old, new = np.array([1., 1., 0., 2.]), np.array([2., 1., 1., 2.])
    assert a._strict(truth, old, new, 1., 0.) == [[2, 1], [1, 1], [1, 2], [0, 2]]


def test_all_half_tie_histories_and_orientations():
    for vals in product((-1., 0., 1.), repeat=5):
        x = {k: np.array([v]) for k, v in zip(("ALsame", "AC", "AK", a.BASE, "AM"),
                                               vals, strict=True)}
        y = {k: np.array([0.]) for k in x}
        old = a._loss(x[a.BASE], y[a.BASE])
        d, rank = a._transition(x, y, "AM", old)
        row = a._split(old, d, a._fresh(x, y, old))
        target = np.zeros((2, 2))
        for op in (np.less, np.less_equal):
            same, ac, ak, base, am = op(vals, 0).tolist()
            if base != am:
                fresh = same == ac == ak and base != same
                target[int(not fresh), int(am)] += .5
        assert row["fresh"] == target[0].tolist()
        assert row["other"] == target[1].tolist()
        assert rank[:2] == target.sum(0).tolist()
        assert rank[3] == rank[0] - rank[1] and rank[4] == 0


def test_disjoint_other_pairs_keep_both_endpoint_bits():
    d = np.array([[2, 2, 2], [-2, 0, -2], [2, 0, 0]], np.int8)
    mask = np.zeros_like(d, bool)
    mask[0, 0] = True
    out = a._split(np.maximum(d, 0), d, [mask, mask])
    assert out == dict(fresh=[1., 0.], other=[3., 2.], overlap=[-1., 0., 2., 0.])


def test_shared_negative_and_positive_roles_have_distinct_signs():
    y = np.array([[0, 1, 0, 1, 1], [0, 1, 1, 0, 0], [0, 1, 0, 0, 0]], bool)
    raw = {a.BASE: np.zeros((3, 5)), "AM": np.zeros((3, 5))}
    raw["AM"][0, [a.HYP, a.STTC]] = 1
    row = a._shared(y, raw, raw, "AM")
    assert row["positive"]["cd"] == [1, .5, -.5, 0, 0, 1, 1]
    assert row["negative"]["no_cd"] == [1, .5, 0., 0, 0, 0, 0]
    assert row["negative"]["cd"] == [0]*7


@pytest.fixture(scope="module")
def public():
    return (_read("am_threshold"), _read("clock_cases"), _read("clock_history")["folds"],
            _read("al_threshold")["folds"])


@pytest.mark.parametrize("i", range(5))
def test_frozen_pools_ranks_cuts_and_historical_split(public, i):
    data, cases, histories, previous = public
    assert data["base"] == a.BASE and data["arms"] == list(a.ARMS)
    row = data["folds"][i]
    a._check(row, cases, histories[i], i)
    for group, panel in row["groups"].items():
        assert np.sum(panel["decisions"], axis=0).tolist() == panel["all"]["arms"]["AM"][:2]
        all_arms = None if group == a.SPECIAL else cases["groups"][group]["folds"][i]["arms"]
        for name, table in panel["corners"].items():
            if all_arms:
                assert table[0] == [all_arms[a.BASE][k] for k in ("fn", "fp")]
                assert table[3] == [all_arms[name][k] for k in ("fn", "fp")]
        for key in ("all", "tiny", "norm", "tiny_norm"):
            if key not in panel:
                continue
            x = panel[key]
            old = previous[i]["groups"][group][key]["ALsame"]
            assert x["pairs"] == x["positive"] * x["negative"] == old["pairs"]
            for side in ("positive", "negative"):
                assert x[side] == old[side]["n"]
            for name, (fixed, added, shared, p, n) in x["arms"].items():
                assert fixed - added == p + n
                assert fixed + shared == old["introduced"] + old["shared"]
                assert 0 <= fixed + added + shared <= x["pairs"]
                if group == a.SPECIAL:
                    split = x["historical"]["arms"][name]
                    assert np.add(split["fresh"], split["other"]).tolist() == [fixed, added]
                    assert sum(split["overlap"]) == split["other"][0] - split["other"][1]
                    assert all(v <= h for v, h in zip(split["fresh"],
                               reversed(x["historical"]["original"]), strict=True))


@pytest.mark.parametrize("i", range(5))
def test_common_endpoints_and_history_by_hit_state(public, i):
    data, cases, _, _ = public
    row = data["folds"][i]
    for name, shared in row["shared"].items():
        net = sum(v[2] for part in shared.values() for v in part.values())
        fixed, added = row["groups"]["STTC_MI"]["all"]["arms"][name][:2]
        assert net == fixed - added
        for part in shared.values():
            for n, _, _, gain, loss, trade, cross in part.values():
                assert gain + loss + trade <= n and cross <= n
    for key, cells in row["history"].items():
        ref = cases["tracked"]["folds"][i][key]
        assert sum(x["n"] for x in cells.values()) == ref["n"]
        for state, x in cells.items():
            assert x["hits"][:2] == [int(b)*x["n"] for b in state]
            assert [x["fn"][0], x["fn"][3]] == [x["n"]-v for v in x["hits"][:2]]
            assert x["no_sttc"]["pairs"] == x["n"] * row["groups"]["HYP_no_STTC"]["all"]["negative"]
            assert x["as_sttc_negative"]["pairs"] == x["mi"] * row["groups"]["STTC_MI"]["all"]["positive"]
        for b, name in enumerate((a.BASE, *a.ARMS)):
            assert sum(x["hits"][b] for x in cells.values()) == ref[name]["tp"]


def test_report_totals_and_concentration(public):
    folds = public[0]["folds"]
    table = [r["groups"][a.SPECIAL] for r in folds]
    for key, net, fresh, contact in (("all", -942, 23, [-176, -27, -736, -26]),
                                     ("tiny", -852, 18, [-59, -3, -770, -38]),
                                     ("norm", -437, 16, [-137, -11, -278, -27]),
                                     ("tiny_norm", -396, 14, [-95, -4, -282, -29])):
        panels = [x[key] for x in table]
        split = [p["historical"]["arms"]["AM"] for p in panels]
        assert sum(p["arms"]["AM"][0] - p["arms"]["AM"][1] for p in panels) == net
        assert sum(s["fresh"][0] - s["fresh"][1] for s in split) == fresh
        assert np.sum([s["overlap"] for s in split], axis=0).tolist() == contact
    for key in ("all", "tiny"):
        assert sum(x[key]["endpoints"][0][-1] for x in table) == -815
    for key, expected in (("new_fn", [-20, 17, -2, 7]), ("recovered_fn", [0, 7, 0, 0])):
        for state, net in zip(a.STATES, expected, strict=True):
            ranks = [r["history"][key][state]["no_sttc"]["arms"]["AM"]
                     for r in folds if state in r["history"][key]]
            assert sum(v[0]-v[1] for v in ranks) == net
