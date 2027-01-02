"""Independently reconcile AQ cuts, reference directions and denominators."""
import numpy as np
import pytest

from scripts.next_hl import aq_threshold as a
from scripts.next_hl.order_ledger import _read


def net(x):
    return x[-2]-x[-1]


@pytest.fixture(scope="module")
def rows():
    return _read("aq_threshold")["folds"]


def test_strict_half_and_equal_rank():
    p = np.array([True, False, False])
    x = np.array([[.5], [.5], [.6]])
    z = np.array([[.6], [.5], [.6]])
    names = {k for pair in a.STEPS.values() for k in pair} | {"AC", "ALsame", "AJ"}
    scores = {k: z if k == "AQ" else x for k in names}
    panel = a._panel(scores, scores, {k: [.5] for k in names}, 0, p, ~p, np.array([5, 4, 5]), p, None)
    assert panel["corners"]["full"] == [[1, 1], [0, 1], [1, 1], [0, 1]]
    assert panel["both"]["shift"]["counts"] == [.5, 0]
    assert panel["all"]["drop_q"]["decisions"][1] == [2, 0, 1]


@pytest.mark.parametrize("i", range(5))
def test_pools_and_cuts(rows, i):
    row = rows[i]
    a._check(row, i, _read("passage_cases"), _read("passage_history"), _read("ap_threshold")["folds"][i])
    for name, g in row["groups"].items():
        for t in a.STEPS:
            first, both = g["all"][t], g["both"][t]
            assert np.add(first["none"], first["short"]).tolist() == np.sum(first["support"][:2], 0).tolist()[1:]
            assert first["support"][3] == [g["both"]["pairs"], *both["counts"]]
            for k in ("all", "both"):
                cell = g[k][t]
                for key in ("support", "shared", "decisions"):
                    assert np.sum(cell[key], 0).tolist() == [g[k]["pairs"], *cell["counts"]]
                for key in ("best", "worst"):
                    ex = cell[key]
                    assert ex["remaining"] == net(cell["counts"])-sum(ex["net"])+ex["joint"]
                if name == a.H:
                    assert np.sum([row["groups"][b][k][t]["counts"] for b in a.BITS], 0).tolist() == cell["counts"]


@pytest.mark.parametrize("i", range(5))
def test_queue_intersection_and_full_control_partition(rows, i):
    r = rows[i]
    for name, cases in r["queue"].items():
        old = _read("ap_threshold")["folds"][i]["queue"][name]
        for code, x in cases.items():
            for t in ("full", "ao", "ap", "drop_q", "drop_r"):
                for j, arm in ((0, a.STEPS[t][0]), (-1, a.STEPS[t][1])):
                    assert x["fn"][t][j] == x["n"]*(code[a.HITS.index(arm)] == "0")
        for state in {m[:3] for m in (*old, *cases)}:
            assert sum(x["n"] for m, x in cases.items() if m[:3] == state) == sum(
                x["n"] for m, x in old.items() if m[:3] == state)
    for arm, tag in (("AQshift", "shift"), ("AQflat", "flat")):
        for k, g, b in (("S", a.S, 3), ("H", a.H, 0)):
            x = r["controls"][arm][k]
            assert np.sum(x["shared"], 0).tolist() == [x["pairs"], *x["counts"]]
            assert x["shared"][b][1:] == r["groups"][g]["all"][tag]["counts"]
            assert x["delta"] == net(x["counts"])/x["pairs"]


def test_report_numbers(rows):
    assert [net(r["groups"]["01"]["both"]["full"]["counts"]) for r in rows] == [216,-68,54,-171,-211]
    assert sum(net(r["groups"]["01"]["both"]["drop_q"]["counts"]) for r in rows) == 255
    for arm, expected in (("AQshift", 232.77), ("AQflat", 61.25)):
        assert round(sum(x["delta"] for x in rows[0]["controls"][arm].values())*2e5, 2) == expected
