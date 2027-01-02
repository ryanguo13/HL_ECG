"""Validate paired threshold accounting without opening any private caches."""

from collections import Counter

import numpy as np
import pytest

from scripts.next_hl import ar_threshold as a
from scripts.next_hl.order_ledger import _read


@pytest.fixture(scope="module")
def rows():
    return _read("ar_threshold")["folds"]


def test_strict_ties():
    x = np.array([.5, .6, .5])
    assert a._crossings(x, x[::-1], .5, .6) == {"0000": 2, "1100": 1}
    z = np.array([.6, .6, .5])
    assert a._crossings(x, z, .5, .5) == {"0101": 1, "1111": 1, "0000": 1}
    raw = {k: (z if k == "AR" else x)[:, None] for k in a.HITS}
    y = np.array([True, False, False])
    p = a._panel(raw, {k: [.5] for k in a.HITS}, 0, y, ~y, np.array([10, 9, 10]))
    assert p["full"]["counts"] == [1., 0.]
    assert p["full"]["supported"]["10"] == [.5, 0.]


@pytest.mark.parametrize("i", range(5))
def test_endpoints_and_intersections(rows, i):
    row = rows[i]
    a.check(row, i, _read("replicate_cases"), _read("aq_threshold")["folds"][i])
    for g in row["groups"].values():
        for step in a.STEPS:
            r = g[step]
            assert np.sum(r["decisions"], axis=0).tolist() == [g["n_pos"]*g["n_neg"], *r["counts"]]
            for j, (fn, fp) in enumerate(r["corners"]):
                assert fn == sum(n for k, n in r["positives"].items() if k[j] == "0")
                assert fp == sum(n for k, n in r["negatives"].items() if k[j] == "1")
    for cells in row["queue"].values():
        for m, v in cells.items():
            for t, pair in a.STEPS.items():
                for j in (0, -1):
                    assert v["fn"][t][j] == v["n"] * (m[a.HITS.index(pair[j])] == "0")


@pytest.mark.parametrize("group,expected", [
    ("00", [65, 3, 10, 111, 136]), ("01", [-170, -1, 15, -231, -119]),
    ("10", [236, -1, -6, 157, 159]), ("11", [-259, 0, 6, -249, -31]),
    (a.H, [-128, 1, 25, -212, 145]), (a.S, [359, -16, 136, 464, 270])])
def test_report(rows, group, expected):
    v = [r["groups"][group]["full"] for r in rows]
    cells = [[*x["decisions"], *[[0, *x["supported"][k]] for k in ("5", "10")]] for x in v]
    assert [f-l for _, f, l in np.sum(cells, 0)] == expected


@pytest.mark.parametrize("name,expected", [("new_fn", (43, 15, 9)), ("recovered_fn", (11, 10, -5))])
def test_queue(rows, name, expected):
    size, hits, value = expected
    cells = [(m, v) for r in rows for m, v in r["queue"][name].items()]
    counts = Counter()
    for m, v in cells:
        counts[m[3:5]] += v["n"]
    assert counts == {"00": size-hits, "11": hits}
    assert sum(v["same"]["aq"][0]-v["same"]["aq"][1] for _, v in cells) == value
