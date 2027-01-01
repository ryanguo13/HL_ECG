"""Same-pair identities on synthetic ties and published grouped-fit counts."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ak_pairs as a
from scripts.next_hl.split import PUBLIC


def test_shared_half_layers_and_opposite_paths():
    grid = np.array(list(product((-1, 0, 1), repeat=6)))
    y = np.zeros((len(grid)+1, 5), bool)
    y[:-1, 2] = y[-1, 0] = True
    x = np.zeros((len(a.ARMS), len(y)))
    x[[a.ARMS.index(k) for k in a.MATCH_ARMS], :-1] = grid.T
    panel, events, kind = a._panel(y, x, "STTC")
    report = {"folds": [{"STTC": panel}]}
    ep = a._endpoints(events, kind, "000", "000")
    assert panel["ties"][0][0][a.ARMS.index("AJ")] == len(grid)//3
    assert a.summary(report, "STTC11")["delta"] is None
    assert a.summary(report, "STTC00")["pairs"] == [len(grid)]
    expected = {k: [] for k in a.GAIN}
    for scores in grid:
        for compare in (np.less, np.less_equal):
            s, k, j, c, shift, diag = map(int, compare(scores, 0))
            fresh = s == j == c
            values = dict(aj=s-j, ak=s-k, ac=c-k, direct=j-k, common=(s-k)*(j == k),
                          undo=(j-k)*(s == k), extra=(s-k)*(j == s), back=(s-k)*(c == k),
                          new=(s-k)*(s == c), fresh=(s-k)*fresh,
                          unique=(s-k)*(s == shift == diag), triple=(s-k)*(k == shift == diag),
                          fresh_unique=(s-k)*fresh*(s == shift == diag))
            for key, value in values.items():
                expected[key].append(value)
    for key, values in expected.items():
        result = a.summary(report, "STTC00", key)
        mass = [values.count(1), values.count(-1)]
        assert [2*result[k][0] for k in ("fixed", "added")] == mass
        for side in ep[key]:
            assert side.sum(0).tolist() == mass
    for left, right in (("direct", ("undo", "extra")), ("ak", ("common", "extra")),
                        ("ak", ("new", "back"))):
        np.testing.assert_array_equal(a.GAIN[left], sum(a.GAIN[key] for key in right))


@pytest.mark.parametrize("sign,key", [(-1, "repair"), (1, "loss")])
def test_matched_starters_and_exact_negative_labels(sign, key):
    y = np.zeros((7, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3, 1.4], (6, 1))
    gap[1, 1] *= -1
    gap[1, 3] = gap[2, 4] = gap[4, 5] = 0

    def take(route):
        return a._matched(y, -gap, 2, np.ones(len(y), bool), a.MATCHES[route])[key]

    for route, value in zip(a.MATCHES, (1.2, 1.3, 1.4), strict=True):
        assert take(route)["sums"][1][0] == value*sign
    assert take("ak")["flips2"][1][2] == 1
    gap[0, 6] = 2.01*sign
    assert take("fresh_unique")["n"] == 0
    gap[2, 1] *= -1
    assert take("extra")["eligible"] == 0
    assert take("ak")["n"] == 1


@pytest.mark.parametrize("change", ["aj", "ak", "ties", "fold", "endpoint", "match", "shared"])
def test_reject_drift(change):
    report = a._read("ak_pairs")
    row = report["folds"][0]
    if change in ("aj", "ak"):
        # Move both half-layers across just one arm, preserving the denominators.
        slots, masses = row["STTC"]["rank2"]
        idx = slots[0] ^ int(a.WEIGHTS[a.ARMS.index(change.upper())])
        masses[0] -= 2
        if idx in slots:
            masses[slots.index(idx)] += 2
        else:
            j = int(np.searchsorted(slots, idx))
            slots.insert(j, idx)
            masses.insert(j, 2)
    elif change == "ties":
        row["HYP"]["ties"][0][0][-1] += 1
    elif change == "fold":
        row["outer"] = 1
    elif change == "endpoint":
        row["endpoints"]["HYP00"]["undo"][0][4] += 2
    elif change == "match":
        row["matched"]["STTC11"]["extra"]["loss"]["flips2"][0][2] += 1
    else:
        row["within"]["HYP_001_0"][0][0][0] += 10000
    with pytest.raises(ValueError):
        a.check_public(report)


def test_rebuild_published_tables_and_same_record_counts():
    report = a._read("ak_pairs")
    a.check_public(report)
    folds = report["folds"]
    assert not any(np.any(row[t]["ties"]) for row in folds for t in a.TYPES)
    md = (PUBLIC/"ak_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in md.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [8, 6, 12, 9]

    def pair(field):
        return [float(x) for x in field.split(" / ")]

    def mass(cell, route, controls="**"):
        v = a.summary(report, cell, route, controls)
        return [sum(v[k]) for k in ("fixed", "added")]

    def net(cell, route):
        return sum(a.summary(report, cell, route)["net"])

    for row in tables[0]:
        k = row[0]+row[1]
        routes = ("aj", "ak", "common", "undo", "extra", "direct", "ac")
        assert list(map(int, row[2:9])) == [net(k, u) for u in routes]
        assert float(row[-1]) == round(1e6*a.summary(report, k, "direct")["contribution"], 2)
    cells = ["HYP_0"+v+"_0" for v in a.STRATA]+["HYP_001_norm", "HYP_001_rest"]
    for row, k in zip(tables[1], cells, strict=True):
        result = a.summary(report, k)
        assert int(row[1]) == sum(result["pairs"])
        assert int(row[2]) == net(k, "aj")
        assert [pair(x) for x in row[3:5]] == [mass(k, u) for u in ("undo", "extra")]
        assert list(map(int, row[5:8])) == [net(k, u) for u in ("direct", "ak", "ac")]
        assert float(row[-1]) == round(1e6*result["delta"], 2)
    for row in tables[2]:
        k = {"STTC 11": "STTC11", "HYP 00": "HYP00", "HYP 235": "HYP_001_0"}[row[0]]
        assert [pair(x) for x in row[2:]] == [mass(k, u, row[1]) for u in ("ak", "back", "new", "fresh")]
    for j, row in enumerate(tables[3]):
        k = ("STTC11", "HYP_001_0", "HYP_001_norm")[j//3]
        key = ("repair", "loss", "bracket")[j % 3]
        rows = [f["matched"][k]["ak"][key] for f in folds]
        count = sum(m["n"] for m in rows)
        assert pair(row[2]) == [sum(m["eligible"] for m in rows), count]
        gap = np.sum([m["sums"] for m in rows], 0)*1000/count
        flip = np.sum([m["flips2"] for m in rows], 0)/2
        expected = np.vstack([gap[:, 0], gap[:, 1]-gap[:, 0], flip[:, 2:4].T])
        np.testing.assert_array_equal([pair(x) for x in row[3:]], expected.round(3))
    endpoints = [r["endpoints"]["HYP_001_0"]["direct"] for r in folds]
    assert [e[0][7]//2 for e in endpoints] == [35, 85, 109, 33, 45]
    assert sum(e[1][7] for e in endpoints) == 36
    assert np.sum([f["within"]["HYP_001_0"][0][0] for f in folds], 0).tolist() == [
        154, 40, 19, 44, 37, -840, 438]
    assert np.sum([f["shared"]["ak"][-1] for f in folds], 0).tolist() == [
        87, 39, 3, 7, 23, 216, 186]
    assert np.sum([f["shared"]["ak"][10] for f in folds], 0).tolist() == [
        24, 4, 4, 10, 5, -14, 86]
    assert np.sum([f["endpoints"]["STTC11"]["triple"] for f in folds], 0)[:, 0].tolist() == [10, 11]
    for mode, expected in (("extra", [46, 31, 496]), ("fresh_unique", [20, 15, 506])):
        assert [sum(f["matched"]["STTC11"][mode][k]["n"] for f in folds)
                for k in ("repair", "loss", "bracket")] == expected
