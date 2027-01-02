"""Synthetic ties, matched controls, and reconstruction from public aggregates only."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import am_pairs as a
from scripts.next_hl.split import PUBLIC


def test_shared_layers_and_all_history_intersections():
    names = ("AL", *a.CURRENT, "AC", "ALsame", "AK")
    grid = np.array(list(product((-1, 0, 1), repeat=len(names))))
    y = np.zeros((len(grid)+1, 5), bool)
    y[:-1, 3:] = y[-1, 0] = True
    raw = np.zeros((len(a.ARMS), len(y)))
    raw[[a.ARMS.index(k) for k in names], :-1] = grid.T
    panel, events, kind = a._panel(y, raw, "HYP")
    assert panel["ties"][1][0][a.ARMS.index("AMabs")] == len(grid)//3
    assert a.summary({"folds": [{"HYP": panel}]}, "HYP_001_rest")["delta"] is None
    counts = np.zeros((8, 4, 4, 2, 2), int)
    for op in (np.less_equal, np.less):
        wrong = op(grid, 0)
        flips = wrong[:, 1:] != wrong[:, :1]
        np.add.at(counts, (flips[:, :3] @ [4, 2, 1], flips[:, 3:5] @ [2, 1],
                           flips[:, 5:7] @ [2, 1], flips[:, 7].astype(int),
                           (~wrong[:, 0]).astype(int)), 1)
    actual = np.zeros_like(counts)
    hist = a.codec._dense(panel)[1, 0]
    np.add.at(actual, (a.TRIO, a.QR, a.HISTORY, a.FLIP["AK"].astype(int), 1-a.BASE), hist)
    np.testing.assert_array_equal(actual, counts)
    ep = a._endpoints(events, kind, "001", "000")
    for key, idx in (("am_only", 4), ("abs_only", 1)):
        for side in ep[key]:
            np.testing.assert_array_equal(side.sum(0), counts[idx].sum((0, 1, 2)))
    np.testing.assert_array_equal(a.GAIN["AM"], a.GAIN["al_new"]+a.GAIN["other"])
    np.testing.assert_array_equal(a.GAIN["abs_only"], a.GAIN["abs_back"]+a.GAIN["abs_new"])


@pytest.mark.parametrize("sign,key", [(-1, "repair"), (1, "loss")])
def test_match_requires_identical_labels_and_strict_starting_heads(sign, key):
    y = np.zeros((7, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3, 1.4], (9, 1))
    gap[1, 1] *= -1
    gap[1, 3] = gap[2, 4] = gap[5, 5] = 0

    def take(route):
        start = a.MATCHES[route][1]
        return a.codec._matched(y, -gap, 2, np.ones(len(y), bool), start)[key]

    for route, value in (("AMabs", 1.2), ("abs_only", 1.3), ("abs_new", 1.4)):
        assert take(route)["sums"][1][0] == sign*value
    assert take("AMabs")["flips2"][1][2] == 1
    gap[0, 6] = 2.01*sign
    assert take("abs_new")["eligible"] == 1
    assert take("abs_new")["n"] == 0
    gap[2, 1] *= -1
    assert take("abs_only")["eligible"] == 0
    assert take("AMabs")["n"] == 1


@pytest.mark.parametrize("field", ["AK", "AMabs", "AMr", "ties", "matched", "shared", "endpoint", "fold"])
def test_detect_public_drift(field):
    data = a._read("am_pairs")
    row = data["folds"][0]
    if field in a.ARMS:
        slots, mass = row["STTC"]["rank2"]
        idx = slots[0] ^ int(a.codec.WEIGHTS[a.ARMS.index(field)])
        mass[0] -= 2
        if idx in slots:
            mass[slots.index(idx)] += 2
        else:
            j = int(np.searchsorted(slots, idx))
            slots.insert(j, idx)
            mass.insert(j, 2)
    elif field == "ties":
        row["HYP"]["ties"][0][0][-1] += 1
    elif field == "matched":
        row["matched"]["STTC11"]["abs_new"]["loss"]["flips2"][0][2] += 1
    elif field == "shared":
        row["shared"]["AMabs"][0][0] += 10000
    elif field == "endpoint":
        row["endpoints"]["HYP00"]["abs_new"][0][4] += 1
    else:
        row["outer"] += 1
    with pytest.raises(ValueError):
        a.check_public(data)


def _nums(value):
    return [float(x) for x in value.split(" / ")]


def test_public_reproduces_seven_tables_and_fixed_pool_history():
    data = a._read("am_pairs")
    a.check_public(data)
    folds = data["folds"]
    assert not any(np.any(f[t]["ties"]) for f in folds for t in a.TYPES)
    text = (PUBLIC/"am_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in text.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [7, 6, 6, 8, 6, 3, 9]
    labels = dict(zip(("伴 MI 的 STTC", "无 STTC 的 HYP", "235 条 HYP"), a.FOCUS[:3], strict=True))

    def net(c, k, **kw):
        return sum(a.summary(data, c, k, **kw)["net"])

    for row in tables[0]:
        bit = row[0]
        head = a.CURRENT[bit.index("1")]
        assert list(map(int, row[1:])) == [net(c, head, trio=bit) for c in labels.values()]
    for row, qr in zip(tables[1], tables[2], strict=True):
        assert row[:2] == qr[:2]
        c = labels[row[0]]
        k = {"AM": "am_only", "AMabs": "abs_only"}[row[1]]
        for history, value in zip(("**", "11", "10", "01", "00"), row[2:7], strict=True):
            result = a.summary(data, c, k, history=history)
            assert _nums(value) == [sum(result[v]) for v in ("fixed", "added")]
        assert _nums(row[-1]) == result["net"]
        assert list(map(int, qr[2:6])) == [net(c, k, qr=b) for b in a.STRATA]
        assert int(qr[-1]) == net(c, k, qr="00", history="00", ak="0")
    for row in tables[3]:
        c = row[0]+row[1]
        result = a.summary(data, c)
        assert int(row[2]) == sum(result["pairs"])
        assert list(map(int, row[3:8])) == [net(c, k) for k in a.CURRENT]
        assert float(row[-1]) == round(1e6*result["contribution"], 2)
    cells = ["HYP_0"+v+"_0" for v in a.STRATA]+list(a.FOCUS[3:])
    for row, c in zip(tables[4], cells, strict=True):
        assert int(row[1]) == sum(a.summary(data, c)["pairs"])
        assert list(map(int, row[2:])) == [net(c, k) for k in (*a.CURRENT, "am_new", "abs_new")]
    for row in tables[5]:
        c = labels[row[0]]
        for i, k in enumerate(("am_new", "abs_new")):
            counts = np.sum([f["endpoints"][c][k] for f in folds], axis=0)
            assert _nums(row[1+i]) == counts[:, 0].tolist()
            assert int(row[5+i]) == net(c, k)-counts[0, 6+i]/2
        shared = np.sum([f["within"][c][2][0] for f in folds], axis=0)
        assert int(row[3]) == shared[0]
        assert _nums(row[4]) == (shared[-2:]/2).tolist()
    for i, row in enumerate(tables[6]):
        c = labels[row[0]]
        key = ("repair", "loss", "bracket")[i % 3]
        records = [f["matched"][c]["abs_new"][key] for f in folds]
        n = sum(m["n"] for m in records)
        assert _nums(row[2]) == [sum(m["eligible"] for m in records), n]
        assert int(row[3]) == sum(m["negatives"][-1] for m in records)
        gaps = np.sum([m["sums"] for m in records], 0)*1000/n
        flips = np.sum([m["flips2"] for m in records], 0)/2
        expected = np.vstack([gaps[:, 0], gaps[:, 1]-gaps[:, 0], flips[:, 6:8].T])
        np.testing.assert_array_equal([_nums(x) for x in row[4:]], expected.round(3))
    c = "HYP_001_0"
    assert a.summary(data, c, "al_new")["net"] == [1, 5, 13, 10, -6]
    assert net(c, "other") == -965
    assert np.sum([f["within"][c][2][0] for f in folds], 0).tolist() == [149, 18, 32, 61, 26, -1522, 382]
    assert np.sum([f["shared"]["abs_new"][14] for f in folds], 0).tolist() == [119, 55, 4, 7, 43, 198, 132]
    for c, ppm in (("STTC11", -510.70), ("HYP00", -467.39), ("HYP_001_0", -1528.30)):
        result = a.summary(data, c)
        assert round(result["delta"]*1e6, 2) == ppm
        assert result["delta"] != sum(result["net"])/sum(result["pairs"])
