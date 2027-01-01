"""AL history partitions and endpoint audits, using synthetic and public data only."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import al_pairs as a
from scripts.next_hl.split import PUBLIC


def test_all_ties_and_ancestries_on_common_half_layers():
    # One negative with NORM only. Every positive has HYP and CD and lacks STTC and MI.
    grid = np.array(list(product((-1, 0, 1), repeat=6)))
    y = np.zeros((len(grid)+1, 5), bool)
    y[:-1, 3:] = y[-1, 0] = True
    x = np.zeros((len(a.ARMS), len(y)))
    x[[a.ARMS.index(k) for k in a.MATCH_ARMS], :-1] = grid.T
    panel, events, kind = a.codec._panel(y, x, "HYP")
    report = {"folds": [{"HYP": panel}]}
    detail = a._provenance(events, kind, "001", "000")
    assert panel["ties"][1][0][a.ARMS.index("AK")] == len(grid)//3
    assert a.summary(report, "HYP_001_rest")["delta"] is None
    counts = np.zeros((4, 4, 2), int)
    for record in grid:
        for compare in (np.less, np.less_equal):
            s, l, k, c, shift, flip = map(int, compare(record, 0))
            if s != l:
                i = 2*(s != shift) + (s != flip)
                j = 2*(s != c) + (s != k)
                counts[i, j, l] += 1
    for i, controls in enumerate(a.STRATA):
        for j, history in enumerate(a.STRATA):
            result = a.summary(report, "HYP_001_norm", "al", controls, history)
            assert result["pairs"] == [len(grid)]
            assert [2*result[k][0] for k in ("fixed", "added")] == counts[i, j].tolist()
            for side in detail[history]:
                assert side[4:6] == counts[0, j].tolist()
    for key, gain in dict(ak=a.S-a.K, al=a.S-a.L, direct=a.K-a.L, ac=a.C-a.L,
                          common=(a.S-a.L)*(a.L == a.K), back=(a.S-a.L)*(a.L == a.C),
                          fresh=(a.S-a.L)*(a.S == a.K)*(a.S == a.C)).items():
        np.testing.assert_array_equal(a.GAIN[key], gain)
    np.testing.assert_array_equal(a.GAIN["direct"], a.GAIN["undo"]+a.GAIN["extra"])
    np.testing.assert_array_equal(a.GAIN["al"], a.GAIN["common"]+a.GAIN["extra"])


@pytest.mark.parametrize("sign,key", [(-1, "repair"), (1, "loss")])
def test_negative_labels_tied_baselines_and_ratio(sign, key):
    y = np.zeros((7, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3, 1.4], (6, 1))
    gap[1, 1] *= -1
    gap[1, 3] = gap[2, 4] = gap[5, 5] = 0

    def take(route):
        starting = a.META["matched"]["starting_columns"][route]
        return a.codec._matched(y, -gap, 2, np.ones(len(y), bool), starting)[key]

    # The closest control has different NORM status. Ties are excluded only
    # when they occur on a required strict head, including AL itself.
    for route, value in (("al", 1.2), ("extra", 1.3), ("fresh_unique", 1.4)):
        assert take(route)["sums"][1][0] == value*sign
    assert take("al")["flips2"][1][2] == 1
    gap[0, 6] = 2.01*sign
    assert take("fresh_unique")["eligible"] == 1
    assert take("fresh_unique")["n"] == 0
    gap[2, 1] *= -1
    assert take("extra")["eligible"] == 0
    assert take("al")["n"] == 1


@pytest.mark.parametrize("change", ["AK", "AL", "ALflip", "ties", "fold", "mass", "history", "match", "shared"])
def test_detect_public_drift(change):
    report = a._read("al_pairs")
    row = report["folds"][0]
    if change in a.ARMS:
        slots, mass = row["STTC"]["rank2"]
        idx = slots[0] ^ int(a.codec.WEIGHTS[a.ARMS.index(change)])
        mass[0] -= 2
        if idx in slots:
            mass[slots.index(idx)] += 2
        else:
            j = int(np.searchsorted(slots, idx))
            slots.insert(j, idx)
            mass.insert(j, 2)
    elif change == "ties":
        row["HYP"]["ties"][0][0][-1] += 1
    elif change == "fold":
        row["outer"] = 4
    elif change == "mass":
        row["endpoints"]["HYP00"]["al"][0][4] += 2
    elif change == "history":
        row["provenance"]["HYP_001_0"]["10"][1][5] += 2
    elif change == "match":
        row["matched"]["STTC11"]["extra"]["repair"]["flips2"][0][2] += 1
    else:
        row["shared"]["al"][-2][0] += 10000
    with pytest.raises(ValueError):
        a.check_public(report)


def _values(field):
    return [float(v) for v in field.split(" / ")]


def test_rebuild_all_four_tables():
    report = a._read("al_pairs")
    a.check_public(report)
    folds = report["folds"]
    assert not any(np.any(f[k]["ties"]) for f in folds for k in a.TYPES)
    md = (PUBLIC/"al_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in md.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [12, 8, 6, 9]

    def net(cell, route):
        return sum(a.summary(report, cell, route)["net"])

    labels = {"伴 MI 的 STTC": "STTC11", "无 STTC 的 HYP": "HYP00", "235 条 HYP": "HYP_001_0"}
    for j, row in enumerate(tables[0]):
        cell = labels[row[0]]
        assert cell == a.FOCUS[j//4] and row[1] == a.STRATA[j % 4]
        for history, field in zip(("**", "11", "10", "01", "00"), row[2:], strict=True):
            result = a.summary(report, cell, "al", row[1], history)
            assert _values(field) == [sum(result[k]) for k in ("fixed", "added")]
    for row, cell in zip(tables[1], list(a.CELLS)[:8], strict=True):
        assert row[0]+row[1] == cell
        result = a.summary(report, cell)
        assert list(map(int, row[2:6])) == [net(cell, k) for k in ("ak", "al", "direct", "ac")]
        assert _values(row[6]) == result["net"]
        assert float(row[-1]) == round(1e6*result["contribution"], 2)
    cells = ["HYP_0"+v+"_0" for v in a.STRATA]+["HYP_001_norm", "HYP_001_rest"]
    for row, cell in zip(tables[2], cells, strict=True):
        result = a.summary(report, cell, "fresh")
        assert int(row[1]) == sum(result["pairs"])
        keys = ("ac", "al", "direct", "unique", "fresh", "fresh_unique")
        assert list(map(int, row[2:8])) == [net(cell, k) for k in keys]
        assert _values(row[-1]) == result["net"]
    for j, row in enumerate(tables[3]):
        cell = labels[row[0]]
        assert cell == a.FOCUS[j//3]
        key = ("repair", "loss", "bracket")[j % 3]
        matched = [f["matched"][cell]["al"][key] for f in folds]
        count = sum(m["n"] for m in matched)
        assert _values(row[2]) == [sum(m["eligible"] for m in matched), count]
        gap = np.sum([m["sums"] for m in matched], 0)*1000/count
        flip = np.sum([m["flips2"] for m in matched], 0)/2
        expected = np.vstack([gap[:, 0], gap[:, 1]-gap[:, 0], flip[:, 2:4].T])
        np.testing.assert_array_equal([_values(x) for x in row[3:]], expected.round(3))


def test_fixed_heads_shared_endpoints_and_denominators():
    report = a._read("al_pairs")
    rows = report["folds"]
    cell = "HYP_001_0"
    for c, ppm in (("STTC11", 6.19), ("HYP00", -31.60)):
        result = a.summary(report, c)
        assert round(1e6*result["delta"], 2) == ppm
        assert result["delta"] != sum(result["net"])/sum(result["pairs"])
    assert a.summary(report, cell, "unique")["net"] == [-17, -8, -6, -45, -9]
    assert a.summary(report, "HYP_001_norm", "fresh_unique")["net"] == [-10, -10, -3, -14, -1]
    for c, target in (("HYP00", 0), (cell, -28)):
        worst = sum(f["endpoints"][c]["fresh"][0][6] for f in rows)/2
        assert sum(a.summary(report, c, "fresh")["net"])-worst == target
    assert sum(f["endpoints"][cell]["fresh"][1][6] for f in rows) == -18
    assert np.sum([f["within"][cell][0][0] for f in rows], 0).tolist() == [
        140, 34, 44, 24, 24, 436, -104]
    assert rows[3]["within"][cell][0][0] == [25, 1, 15, 4, 4, 164, -142]
    shared = np.array([f["shared"]["al"] for f in rows])
    assert shared[:, 10].sum(0).tolist() == [29, 7, 5, 11, 3, -12, 56]
    assert shared[3, 14].tolist() == [17, 4, 1, 1, 9, -88, -44]
    assert shared[:, 15].sum(0).tolist() == [45, 5, 19, 10, 6, 28, -118]
    assert shared[3, 15].tolist() == [8, 0, 7, 0, 1, 24, -104]
    assert [sum(f["matched"][cell]["fresh_unique"][k]["n"] for f in rows)
            for k in ("repair", "loss", "bracket")] == [16, 29, 138]
