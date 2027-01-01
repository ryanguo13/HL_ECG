"""Synthetic half-pair checks and reconstruction from released aggregates only."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import aj_pairs as a
from scripts.next_hl.split import PUBLIC


def test_shared_tie_layers_at_both_origins():
    grid = np.array(list(product((-1, 0, 1), repeat=3)))
    y = np.zeros((len(grid)+1, 5), bool)
    y[:-1, 2] = y[-1, 0] = True
    x = np.zeros((len(a.MODELS), len(y)))
    x[[a.MODELS.index(k) for k in (*a.BASES, "AJ")], :-1] = grid.T
    panel, events, kind = a._panel(y, x, "STTC")
    result = {"folds": [{"STTC": panel}]}
    ep = a._endpoints(events, kind, "000", "000")
    for route, (base, other) in a.ROUTES.items():
        gains = []
        for scores in grid:
            for compare in (np.less, np.less_equal):
                first, second, aj = compare(scores, 0)
                if base == "AJsame":
                    first, second = second, first
                if other == "*" or (second == aj) == (other == "1"):
                    gains.append(int(first)-int(aj))
        m = a.summary(result, "STTC", base, other=other)
        assert m["pairs"] == [27]
        assert [2*m[k][0] for k in ("fixed", "added")] == [gains.count(1), gains.count(-1)]
        assert np.array_equal(ep[route][0].sum(0), ep[route][1].sum(0))
        assert m["net"] == [sum(gains)/2]
    assert a.summary(result, "STTC_MI", "AC")["delta"] is None
    assert panel["ties"][0][0][a.MODELS.index("AJ")] == 9


@pytest.mark.parametrize("base", a.BASES)
@pytest.mark.parametrize("sign,key", [(-1, "repair"), (1, "loss")])
def test_match_keeps_five_labels_and_is_blind_to_controls(base, sign, key):
    y = np.zeros((6, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, -1.], (len(a.MODELS), 1))
    gap[a.MODELS.index("AJ"), 1] *= -1
    gap[a.MODELS.index("AJ"), 3] = gap[a.MODELS.index("AJturn"), 4] = 0
    kind = np.full(len(y), 4)

    def match():
        return a._matched(y, -gap, "STTC", kind, "1**", "1**", base)[key]

    m = match()
    assert m["n"] == 1 and m["sums"][1][0] == sign*1.2 and m["flips2"][1][3] == 1
    gap[a.MODELS.index(base), 4] = sign*2.01
    assert match()["n"] == 0


@pytest.mark.parametrize("change", ["slot", "tie", "order", "endpoint", "support", "bridge"])
def test_reject_changed_aggregates(change):
    r = a._read("aj_pairs")
    row = r["folds"][0]
    if change == "slot":
        row["STTC"]["rank2"][1][0] += 1
    elif change == "tie":
        row["HYP"]["ties"][0][0][0] += 1
    elif change == "order":
        row["outer"] = 1
    elif change == "endpoint":
        row["endpoints"]["STTC00"]["new"][1][4] += 2
    elif change == "support":
        row["matched"]["HYP00"]["AC"]["repair"]["flips2"][1][1] += 1
    else:
        row["shared"]["back"][0][0] += 99999
    with pytest.raises(ValueError):
        a.check_public(r)


def test_rebuild_all_report_tables():
    r = a._read("aj_pairs")
    a.check_public(r)
    md = (PUBLIC/"aj_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in md.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [8, 6, 3, 3, 12]

    def pair(s):
        return [float(x) for x in s.split(" / ")]

    def summary(k, route, controls="****"):
        t, p, n = a.CELLS[k]
        base, other = a.ROUTES[route]
        return a.summary(r, t, base, p, n, other, controls)

    for row in tables[0]:
        k = row[0]+row[1]
        assert list(map(int, row[2:7])) == [sum(summary(k, b)["net"]) for b in
                                             ("kept", "back", "new", *a.BASES)]
        assert pair(row[7]) == [round(summary(k, b)["contribution"]*1e6, 2) for b in a.BASES]
    cells = ["STTC00", "STTC11", "HYP00", "HYP10", "HYP_001_0", "HYP_011_0"]
    for k, row in zip(cells, tables[1], strict=True):
        patterns = [v+"**" for v in a.STRATA]+["**"+v for v in a.STRATA]
        assert list(map(int, row[1:9])) == [sum(summary(k, "new", v)["net"]) for v in patterns]
        v = summary(k, "new", "0000")
        assert pair(row[9]) == [sum(v[t]) for t in ("fixed", "added")]
    for row, k, norm in zip(tables[2], cells[::2], ("STTC_norm", "HYP_norm", "HYP_001_norm"), strict=True):
        for j, key in enumerate((*a.BASES, "new"), 2):
            whole, pure = summary(k, key), summary(norm, key)
            change, count = (np.array(whole[x])-pure[x] for x in ("net", "pairs"))
            assert pair(row[j]) == [sum(pure["net"]), change.sum()]
        assert pair(row[1]) == [sum(pure["pairs"]), count.sum()]
        assert pair(row[5]) == [round(pure["delta"]*1e6, 2), round(np.mean(change/count)*1e6, 2)]
    for row, key in zip(tables[3], ("AJsame", "back", "new"), strict=True):
        net = summary("HYP_001_0", key)["net"]
        lo = [x["endpoints"]["HYP_001_0"][key][0][6]/2 for x in r["folds"]]
        assert pair(row[1]) == net and pair(row[2]) == lo
        assert list(map(int, row[3:])) == [sum(net), sum(net)-sum(lo)]
    for j, row in enumerate(tables[4]):
        k = ("STTC_norm", "HYP_001_norm")[j//6]
        key = ("repair", "loss", "bracket")[j%3]
        data = [f["matched"][k][row[1]][key] for f in r["folds"]]
        n = sum(m["n"] for m in data)
        assert pair(row[3]) == [sum(m["eligible"] for m in data), n]
        gaps = np.sum([m["sums"] for m in data], 0)*1000/n
        flips = np.sum([m["flips2"] for m in data], 0)/2
        stats = np.vstack([gaps[:, 0], gaps[:, 1]-gaps[:, 0], flips[:, 3:5].T])
        np.testing.assert_array_equal([pair(v) for v in row[4:]], stats.round(3))
    shared = np.sum([f["shared"]["new"][-2:] for f in r["folds"]], 0)
    assert shared.tolist() == [[289, 63, 45, 66, 107, -164, -92], [107, 19, 18, 21, 47, -98, -74]]
