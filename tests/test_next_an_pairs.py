"""Recompute the AN audit from released aggregates and synthetic tied scores."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import an_pairs as a
from scripts.next_hl.split import PUBLIC


def test_joint_masks_and_deletion_origins_with_shared_half_ties():
    names = ("AL", "AN", "ANturn", "ANflat", "ANq", "ANr", "AC", "ALsame", "AK", "AM", "AMabs")
    # One positive and every strict error pattern, followed by single-arm and joint ties.
    strict = np.array(list(product((-1, 1), repeat=len(names))))
    grid = np.vstack([strict, *(strict[:32]*(np.arange(len(names)) != j) for j in range(len(names))),
                      np.zeros((1, len(names)), int)])
    y = np.zeros((len(grid)+1, 5), bool)
    y[0, 3:] = y[1:, 0] = True
    scores = np.zeros((len(a.ARMS), len(y)))
    scores[[a.ARMS.index(k) for k in names], 1:] = -grid.T
    panel, events, kind = a.am_pairs._panel(y, scores, "HYP")
    assert panel["ties"][1][0][a.ARMS.index("ANq")] == 33
    assert a.summary({"folds": [{"HYP": panel}]}, "HYP_001_rest")["delta"] is None
    wrong = np.vstack([grid <= 0, grid < 0]).astype(int)
    al, an, turn, flat, q, r, ac, same, ak, am, ab = wrong.T
    old = (ac == same) & (same == ak) & (al != same)
    fresh = (al == ac) & (al == same) & (al == am) & (al == ab)
    expected = dict(AN=al-an, ANq=al-q, ANr=al-r, ANflat=al-flat, ANturn=al-turn,
                    an_only=(al-an)*(al == turn)*(al == flat),
                    flat_also=(al-an)*(al == turn)*(al != flat),
                    both_also=(al-an)*(al != turn)*(al != flat),
                    an_new=(al-an)*fresh, al_new=(al-an)*old, other=(al-an)*~old,
                    drop_r=an-q, drop_q=an-r, restore=(an-q)*(al == q), extra=(an-q)*(al == an),
                    drop_old=(an-q)*old, drop_other=(an-q)*~old, drop_new=(an-q)*fresh)
    hist = a.codec._dense(panel)[1, 0]
    ends = a._endpoints(events, kind, "001", "000")
    assert set(ends) == set(expected)
    for route, change in expected.items():
        mass = [(change == sign).sum() for sign in (1, -1)]
        assert a.codec._mass(hist, a.GAIN[route]) == mass
        for side in ends[route]:
            np.testing.assert_array_equal(side.sum(0), mass)
    actual = np.zeros((8, 4, 4, 4, 2, 2), int)
    np.add.at(actual, (a.TRIO, a.QR, a.HISTORY, a.CLOCK, a.FLIP["AK"].astype(int), a.BASE), hist)
    flips = wrong[:, 1:] != al[:, None]
    brute = np.zeros_like(actual)
    np.add.at(brute, (flips[:, :3] @ [4, 2, 1], flips[:, 3:5] @ [2, 1], flips[:, 5:7] @ [2, 1],
                      flips[:, 8:] @ [2, 1], flips[:, 7].astype(int), al), 1)
    np.testing.assert_array_equal(actual, brute)


@pytest.mark.parametrize("sign,key", [(-1, "repair"), (1, "loss")])
@pytest.mark.parametrize("route,strict,other", [("AN", "an_new", "AMabs"), ("drop_r", "extra", "AL")])
def test_strict_matching_uses_declared_reference_and_complete_negative_labels(sign, key, route, strict, other):
    y = np.zeros((6, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.2, 1.3], (len(a.ARMS), 1))
    gap[1, 1] *= -1
    gap[1, 3] = gap[a.COLUMNS[route].index(other), 4] = 0

    def take(name):
        assert a.COLUMNS[name] == a.COLUMNS[route]
        return a.codec._matched(y, -gap, 2, np.ones(len(y), bool), a.START[name])[key]

    assert take(route)["sums"][1][0] == sign*1.2
    assert take(route)["flips2"][1][a.COLUMNS[route].index(other)] == 1
    assert take(strict)["sums"][1][0] == sign*1.3
    gap[0, 5] = sign*2
    assert take(strict)["n"] == 1
    gap[0, 5] = sign*2.01
    assert take(strict)["eligible"] == 1 and take(strict)["n"] == 0
    gap[a.COLUMNS[route].index(other), 1] *= -1
    assert take(strict)["eligible"] == 0 and take(route)["n"] == 1


@pytest.mark.parametrize("field", ["AMabs", "AK", "ANflat", "ANq", "ties", "matched", "shared", "endpoint"])
def test_public_drift_rejected(field):
    data = a._read("an_pairs")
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
        row["matched"]["STTC11"]["drop_r"]["loss"]["flips2"][0][0] += 1
    elif field == "shared":
        row["shared"]["drop_r"][0][0] += 10000
    else:
        row["endpoints"]["HYP00"]["restore"][1][4] += 1
    with pytest.raises(ValueError):
        a.check_public(data)


@pytest.fixture(scope="module")
def data():
    report = a._read("an_pairs")
    a.check_public(report)
    assert not any(np.any(f[t]["ties"]) for f in report["folds"] for t in a.TYPES)
    return report


def _numbers(value):
    return [float(x) for x in value.split(" / ")]


def test_all_six_report_tables(data):
    text = (PUBLIC/"an_pairs.md").read_text(encoding="utf8").replace("−", "-").replace(",", "")
    tables = [[line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
              for table in text.split("\n\n") if table.startswith("| ")]
    assert list(map(len, tables)) == [8, 7, 8, 5, 5, 6]
    st, hyp, cd, norm, rest = a.FOCUS
    folds = data["folds"]

    def net(c, k="AN", i=None, **kw):
        x = a.summary(data, c, k, **kw)["net"]
        return sum(x) if i is None else x[i]

    for row in tables[0]:
        c = row[0]+row[1]
        result = a.summary(data, c)
        assert int(row[2]) == sum(result["pairs"])
        assert list(map(int, row[3:10])) == [net(c, k) for k in (*a.CURRENT, "drop_r", "drop_q")]
        assert float(row[-1]) == round(1e6*result["contribution"], 2)
    cells = ["HYP_0"+b+"_0" for b in a.STRATA]+["HYP_norm", "HYP_rest", hyp]
    for row, c in zip(tables[1], cells, strict=True):
        assert int(row[1]) == a.summary(data, c)["pairs"][4]
        assert list(map(int, row[2:6])) == [net(c, i=4, trio="1"+b) for b in a.STRATA]
        assert list(map(int, row[6:])) == [net(c, k, 4) for k in ("AN", "restore", "extra", "ANq")]
    for j, row in enumerate(tables[2]):
        c, i = ((st, None), (hyp, None), (hyp, 4), (cd, None))[j//2]
        k = {"AN": "AN", "删 R": "drop_r"}[row[1]]
        assert list(map(int, row[2:6])) == [net(c, k, i, history=b) for b in a.STRATA]
        assert list(map(int, row[6:10])) == [net(c, k, i, clock=b) for b in a.STRATA]
        assert int(row[-1]) == net(c, k, i, history="00", clock="00")
    for row, ep, c in zip(tables[3], tables[4], (st, hyp, cd, norm, rest), strict=True):
        assert row[0] == ep[0]
        d = a.summary(data, c, "drop_r")
        assert _numbers(row[1]) == [sum(d[k]) for k in ("fixed", "added")]
        assert list(map(int, row[2:7])) == [net(c, k) for k in
                                           ("restore", "extra", "drop_old", "drop_other", "drop_r")]
        assert _numbers(row[7]) == a.summary(data, c, "extra")["net"]
        counts = np.sum([f["endpoints"][c]["drop_r"] for f in folds], 0)
        shared = np.sum([f["within"][c][2][0] for f in folds], 0)
        assert _numbers(ep[1]) == counts[:, 0].tolist()
        assert int(ep[2]) == shared[0] and _numbers(ep[3]) == (shared[-2:]/2).tolist()
        assert list(map(int, ep[4:])) == (sum(d["net"])-counts[:, 7]/2).tolist()
    for j, row in enumerate(tables[5]):
        route = {"AN": "AN", "删 R": "drop_r"}[row[0]]
        key = ("repair", "loss", "bracket")[j % 3]
        records = [f["matched"][cd][route][key] for f in folds]
        n = sum(m["n"] for m in records)
        assert _numbers(row[2]) == [sum(m["eligible"] for m in records), n]
        assert int(row[3]) == sum(m["negatives"][-1] for m in records)
        gaps = np.sum([m["sums"] for m in records], 0)*1000/n
        flips = np.sum([m["flips2"] for m in records], 0)/2
        cols = [a.COLUMNS[route].index(k) for k in ("AM", "AMabs", "AC", "ALsame")]
        expected = np.vstack([gaps[:, 0], gaps[:, 1]-gaps[:, 0], flips[:, cols].T])
        np.testing.assert_array_equal([_numbers(x) for x in row[4:]], expected.round(3))


def test_fixed_pool_rates_shared_endpoints_and_old_head_agreement(data):
    st, hyp, cd, norm, rest = a.FOCUS
    for c, ppm in ((st, (52.57, -68.69)), (hyp, (-280.52, 326.47)), (cd, (-506.89, 935.92))):
        for k, value in zip(("AN", "drop_r"), ppm, strict=True):
            d = a.summary(data, c, k)
            assert round(d["delta"]*1e6, 2) == value
            assert d["delta"] != sum(d["net"])/sum(d["pairs"])
    assert a.summary(data, cd)["pairs"] == [105522, 158400, 101566, 88504, 109756]
    assert a.summary(data, cd, "an_new")["net"] == [-17, -16, -80, -31, -30]
    assert a.summary(data, cd, "drop_new")["net"] == [38, 7, 89, 27, 27]
    assert a.summary(data, st, "drop_old")["net"] == [-5, -5, -4, -3, -6]
    assert [sum(a.summary(data, c, "drop_other")["net"]) for c in (cd, norm, rest)] == [516, 360, 156]
    assert [sum(a.summary(data, cd, qr=b)["net"]) for b in a.STRATA] == [-38, -312, 63, -6]
    folds = data["folds"]
    assert [f["endpoints"][cd]["drop_r"][0][7]/2 for f in folds] == [41, 54, 229, 72, 76]
    for k, j, expected in (("AN", 10, [77, 8, -102]), ("drop_r", 10, [55, 28, 92]),
                           ("drop_r", 14, [153, 720, 332])):
        assert np.sum([f["shared"][k][j] for f in folds], 0)[[0, -2, -1]].tolist() == expected
    for k, n, values in (("AN", 131, [[69, 16], [31, 9]]), ("an_new", 66, [[39, 4], [4, 2]])):
        rows = [f["matched"][cd][k]["loss"] for f in folds]
        assert sum(m["n"] for m in rows) == n
        cols = [a.COLUMNS[k].index(arm) for arm in ("ANr", "ANq")]
        assert (np.sum([m["flips2"] for m in rows], 0)[:, cols].T/2).tolist() == values
