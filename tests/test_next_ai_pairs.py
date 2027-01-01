"""Nine-head shared half-ranks, matched controls and grouped-fit release checks."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ai_pairs as a
from scripts.next_hl.split import PUBLIC


def test_common_flips_with_ties_and_distinct_companion_cells():
    scores = np.array(list(product((-1, 0, 1), repeat=4)))
    x = np.zeros((len(scores)+1, 9))
    x[:-1, :4] = scores
    y = np.zeros((len(x), 5), bool)
    y[:, 1] = y[:-1, 2] = y[:-1, 3] = y[-1, 4] = True
    panel, events, kind = a.ag_pairs._panel(y, x.T, "STTC")
    report = {"folds": [{"STTC": panel}]}
    repairs = losses = 0
    for row in scores:
        for threshold in (0, .5):
            base, *others = (1-row)/2 > threshold
            if all(v != base for v in others):
                repairs += int(base)
                losses += int(not base)
    s = a.summary(report, "STTC_MI", positive="101", negative="110")
    assert s["pairs"] == [81] and s["fixed"] == [repairs/2] and s["added"] == [losses/2]
    assert a.summary(report, "STTC_MI", positive="100")["delta"] is None
    assert panel["ties"][5][6] == [27]*4+[81]*5
    v = a._endpoints(events, kind, "101", "110")[0]["common"]
    assert v[0][4:6] == v[1][4:6] == [repairs, losses]
    with pytest.raises(ValueError):
        a.summary(report, "STTC_MI", "********")


@pytest.mark.parametrize("sign,key", [(-1, "repair"), (1, "loss")])
def test_matching_uses_only_four_heads_and_exact_labels(sign, key):
    y = np.zeros((8, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = sign*np.tile([0., 1., 1., 1.1, 1.25, 1.25, -1., 1.05], (9, 1))
    gap[1:4, 1] *= -1
    gap[3, 3] = 0  # Tied AIsym, while row 2 differs only in NORM.
    gap[5, 4] = 0  # AHrev is blind during selection but gets half a flip.
    gap[1, 7] *= -1  # AI alone flips, ineligible for both sides.
    m = a._matched(y, -gap, "STTC_MI")[key]
    assert m["eligible"] == m["n"] == 1
    np.testing.assert_array_equal(m["sums"], gap[:, [1, 4]].T)
    assert m["flips2"][1][5] == 1 and m["flips2"][0][1:4] == [2, 2, 2]
    gap[0, 4:6] = sign*2.01
    assert a._matched(y, -gap, "STTC_MI")[key]["n"] == 0


@pytest.mark.parametrize("field", ["position", "mass", "ties", "control", "shared", "endpoint"])
def test_rejects_damaged_public_data(field):
    report = a._read("ai_pairs")
    row = report["folds"][0]
    if field == "position":
        row["STTC"]["rank2"][0][1] = row["STTC"]["rank2"][0][0]
    elif field == "mass":
        row["HYP"]["rank2"][1][0] += 1
    elif field == "ties":
        row["STTC"]["ties"][4][4][4] += 1
    elif field == "control":
        row["matched"]["HYP"]["loss"]["flips2"][1][2] += 1
    elif field == "shared":
        row["shared"][0] += 1000
    else:
        row["endpoints"]["STTC_MI"]["back"][1][4] += 1
    with pytest.raises(ValueError):
        a.check_public(report)


def test_public_support_shared_records_and_sensitivity():
    report = a._read("ai_pairs")
    a.check_public(report)
    rows = report["folds"]
    assert not any(np.any(f[g]["ties"]) for g in a.TYPES for f in rows)
    assert np.sum([f["shared"] for f in rows], 0).tolist() == [5, 0, 1, 1, 3, -8, -12]
    for k, expected in zip(a.FOCUS, [(-19, -30, -7), (95, 44, 127), (48, 3, 76), (24, -1, 40)],
                           strict=True):
        totals = np.sum([f["endpoints"][k]["common"][0] for f in rows], 0)/2
        net = totals[4]-totals[5]
        assert (net, net-totals[7], net-totals[6]) == expected
    for g, expected in zip(a.af_pairs.TYPES, [(1, 1), (8, 7)], strict=True):
        result = a.summary(report, g, a.TRACK["new"])
        assert tuple(sum(result[k]) for k in ("fixed", "added")) == expected


def test_all_report_tables_from_released_aggregates():
    report = a._read("ai_pairs")
    md = (PUBLIC / "ai_pairs.md").read_text(encoding="utf8").replace("−", "-")
    tables = [[line.strip("| ").split(" | ") for line in t.splitlines()[2:]]
              for t in md.split("\n\n") if t.startswith("| ")]
    assert list(map(len, tables)) == [4, 8, 8, 4, 6]

    def net(*args):
        return sum(a.summary(report, *args)["net"])

    def pair(x):
        return [float(k) for k in x.split(" / ")]

    for g, row in zip(a.ah_pairs.TASKS, tables[0], strict=True):
        u = a.summary(report, g)
        assert pair(row[1]) == u["pairs"] and pair(row[3]) == u["net"]
        assert pair(row[2]) == [sum(u[k]) for k in ("fixed", "added")]
        assert float(row[4]) == round(u["delta"]*1e6, 3)
    for i, g in enumerate(a.af_pairs.TYPES):
        for row in tables[1][4*i:4*i+4]:
            t = "111"+row[1]
            u = a.summary(report, g, t+"***")
            assert pair(row[2]) == [sum(u[k]) for k in ("fixed", "added")]
            assert list(map(int, row[3:])) == [net(g, t+k) for k in
                                               ("***", "1**", "0**", "*00", "*01", "*10", "*11")]
        for row in tables[2][4*i:4*i+4]:
            prefix = a.GROUPS[g][1][0]
            p = prefix+row[1]
            u = a.summary(report, g, positive=p)
            assert list(map(int, row[2:7])) == [net(g, "111*****", p, prefix+n)
                                                 for n in ("00", "01", "10", "11", "**")]
            assert list(map(float, row[7:])) == [round(u[k]*1e6, 2) for k in ("delta", "contribution")]
        for j, key in enumerate(("repair", "loss", "bracket")):
            row = tables[4][3*i+j]
            z = [f["matched"][g][key] for f in report["folds"]]
            n = sum(m["n"] for m in z)
            assert pair(row[2]) == [sum(m["eligible"] for m in z), n]
            gaps = np.sum([m["sums"] for m in z], 0)*1000/n
            flips = np.sum([m["flips2"] for m in z], 0)/2
            expected = np.vstack([gaps[:, 0], gaps[:, 1]-gaps[:, 0], flips[:, 4:7].T])
            np.testing.assert_array_equal([pair(x) for x in row[3:]], expected.round(3))
    for row in tables[3]:
        p = "".join("1" if v == "是" else "0" for v in row[:2])+"1"
        count = sum(f["HYP"]["positive"][int(p, 2)] for f in report["folds"])
        joint, ai, ac = [net("HYP", pat, p, "0**") for pat in ("111*****", "1*******", "*****1**")]
        assert list(map(int, row[2:])) == [count, joint, ai, ai-ac]
