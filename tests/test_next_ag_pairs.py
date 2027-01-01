"""Nine-head pair audit on synthetic ranks and independently published aggregates."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ag_pairs as a
from scripts.next_hl.split import PUBLIC


def test_all_bit_patterns_and_partial_ties_on_a_shared_negative():
    strict = np.array(list(product((-1, 1), repeat=9)))
    scores = np.vstack([strict, strict*(np.arange(9) % 2), np.zeros(9)])
    y = np.zeros((len(scores), 5), bool)
    y[:, 1] = y[:-1, 2] = y[:-1, 3] = y[-1, 4] = True
    panel, events, kind = a._panel(y, scores.T, "STTC")
    h = a._dense(panel)
    expected = np.zeros(512, int)
    ends = np.zeros((len(y), 2), int)
    for j, score in enumerate(scores[:-1]):
        for layer in (0, .5):
            bits = (1-score)/2 > layer
            expected[int("".join(str(int(b)) for b in bits), 2)] += 1
            if bits[0] == bits[1] != bits[2] == bits[3]:
                ends[j, int(not bits[0])] += 1
    np.testing.assert_array_equal(h[5, 6], expected)
    assert h.sum() == 2*(len(y)-1)
    np.testing.assert_array_equal(np.sum(panel["ties"], (0, 1)), (scores[:-1] == 0).sum(0))
    mask = a._select("1**")
    counts = a._endpoints(events, kind, mask, mask)["AF_follow"]
    assert counts[0] == a._describe(ends)
    assert counts[1][0] == 1 and counts[1][4:6] == ends.sum(0).tolist()
    empty = a.summary({"folds": [{"STTC": panel}]}, "STTC_MI", positive="100")
    assert empty["delta"] is None and empty["contribution"] == 0
    with pytest.raises(ValueError, match="finite"):
        a._panel(y, scores.T*np.nan, "STTC")


def test_af_match_keeps_same_negative_when_ag_flips_or_ties():
    y = np.zeros((7, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gaps = np.repeat(np.array([0., 1., 1., 1.25, 1.5, 2., -2.])[:, None], len(a.ALL), axis=1)
    gaps[1, 2] = -1
    gaps[3, -1] = 0  # AFwedge tie, ineligible as AF control. Row 2 has a different NORM bit.
    gaps[1, 3] = 0
    gaps[4, 3] = -3
    m = a._matched(y, -gaps.T, "STTC_MI", "AF")["loss"]
    assert m["eligible"] == m["n"] == 1
    np.testing.assert_array_equal(m["sums"], gaps[[1, 4]])
    assert np.asarray(m["flips2"])[:, 3].tolist() == [1, 2]
    gaps[4, 0], gaps[5, 0] = 2.5, 4.
    assert a._matched(y, -gaps.T, "STTC_MI", "AF")["loss"]["n"] == 0


def test_public_projections_and_cd_contrast():
    report = a._read("ag_pairs")
    a.check_public(report)
    for row in report["folds"]:
        assert not any(np.any(row[k]["ties"]) for k in a.TYPES)
    for group, net in (("STTC_MI", [115, 23, 111, 27, 9]),
                       ("HYP_no_STTC", [-326, -46, 127, 359, 294])):
        assert a.summary(report, group)["net"] == net
    for p, net in (("001", [-111, -64, -26, -35, -19]), ("011", [31, 16, 34, 73, 38])):
        assert a.summary(report, "HYP_no_STTC", "**100***", p)["net"] == net
    assert a.summary(report, "HYP_no_STTC", "010*****")["net"] == [-252, -65, -202, -36, -242]


@pytest.mark.parametrize("key", ["label", "slot", "mass", "tie", "endpoint", "af", "match"])
def test_public_rejects_drift(key):
    report = a._read("ag_pairs")
    row = report["folds"][0]
    if key == "label":
        row["HYP"]["positive"][0] += 1
    elif key == "slot":
        row["STTC"]["rank2"][0][1] = row["STTC"]["rank2"][0][0]
    elif key == "mass":
        row["STTC"]["rank2"][1][0] += 1
    elif key == "tie":
        row["HYP"]["ties"][0][0][3] += 1
    elif key == "endpoint":
        row["endpoints"]["HYP_no_STTC_MI_CD"]["AG_no_qr"][1][4] += 1
    elif key == "af":
        row["matched"]["STTC_MI"]["AF"]["loss"]["sums"][0][2] -= 1
    else:
        row["matched"]["HYP_no_STTC"]["AG"]["loss"]["flips2"][0][3] -= 1
    with pytest.raises(ValueError):
        a.check_public(report)


def test_published_tables():
    report = a._read("ag_pairs")
    md = (PUBLIC / "ag_pairs.md").read_text(encoding="utf8")
    rows = [[v.replace(",", "").replace("−", "-") for v in line.strip("| ").split(" | ")]
            for line in md.splitlines() if line.startswith("| ")]
    assert len(rows) == 41
    for group, line in zip(a.GROUPS, rows[2:7], strict=True):
        assert list(map(int, line[1:])) == [
            sum(a.summary(report, group, k+"1*****")["net"]) for k in ("00", "01", "10", "11", "**")]
    for j, group in enumerate(a.af_pairs.TYPES):
        def get(k="**1*****", p="**", n="**"):
            bit = "1" if j == 0 else "0"
            return a.summary(report, group, k, bit+p, bit+n)
        for line, pat in zip(rows[9:17], ("00***", "01***", "10***", "11***",
                                         "**1**", "***1*", "****1", "**0*1"), strict=True):
            v = get("**1"+pat)
            counts, net = line[1+2*j:3+2*j]
            assert list(map(int, counts.split(" / "))) == [sum(v[k]) for k in ("fixed", "added")]
            assert int(net) == sum(v["net"])
        for line in rows[19+4*j:23+4*j]:
            v = get(p=line[1])
            assert list(map(int, line[2:7])) == [
                sum(get(p=line[1], n=x)["net"]) for x in ("00", "01", "10", "11", "**")]
            assert list(map(float, line[7:])) == [round(v[k]*1e6, 2) for k in ("delta", "contribution")]
        for line, key in zip(rows[29+6*j:35+6*j], ("repair", "loss", "bracket")*2, strict=True):
            m = [row["matched"][group][line[1]][key] for row in report["folds"]]
            n = sum(v["n"] for v in m)
            assert list(map(int, line[3].split(" / "))) == [sum(v["eligible"] for v in m), n]
            gaps = np.sum([v["sums"] for v in m], axis=0)*1000/n
            flips = np.sum([v["flips2"] for v in m], axis=0)/2
            expected = np.array([gaps[:, 0], gaps[:, 3]-gaps[:, 0], flips[:, 3], flips[:, 8]])
            np.testing.assert_array_equal([list(map(float, s.split(" / "))) for s in line[4:]], expected.round(3))
