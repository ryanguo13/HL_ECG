"""Grouped AF ranking intersections, repeated records, and exact-label controls."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import af_pairs as audit
from scripts.next_hl.split import PUBLIC


def test_joint_bits_and_shared_half_losses():
    # All strict outcomes, then ties in single or multiple arms, on one shared negative.
    strict = np.array(list(product((-1, 1), repeat=8)))
    ranks = np.vstack([strict, strict*(np.arange(8) % 2),
                       np.where(np.arange(8) == np.arange(256)[:, None] % 8, 0, strict)])
    y = np.zeros((len(ranks)+1, 5), bool)
    y[:, 1] = y[:-1, 2] = y[:-1, 4] = y[-1, 3] = True
    raw = np.vstack([ranks, np.zeros(8)]).T
    panel, ends = audit._panel(y, raw, "STTC_MI")
    hist = np.zeros(256, int)
    expected = np.zeros((len(y), 2), int)
    for i, row in enumerate(ranks):
        for layer in (.0, .5):
            bits = (1-row)/2 > layer
            hist[int("".join(str(int(b)) for b in bits), 2)] += 1
            if bits[0] == bits[1] != bits[2]:
                expected[i, int(not bits[0])] += 1
    np.testing.assert_array_equal(panel["rank2"][2][1], hist)
    np.testing.assert_array_equal(panel["ties"], (ranks == 0).sum(0))
    np.testing.assert_array_equal(ends["*****"][0], expected)
    np.testing.assert_array_equal(ends["*****"][1][-1], expected.sum(0))
    assert np.sum(panel["rank2"]) == 2*len(ranks)
    assert panel["positive_types"][2] == panel["endpoints"]["*****"][0]
    for k in range(32):
        assert audit._mass(hist, f"{k:05b}") == [hist[223-k], hist[32+k]]
    assert audit._mass(hist, "*****") == expected.sum(0).tolist()
    assert all(not m["n"] for m in panel["matched"].values())


def test_same_positive_exact_negative_labels_and_strict_near_margin():
    # Same MI/CD group, but reject the closest negative when it also carries NORM.
    y = np.zeros((9, 5), bool)
    y[:, 1] = y[0, 2] = y[2, 0] = True
    gap = np.repeat(np.array([0., 1., 1., 1., 1.5, 1.8, -1., -3., 1.5])[:, None], 8, axis=1)
    gap[[1, 6], 2] *= -1
    gap[3, 7] = 0  # Exact AC gap, but a tie in the eighth head.
    gap[8, 2] = -1  # A second loss shares this positive.
    raw = -gap.T
    out, _ = audit._panel(y, raw, "STTC_MI")
    m = out["matched"]
    assert m["loss"]["eligible"] == m["loss"]["n"] == 1
    np.testing.assert_array_equal(m["loss"]["sums"], gap[[8, 4]])
    assert m["repair"]["eligible"] == 1 and not m["repair"]["n"]
    assert m["bracket"]["n"] == 1
    np.testing.assert_array_equal(m["bracket"]["sums"], gap[[4, 7]])
    with pytest.raises(ValueError, match="Duplicate positive"):
        audit._match([(0, 1, 4), (0, 8, 4)], raw)
    raw[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        audit._panel(y, raw, "STTC_MI")
    raw[0, 0] = 0
    with pytest.raises(ValueError, match="Empty"):
        audit._panel(y, raw, "HYP_no_STTC")


def test_same_record_different_tasks_and_both_qrank_strata():
    # MI+ STTC- HYP+ record 0 participates in two STTC repairs and one HYP loss.
    y = np.array([[0, 1, 0, 0, 1], [0, 1, 1, 0, 0],
                  [0, 1, 1, 1, 0], [1, 0, 0, 0, 0]], bool)
    raw = np.zeros((8, 4, 5))
    raw[:, 1, 2] = [-1, -1, 1, -1, 1, -1, -1, -1]
    raw[:, 2, 2] = [-1, -1, 1, -1, -1, -1, 1, -1]
    raw[:, 0, 4] = [1, 1, -1, 1, 1, 1, -1, 1]
    row = audit._fold(y, raw, 0)
    assert row["cross"]["*****"] == [[1, 0, 1, 0, 0, 4, -2], [0]*7]
    assert row["cross"]["00010"][0] == [1, 0, 1, 0, 0, 2, -2]
    assert row["STTC_MI"]["shared"] == [[0]*7, [1, 1, 0, 0, 0, 2, 2]]
    empty = audit.summary(dict(folds=[row]), "STTC_MI", negative="11")
    assert empty["delta"] is None and empty["contribution"] == 0
    with pytest.raises(ValueError, match="selector"):
        audit._mask("01x", 3)


def test_public_histogram_denominators_and_support():
    report = audit._read("af_pairs")
    audit.check_public(report)
    for group, net, q0 in (("STTC_MI", 382, 166), ("HYP_no_STTC", -545, -560)):
        assert not any(sum(row[group]["ties"]) for row in report["folds"])
        def get(k):
            return audit.summary(report, group, k)
        v = get("*****")
        assert sum(v["net"]) == net and sum(get("*0***")["net"]) == q0
        assert v["delta"] == float(sum(Fraction(x)/n for x, n in zip(v["net"], v["pairs"], strict=True))/5)
        cells = [audit.summary(report, group, positive=f"{p:02b}", negative=f"{n:02b}")
                 for p, n in product(range(4), repeat=2)]
        assert sum(c["contribution"] for c in cells) == pytest.approx(v["delta"], abs=1e-15)
        for name in ("repair", "loss"):
            np.testing.assert_array_equal(np.sum([get(f"{j:05b}")[name] for j in range(32)], 0),
                                          v[name])
    assert audit.summary(report, "HYP_no_STTC", "*0*00")["net"] == [-27, -37, -32, -9, -38]
    assert audit.summary(report, "STTC_MI", "*0*00")["net"] == [36, 14, 19, 16, 10]
    assert audit.summary(report, "HYP_no_STTC", "00010")["net"] == [21, 5, -127, 24, -128]
    worst = [row["HYP_no_STTC"]["endpoints"]["00010"][0][6] / 2 for row in report["folds"]]
    assert worst[2] + worst[4] == -215
    bridges = np.sum([row["cross"]["*****"] for row in report["folds"]], axis=0)
    assert bridges[:, [0, 5, 6]].tolist() == [[80, 72, -640], [771, 450, -258]]


@pytest.mark.parametrize("field", ["denom", "rank2", "ties", "type", "label", "shared", "cross", "match", "status"])
def test_public_rejects_drift(field):
    report = audit._read("af_pairs")
    row = report["folds"][0]
    panel = row["STTC_MI"]
    if field == "denom":
        panel["positive"][0] += 1
    elif field == "rank2":
        panel["rank2"][0][0][0] -= 1
        panel["rank2"][0][0][1] += 1
    elif field == "ties":
        panel["ties"][1] += 1
    elif field == "type":
        panel["positive_types"][1][0] += 1
    elif field == "label":
        # Preserve every denominator and the full eight-arm histogram.
        for j, sign in enumerate((-2, 2)):
            panel["rank2"][0][j][0] += sign
            panel["rank2"][0][j][255] -= sign
    elif field == "shared":
        panel["shared"][0][0] += 1
    elif field == "cross":
        row["cross"]["*****"][1][0] = 100000
    elif field == "match":
        panel["matched"]["bracket"]["negatives"][0] = 0
    else:
        panel["matched"]["loss"]["sums"][1][1] = -1.
    with pytest.raises(ValueError):
        audit.check_public(report)


def test_published_tables_against_aggregate_data():
    report = audit._read("af_pairs")
    md = (PUBLIC / "af_pairs.md").read_text(encoding="utf-8")
    tables = [[s.strip().replace("−", "-").replace(",", "") for s in line.strip("|").split("|")]
              for line in md.splitlines() if line.startswith("| ")]
    flips, cells, matches = tables[2:15], tables[17:25], tables[27:]
    assert (len(flips), len(cells), len(matches)) == (13, 8, 6)
    for j, group in enumerate(audit.TYPES):
        rows = [r[group] for r in report["folds"]]
        for line in flips:
            x = audit.summary(report, group, line[0].strip("`"))
            counts, total, first = line[1+3*j:4+3*j]
            assert list(map(int, counts.split(" / "))) == [sum(x["repair"]), sum(x["loss"])]
            assert [int(total), int(first)] == [sum(x["net"]), x["net"][0]]
        for p, line in enumerate(cells[4*j:4*j+4]):
            assert line[:2] == [group.split("_")[0], f"{p:02b}"]
            assert list(map(int, line[2].split(" / "))) == [
                sum(r["positive"][p] for r in rows), sum(r["positive_types"][p][0] for r in rows)]
            v = audit.summary(report, group, positive=line[1])
            parts = [audit.summary(report, group, positive=line[1], negative=f"{i:02b}") for i in range(4)]
            assert list(map(int, line[3:9])) == [sum(q["net"]) for q in parts + [v]] + [v["net"][0]]
            assert list(map(float, line[9:])) == [round(v[k]*1e6, 2) for k in ("delta", "contribution")]
        for k, line in zip(("repair", "loss", "bracket"), matches[3*j:3*j+3], strict=True):
            m = [r["matched"][k] for r in rows]
            n = sum(v["n"] for v in m)
            assert list(map(int, line[2].split(" / "))) == [sum(v["eligible"] for v in m), n]
            assert list(map(int, line[3].split(" / "))) == np.sum([v["negatives"][:2] for v in m], 0).tolist()
            g = np.sum([v["sums"] for v in m], 0)*1000/n
            expected = np.array([g[:, 0], g[:, 2]-g[:, 0], g[:, 2]-g[:, 4]])
            np.testing.assert_array_equal([list(map(float, s.split(" / "))) for s in line[4:]], expected.round(3))
