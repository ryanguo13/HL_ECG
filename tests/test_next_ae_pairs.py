"""Check AE flips with synthetic ties, then reconcile the public fit-only tables."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ae_pairs as audit
from scripts.next_hl.split import PUBLIC


def test_all_strict_and_tied_rankings_with_one_shared_negative():
    # Include more than one positive block. Neither tied heads nor a tied AC
    # reference can choose independent halves.
    ranks = np.array(list(product((-1, 0, 1), repeat=7)))
    labels = np.zeros((len(ranks)+1, 5), bool)
    labels[:, 1] = labels[:, 3] = labels[:-1, 2] = True
    labels[-1, 4] = True
    scores = np.vstack((ranks, np.zeros(7)))
    panel, events, kind = audit._panel(labels, scores, "STTC")
    assert set(kind[:-1]) == {5} and kind[-1] == 7
    hist = np.zeros((64, 2), int)
    for row in ranks:
        for threshold in (.0, .5):
            ac, *bits = (1-row)/2 > threshold
            index = int("".join("1" if ac != v else "0" for v in bits), 2)
            hist[index, int(not ac)] += 1
    np.testing.assert_array_equal(panel["hist2"][5][7], hist)
    np.testing.assert_array_equal(panel["ties"][5][7], (ranks == 0).sum(0))
    assert np.asarray(panel["hist2"]).sum() == hist.sum() == 2*len(ranks)
    counts, impact = audit._endpoints(events, kind, "1**")
    for j, name in enumerate(audit.ARMS[2:], 2):
        key = "AE-" + name
        good, bad = impact[key]
        np.testing.assert_array_equal(good[:-1, 0]-good[:-1, 1], ranks[:, 1]-ranks[:, j])
        np.testing.assert_array_equal(bad[-1], good.sum(0))
        assert counts[key][1][:4] == [1, 1, 0, 0]
        assert audit._mass(hist, key) == bad[-1].tolist()
    assert counts["shared"][1] == [1, 0, 0, 0, 0, 0, 0]


def test_records_shared_between_outputs_and_between_timing_patterns():
    # The first row is a MI+ STTC negative and an STTC- HYP positive.
    # It gains two STTC pairs but loses one HYP pair. The two STTC flips
    # occur on different pairs with the same negative, in 111 and 100.
    y = np.array([[0, 1, 0, 0, 1], [0, 1, 1, 0, 0],
                  [0, 1, 1, 1, 0], [1, 0, 0, 0, 0]], bool)
    raw = np.zeros((7, 4, 5))
    raw[:, 1, 2] = [-1, 1, 1, 1, -1, 1, -1]
    raw[:, 2, 2] = [-1, 1, -1, -1, 1, -1, 1]
    raw[:, 0, 4] = [1, -1, -1, -1, 1, -1, 1]
    row = audit._fold(y, raw, 0)
    audit._joint_support(row)
    mi = row["endpoints"]["STTC_MI"]
    assert mi["111_010"][1] == [1, 0, 1, 0, 2, 0, 0, 2]
    assert mi["100_AEamp"] == mi["100_AEskew"] == mi["100"]
    assert mi["100_AEsym"][1][0] == 0
    assert mi["shared"] == [[0]*7, [1, 1, 0, 0, 0, 2, 2]]
    assert row["cross_output"]["AE"] == [[1, 0, 1, 0, 0, 4, -2], [0]*7]
    assert row["cross_output"]["AE-AEsym"] == [[0]*7, [0]*7]
    row["HYP"]["positive"][2] += 1
    with pytest.raises(ValueError, match="populations"):
        audit._joint_support(row)


def test_empty_cell_and_finite_score_requirements():
    labels = np.array([[0, 1, 1, 0, 0], [0, 1, 0, 0, 0]], bool)
    scores = np.zeros((2, 7))
    panel, events, kind = audit._panel(labels, scores, "STTC")
    assert not events.size
    assert audit._endpoints(events, kind, "1**")[0]["111"] == [[0]*8, [0]*8]
    report = dict(folds=[{"STTC": panel}]*5)
    assert audit.summary(report, "STTC", negative="000")["delta"] is None
    assert audit.summary(report, "STTC", negative="000")["contribution"] == 0
    with pytest.raises(ValueError, match="wildcards"):
        audit._select("1*2")
    with pytest.raises(ValueError, match="support"):
        audit._panel(labels, scores, "HYP")
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        audit._panel(labels, scores, "STTC")


def test_public_projection_timing_subsets_and_denominators():
    report = audit._read("ae_pairs")
    audit.check_public(report)
    assert sum(np.asarray(r[t]["ties"]).sum() for r in report["folds"] for t in audit.TYPES) == 0
    for g, nets in (("STTC_MI", [89, 21, 6, 21, 27]), ("HYP_no_STTC", [-143, -11, -8, -6, -87])):
        assert audit.summary(report, g, "111_010")["net"] == nets
        for prefix in ("111", "100"):
            subsets = [audit.summary(report, g, prefix + "_" + f"{i:03b}") for i in range(8)]
            total = audit.summary(report, g, prefix)
            for key in ("fixed", "added"):
                assert total[key] == sum(x[key] for x in subsets)
    a = audit.summary(report, "HYP", "AE-AEsort")
    assert sum(a["net"]) == -41 and a["delta"] > 0
    assert a["delta"] == float(sum(Fraction(int(n), d) for n, d in zip(a["net"], a["pairs"], strict=True))/5)
    parts = [audit.summary(report, "STTC", "AE-AEsort", p, n)
             for p, n in product(("0**", "1**"), repeat=2)]
    assert [sum(v["net"]) for v in parts] == [-398, 185, -54, -4]
    assert sum(v["contribution"] for v in parts) == pytest.approx(
        audit.summary(report, "STTC", "AE-AEsort")["delta"], abs=1e-15)


@pytest.mark.parametrize("key", ["cell", "timing", "ties", "endpoint", "shared", "cross_output"])
def test_public_rejects_drift(key):
    report = audit._read("ae_pairs")
    row = report["folds"][0]
    hist = row["STTC"]["hist2"][0][0]
    if key == "cell":
        hist[0][1] -= 1
    elif key == "timing":
        hist[0][1] -= 2
        hist[56][1] += 2
    elif key == "ties":
        row["STTC"]["ties"][0][0][2] += 1
    elif key == "endpoint":
        row["endpoints"]["STTC_MI"]["111_AEsym"][0][4] += 1
    elif key == "shared":
        row["endpoints"]["HYP"]["shared"][0][0] = 0
    else:
        row["cross_output"]["AE"][0][1] = 99999
    with pytest.raises(ValueError):
        audit.check_public(report)


def test_report_tables_from_public_histograms_and_endpoints():
    report = audit._read("ae_pairs")
    md = (PUBLIC / "ae_pairs.md").read_text(encoding="utf-8")
    tables = [[s.strip().replace("−", "-").replace(",", "") for s in line.strip("|").split("|")]
              for line in md.splitlines() if line.startswith("| ")]
    joint, cross, neg, sub = tables[2:11], tables[13:17], tables[19:27], tables[29:]
    keys = ("111", "111_AEamp", "111_AEsym", "111_AEskew", "111_010",
            "100", "100_AEamp", "100_AEsym", "100_AEskew")
    for row, key in zip(joint, keys, strict=True):
        for j, group in enumerate(("STTC_MI", "HYP_no_STTC")):
            v = audit.summary(report, group, key)
            touches = np.sum([r["endpoints"][group][key] for r in report["folds"]], axis=0)[:, 0]
            a, b, c = row[1+3*j:4+3*j]
            assert list(map(int, a.split(" / "))) == [v["fixed"], v["added"]]
            assert int(b) == sum(v["net"])
            assert list(map(int, c.split(" / "))) == touches.tolist()

    for j, row in enumerate(cross + neg):
        if j < 4:
            p, n = (b + "**" for b in f"{j:02b}")
            assert row[:2] == ["有" if v[0] == "1" else "无" for v in (p, n)]
        else:
            p, n = "***", f"{j-4:03b}"
            assert row[0] == n
        a = audit.summary(report, "STTC", "AE", p, n)
        b = audit.summary(report, "STTC", "AE-AEsort", p, n)
        assert list(map(int, row[-5:-2])) == [sum(a["pairs"]), sum(a["net"]), sum(b["net"])]
        assert list(map(float, row[-2:])) == [round(b[k]*1e6, 3) for k in ("delta", "contribution")]

    assert len(sub) == 8
    for j, row in enumerate(sub):
        group, prefix = ("STTC_MI", "1") if j < 4 else ("HYP_no_STTC", "0")
        assert row[1] == f"{j%4:02b}"
        p = prefix + row[1]
        cells = [audit.summary(report, group, "AE", p, prefix+f"{k:02b}") for k in range(4)]
        totals = [audit.summary(report, group, k, p) for k in ("AE", "AE-AEsort", "AE-AEsym", "AE-AEskew")]
        assert list(map(int, row[2:])) == [sum(v["net"]) for v in cells + totals]
