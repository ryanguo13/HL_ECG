"""Check decision changes, disjoint pair tables and the shared endpoints using public sums."""

import numpy as np
import pytest

from scripts.next_hl.ai_threshold import (
    ARMS, GROUPS, HYP, MI, STTC, _group, _overlap, _pair_cell, _read, _strata, _sttc_cells,
)
from scripts.next_hl.split import PUBLIC


def test_fixed_support_half_ties_and_endpoint_allocation():
    x = np.zeros((3, 4, 5))
    x[:, :, HYP] = [[0, 1, 0, 1], [0, 1, 0, 1], [2, 1, 1, 1]]
    p = np.full_like(x, .5)
    p[1, :2, HYP] = [.05, .051]
    p[1, 3, HYP] = .51
    pos = np.array([True, True, False, False])
    row, net = _pair_cell(x, p, pos, ~pos, 0)
    np.testing.assert_array_equal(net, [1.5, -.5])
    assert row["fixed"] == 1.5 and row["introduced"] == .5
    assert row["tiny_n"] == row["tiny_pairs"] == 1
    assert row["tiny_net"] == .5 and row["tiny_positive_effect"] == .75
    assert row["low"] == 0


def test_membership_of_both_sttc_roles_and_empty_subgroups():
    labels = np.zeros((4, 5), bool)
    labels[:, MI] = True
    labels[[0, 3], HYP] = labels[[0, 2], STTC] = True
    raw = np.zeros((3, 4, 5))
    raw[2, 0, HYP] = raw[2, 3, STTC] = 1
    raw[2, 3, HYP] = raw[2, 0, STTC] = -1
    cells, roles = _strata(labels, raw, np.zeros_like(raw), 0)
    assert cells["1101"]["net"] == .5 and cells["0100"]["net"] == -.5
    assert roles["110"]["by_sttc"]["n"][2][0] == roles["010"]["by_sttc"]["n"][0][0] == 1
    assert np.sum(roles["111"]["full_hyp"]["n"]) == 0
    assert _sttc_cells(labels, raw, 0)["11"]["net"] == -.5
    with pytest.raises(ValueError):
        _overlap(np.ones(2), np.zeros(1))


def test_strict_cut_and_interaction():
    labels = np.zeros((2, 5), bool)
    labels[0, HYP] = True
    raw = np.zeros((3, 2, 5))
    raw[2, :, HYP] = [1, 2]
    cuts = np.zeros((3, 5))
    cuts[2, HYP] = 1
    c = _group(labels, raw, cuts, "HYP", 0, None)["corners"]
    assert c["old"] == dict(fn=1, fp=0) and c["new"] == dict(fn=1, fp=1)
    assert c["mean_score_effect"] == dict(fn=-.5, fp=1)
    assert c["mean_cut_effect"] == dict(fn=.5, fp=0)


@pytest.fixture(scope="module")
def public():
    return _read("ai_threshold")["comparisons"], _read("bend_cases")


@pytest.mark.parametrize("base", ARMS[:2])
@pytest.mark.parametrize("g", GROUPS)
def test_folds_and_threshold_corners(public, base, g):
    audited, ref = public
    group = audited[base]["groups"][g]
    summary = group["summary"]
    rates = []
    for i, row in enumerate(group["folds"]):
        c = row["corners"]
        for k in ("fn", "fp"):
            assert c["mean_score_effect"][k] == (
                c["score_only"][k]-c["old"][k]+c["new"][k]-c["cut_only"][k])/2
            assert c["mean_score_effect"][k] + c["mean_cut_effect"][k] == c["new"][k]-c["old"][k]
        net = summary["all"]["net"][i]
        assert row["pairs"] == row["positive"] * row["negative"]
        assert net == sum(summary[k]["net"][i] for k in ("low", "high", "opposite", "crossing"))
        assert summary["opposite"]["net"][i] == 0
        rates.append(net / row["pairs"])
        if g in ref["groups"]:
            panel = ref["groups"][g]["folds"][i]
            a, b = [panel["arms"][k] for k in (base, "AI")]
            assert a["loss"] - b["loss"] == net and panel["pairs"] == row["pairs"]
            for k in ("fn", "fp"):
                assert (c["old"][k], c["new"][k]) == (a[k], b[k])
        else:
            all_h, absent = [audited[base]["groups"][k]["folds"][i] for k in ("HYP", "HYP_no_STTC")]
            for corner in c:
                for k in ("fn", "fp"):
                    assert c[corner][k] + absent["corners"][corner][k] == all_h["corners"][corner][k]
    assert np.mean(rates) == pytest.approx(summary["all"]["mean_contribution"], abs=1e-15)


@pytest.mark.parametrize("base", ARMS[:2])
def test_pair_denominators_and_dual_roles(public, base):
    audited, ref = public
    body = audited[base]
    for i, (h, s, roles) in enumerate(zip(body["cells"], body["sttc_mi"], body["roles"], strict=True)):
        for rows, group in ((h, "HYP"), (s, "STTC_MI")):
            assert sum(v["pairs"] for v in rows.values()) == ref["groups"][group]["folds"][i]["pairs"]
            assert sum(v["net"] for v in rows.values()) == body["groups"][group]["summary"]["all"]["net"][i]
            for cell in rows.values():
                assert cell["net"] == cell["fixed"] - cell["introduced"]
                assert cell["pairs"] == cell["positive"] * cell["negative"]
        for k, row in h.items():
            assert row["tiny_pairs"] <= row["pairs"] and row["tiny_fixed"] <= row["fixed"]
            if k[0] == k[-1] == "0":
                earlier = ref["hyp_no_sttc_by_positive"][k[1:3]]["folds"][i]
                assert row["net"] == earlier["vs"][base]["net"]
        for k, row in roles.items():
            for scope in ("by_sttc", "full_hyp"):
                t = row[scope]
                assert np.sum(t["n"]) == h[k+"0"]["positive"]
                assert np.sum(t["hyp"]) == sum(h[k+b]["net"] for b in (k[0] if scope == "by_sttc" else "01"))
                assert np.sum(t["sttc"]) == np.sum(row["by_sttc"]["sttc"])
        for a in "01":
            # STTC negatives are the second digit. Only the indicated margin is counted.
            assert sum(np.sum(v["by_sttc"]["sttc"]) for k, v in roles.items() if k[0] == a) == sum(
                v["net"] for k, v in s.items() if k[1-int(a)] == "1")


def test_common_extreme_band_and_sttc_intersection(public):
    audited, _ = public
    for b, expected, sttc in (("AC", 2091, [147, -23, 151, -9]), ("AIsame", 169, [4, -7, -15, -1])):
        cells = [v for row in audited[b]["cells"] for v in row.values()]
        assert sum(r["tiny_pairs"] for r in cells) == 1_108_218
        assert sum(r["tiny_net"] for r in cells) == expected
        assert [sum(r[k]["net"] for r in audited[b]["sttc_mi"]) for k in ("00", "01", "10", "11")] == sttc


def test_report_tables_match_fold_sums(public):
    audited, _ = public
    report = (PUBLIC / "ai_threshold.md").read_text(encoding="utf-8")
    lines = [[s.strip().replace("−", "-").replace(",", "") for s in line.split("|")[1:-1]]
             for line in report.splitlines() if line.startswith("| ")]
    labels = {"无 STTC 的 HYP": "HYP_no_STTC", "有 STTC 的 HYP": "HYP_with_STTC",
              "伴 MI 的 STTC": "STTC_MI", "HYP": "HYP"}
    checked = 0
    for row in lines:
        if row[0] in ARMS[:2]:
            folds = audited[row[0]]["groups"][labels[row[1]]]["folds"]
            for key, cell in zip(("old", "score_only", "cut_only", "new", "mean_score_effect",
                                  "mean_cut_effect"), row[2:], strict=True):
                assert list(map(float, cell.split("/"))) == [
                    sum(f["corners"][key][outcome] for f in folds) for outcome in ("fn", "fp")]
        elif row[0][0] in "01":
            key = row[0].replace(" / ", "")
            for k, field in enumerate(("positive", "tiny_n"), 1):
                assert int(row[k]) == sum(f[key+"0"][field] for f in audited["AC"]["cells"])
            for j, cell in enumerate(row[3:]):
                folds = audited[ARMS[j//2]]["cells"]
                field = ("net", "tiny_net")[j % 2]
                assert list(map(int, cell.split("/"))) == [sum(f[key+b][field] for f in folds) for b in "01"]
        elif row[0] in ("是", "否", "合计"):
            key = "".join("1" if s == "是" else "0" for s in row[:2])
            for j, base in enumerate(ARMS[:2]):
                body = audited[base]
                if len(row) == 5:
                    cells = [f[key] for f in body["sttc_mi"]]
                    fixed, added, pairs = [int(sum(c[k] for c in cells)) for k in ("fixed", "introduced", "pairs")]
                    assert int(row[2]) == pairs
                    assert row[3+j] == f"{fixed-added:+d}（{fixed} / {added}）"
                else:
                    cells = [[v for k, v in f.items() if row[0] == "合计" or k[0]+k[-1] == key]
                             for f in body["cells"]]
                    pairs, tiny, net, low = [int(sum(c[k] for f in cells for c in f))
                                             for k in ("pairs", "tiny_pairs", "net", "tiny_net")]
                    rates = [sum(c["net"] for c in f)/r["pairs"] for f, r in zip(
                        cells, body["groups"]["HYP"]["folds"], strict=True)]
                    assert [int(row[2]), int(row[3])] == [pairs, tiny]
                    assert row[4+2*j:6+2*j] == [f"{net:+d}（{low:+d}）", f"{1e6*np.mean(rates):+.2f}"]
        else:
            continue
        checked += 1
    assert checked == 25
