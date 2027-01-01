"""Synthetic ties and public-only checks for the AH decision and endpoint audit."""

from collections import Counter

import numpy as np
import pytest

from scripts.next_hl.ah_threshold import ARMS, GROUPS, _deltas, _roles, _read, MI, HYP, CD


def test_half_ties_and_reversal():
    pos = np.array([[0, 1], [2, 1]])
    neg = np.array([[0, 1], [1, 1]])
    delta = _deltas(pos, neg)
    np.testing.assert_array_equal(delta, [[.5, 1.], [-.5, 0.]])
    np.testing.assert_array_equal(_deltas(pos[::-1], neg[::-1]), -delta)


def test_shared_endpoints_in_fold_order():
    labels = np.zeros((5, 5), bool)
    labels[[0, 1, 4], MI] = True
    labels[[0, 2, 4], HYP] = True
    labels[4, CD] = True
    roles = _roles(labels, np.array([-2, 8, 1]), np.array([1, -4, 0]))
    assert roles["cd"]["signs"][2][1] == roles["no_cd"]["signs"][0][2] == 1
    assert roles["cd"]["hyp"]["net"] == 1 and roles["no_cd"]["sttc"]["net"] == 1


@pytest.mark.parametrize("group", GROUPS)
def test_reconstruct_changes(group):
    ref, data = _read("lag_cases"), _read("ah_threshold")
    g = data["groups"][group]
    for key, block in g["comparisons"].items():
        old, new = key.split("_to_")
        summary = block["summary"]
        totals = []
        for i, row in enumerate(ref["groups"][group]["folds"]):
            a, b = [row["arms"][k] for k in (old, new)]
            net = a["loss"] - b["loss"]
            totals.append(net/row["pairs"])
            assert net == summary["all"]["net"][i] == sum(
                summary[k]["net"][i] for k in ("low", "high", "crossing", "opposite"))
            c = block["folds"][i]["corners"]
            for field in ("fn", "fp"):
                assert (c["old"][field], c["new"][field]) == (a[field], b[field])
                assert c["mean_score_effect"][field] + c["mean_cut_effect"][field] == b[field]-a[field]
            if key == "AHrev_to_AH":
                e = g["endpoints"][i]
                assert e["all"]["positive"]["net"] == e["all"]["negative"]["net"] == net
                if group == "HYP_no_STTC":
                    for column in ("positive", "extreme"):
                        for metric in ("n", "net", "gain", "damage"):
                            assert e["all"][column][metric] == sum(
                                r[column][metric] for k, r in e.items() if k != "all")
                    for cd, label in enumerate(("no_cd", "cd")):
                        role = data["roles"][i][label]
                        assert role["hyp"] == e[f"mi1_cd{cd}"]["positive"]
                        assert np.sum(role["signs"]) == role["sttc"]["n"] == role["hyp"]["n"]
        assert summary["all"]["mean_contribution"] == pytest.approx(np.mean(totals), abs=1e-15)


def test_actual_intersections():
    data = _read("ah_threshold")
    assert data["arms"] == list(ARMS)
    for cohort, n in (("new_fn", 43), ("recovered_fn", 11)):
        h = sum((Counter(row[cohort]) for row in data["tracked"]), Counter())
        assert sum(h.values()) == n
        assert sum(v for bits, v in h.items() if bits[1] != bits[3]) == 0
        assert sum(v for bits, v in h.items() if bits[2] != bits[3]) == int(n == 43)


def test_concentration_and_denominators():
    rows = _read("ah_threshold")["groups"]["HYP_no_STTC"]["endpoints"]
    for key, net, low, trimmed, ppm in (("all", -481, -497, 52, 35.275),
                                        ("mi1_cd1", -365, -344, 40, 206.819)):
        selected = [r[key] for r in rows]
        assert sum(r["positive"]["net"] for r in selected) == net
        assert sum(r["extreme"]["net"] for r in selected) == low
        rest = [r["positive"]["net"] - r["positive"]["lowest"] for r in selected]
        assert sum(rest) == trimmed
        sizes = [r["pairs"]*(1-1/r["positive"]["n"]) for r in selected]
        assert 1e6*np.mean(np.array(rest)/sizes) == pytest.approx(ppm, abs=.001)
