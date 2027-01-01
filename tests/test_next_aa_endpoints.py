"""AA endpoint audits use synthetic ranks and public grouped-fit aggregates only."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import aa_endpoints as audit


def test_three_arm_half_layers_include_both_near_boundaries():
    states = np.array(list(product((.02, 0., -.02), repeat=3)))
    scores = np.repeat(states, 1 + np.arange(len(states)) % 7, axis=0)
    scores = np.vstack((scores, [.02001, 0, -.02], [-.02001, .02, 0]))
    cell = audit._cell(scores.T, np.zeros((3, 1)))
    expected = Counter()
    near = Counter()
    for row in scores:
        for wrong in (row <= 0, row < 0):
            bits = int("".join(str(int(v)) for v in wrong), 2)
            expected[bits] += 1
            if abs(row[0]) <= .02:
                near[bits] += 1
    assert cell["full"] == [expected[i] for i in range(8)]
    assert cell["near"] == [near[i] for i in range(8)]
    assert cell["ties"] == (scores == 0).sum(axis=0).tolist()


def _fixture(extra=0):
    labels = np.array([[0, 1, 0, 0, 0], [0, 1, 1, 0, 0], [1, 0, 0, 0, 0],
                       [0, 0, 0, 0, 1], [0, 0, 1, 0, 0], [1, 0, 1, 0, 1]], bool)
    y = np.repeat(labels, [2 + extra, 3, 4, 5, 6, 7 + extra], axis=0)
    y[2 + extra, 0] = True  # An MI + STTC + NORM positive stays in the other-MI group.
    x = np.arange(len(y)) + extra
    raw = np.stack((x % 5, (3*x + 1) % 7, (2*x + 2) % 7)) / 100
    return y, raw


def test_mixed_norm_kept_separate_and_each_endpoint_once():
    y, raw = _fixture()
    part = audit._partition(y, raw)
    assert part["positive"] == {"only": 2, "other": 3}
    assert part["mi_with_norm"] == 1
    assert part["negative"] == {"norm": 4, "hyp": 5, "rest": 6, "mixed": 7}
    assert audit._row(part, "only/hyp")["pairs"] == 10
    assert audit._row(part, "MI_only")["pairs"] == 22
    assert audit._row(part, "MI_norm")["pairs"] == 20
    assert audit._row(part, "MI")["pairs"] == 110
    assert audit._partition(y[::-1], raw[:, ::-1]) == part
    summary = audit._summarize([part])["views"]
    assert sum(summary[c]["net"]["AA-AAperm"] for c in audit.CELLS) == summary["MI"]["net"]["AA-AAperm"]
    for k, rows in summary["MI"]["endpoints"].items():
        for side, r in rows.items():
            assert r["better"] + r["same"] + r["worse"] == summary["MI"][side]
            assert r["gains"] - r["losses"] == summary["MI"]["net"][k]


def _direct(y, raw):
    pos = np.where(y[:, 1])[0]
    neg = np.where(~y[:, 1])[0]
    net = sum(int(np.sign(raw[1, a] - raw[1, b])) - int(np.sign(raw[2, a] - raw[2, b]))
              for a in pos for b in neg)
    return Fraction(net, 2 * len(pos) * len(neg))


def test_exact_single_deletion_matches_every_brute_force_fold():
    data = [_fixture(i) for i in range(5)]
    parts = [audit._partition(*d) for d in data]
    actual = audit._summarize(parts)["views"]["MI"]["delete"]
    rates = [_direct(*d) for d in data]
    base = sum(rates) / 5
    assert actual["delta"] == float(base)
    for side in audit.SIDES:
        changed = []
        for (y, scores), rate in zip(data, rates, strict=True):
            for i in np.where(y[:, 1] == (side == "positive"))[0]:
                keep = np.arange(len(y)) != i
                changed.append(base + (_direct(y[keep], scores[:, keep]) - rate) / 5)
        assert actual[side] == dict(n=len(changed), minimum=float(min(changed)), maximum=float(max(changed)),
                                    reversed=sum(x * base < 0 for x in changed), tied=changed.count(0))


def test_exact_tie_after_deletion_is_not_a_reversal():
    y, scores = _fixture()
    scores.fill(0)
    scores[1, 0] = .5
    row = audit._summarize([audit._partition(y, scores)])["views"]["MI"]["delete"]
    assert row["positive"]["tied"] == 1
    assert row["positive"]["reversed"] == row["negative"]["reversed"] == 0
    assert row["negative"]["tied"] == 0


def test_joint_sign_intersection_counts_both_tradeoff_directions():
    joint = audit._joint(np.array([7, -8, 0, 0, 2]), np.array([-1, 3, -6, 0, -4]))
    assert joint["+-"] == dict(n=2, norm=4.5, hyp=-2.5)
    assert joint["-+"] == dict(n=1, norm=-4, hyp=1.5)
    assert joint["0-"] == dict(n=1, norm=0, hyp=-3)
    assert joint["00"]["n"] == 1
    assert sum(v["n"] for v in joint.values()) == 5


def test_invalid_or_unsupported_rows_are_rejected():
    y, scores = _fixture()
    with pytest.raises(ValueError, match="aligned"):
        audit._partition(y, scores + np.nan)
    with pytest.raises(ValueError, match="binary"):
        audit._partition(y & False, scores)
    with pytest.raises(ValueError, match="empty"):
        audit._partition(y[1:], scores[:, 1:])


def test_public_masks_denominators_and_endpoint_results():
    report = audit._read("aa_endpoints")
    audit.check_public(report)
    views = report["summary"]["views"]
    assert [views[c]["net"]["AA-AAperm"] for c in audit.CELLS] == [351, -98, 65, 17, 119, -126, -332, -6]
    assert sum(views[c]["mi_contribution"] for c in audit.CELLS) == pytest.approx(
        views["MI"]["delete"]["delta"], abs=1e-18)
    assert sum(views["MI"]["near"].values()) == 141987
    assert views["MI"]["near_net"]["AA-AAperm"] == 321
    assert views["MI"]["full"]["all_wrong"] == 630538
    assert views["MI"]["near"]["all_correct"] == 56425
    for name, expected in (("MI", [747, 1017]), ("MI_only", [111, 63]),
                           ("MI_norm", [0, 0]), ("only/hyp", [0, 0])):
        assert [views[name]["delete"][k]["reversed"] for k in audit.SIDES] == expected


@pytest.mark.parametrize("target", ["hist", "near", "joint", "support", "summary"])
def test_changed_public_aggregates_are_rejected(target):
    report = audit._read("aa_endpoints")
    p = report["partitions"][0]
    if target == "hist":
        p["hist2"]["MI"]["AA-AAperm"]["negative"]["0"] += 1
    elif target == "near":
        p["cells"]["only/rest"]["near"][0] += 1
    elif target == "joint":
        p["joint"]["only"]["+-"]["n"] += 1
    elif target == "support":
        p["negative"]["hyp"] += 1
    else:
        report["summary"]["views"]["MI"]["delete"]["positive"]["reversed"] += 1
    with pytest.raises(ValueError):
        audit.check_public(report)
