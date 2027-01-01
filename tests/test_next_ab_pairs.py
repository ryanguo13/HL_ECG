"""Synthetic and public-only checks of grouped-fit AB ranking intersections."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ab_pairs as audit


def test_five_arm_ordinal_states_and_half_ties():
    states = np.array(list(product((-1, 0, 1), repeat=5)))
    states = np.repeat(states, 1 + np.arange(len(states)) % 13, axis=0)
    actual = audit._cell(states.T, np.zeros((5, 1)))
    counts = Counter()
    for row in states:
        for level in (0, .5):
            bits = "".join(str(int((1 - int(s)) / 2 > level)) for s in row)
            counts[int(bits, 2)] += 1
    assert actual["rank2"] == [counts[i] for i in range(32)]
    assert actual["ties"] == (states == 0).sum(axis=0).tolist()
    for base, targets in [(0, (1, 2, 3, 4)), (1, (2, 3))]:
        data = audit._contrast(actual["rank2"], base, targets)
        assert len(data["masks"]) == 2 ** len(targets) - 1
        assert (data["all_correct"] + data["all_wrong"]
                + sum(r["fixed"] + r["introduced"] for r in data["masks"].values())) == len(states)
        for j, arm in enumerate(targets):
            delta = (states[:, arm] - states[:, base]) / 2
            selected = [r for k, r in data["masks"].items() if k[j] == "1"]
            assert sum(r["fixed"] for r in selected) == delta[delta > 0].sum()
            assert sum(r["introduced"] for r in selected) == -delta[delta < 0].sum()


def test_reversal_and_new_change_are_separate_even_on_ties():
    # First two pairs explicitly undo an AB change. The others start with an
    # unchanged score ordering. ABabs is omitted from this comparison.
    raw = np.array([[1, -1, 1, 1, 0], [-1, 1, -1, -1, 0],
                    [-1, -1, 0, 1, 0], [1, 1, 0, -1, 0]]).T
    rank = audit._cell(raw, np.zeros((5, 1)))["rank2"]
    result = audit._contrast(rank, 1, (2, 3))["masks"]
    assert result["11"] == dict(fixed=1.5, introduced=1.5, net=0, undo_added=1, undo_fixed=1)
    assert result["01"] == dict(fixed=.5, introduced=.5, net=0, undo_added=0, undo_fixed=0)
    assert result["10"]["fixed"] == result["10"]["introduced"] == 0


def _sample(i):
    labels = np.array([[0, 1, 0, 0, 0], [0, 1, 1, 0, 0], [1, 0, 0, 0, 0],
                       [0, 0, 0, 0, 1], [0, 0, 1, 0, 0], [1, 0, 0, 1, 1]], bool)
    y = np.repeat(labels, [4+i, 3, 5, 7+i, 4, 2], axis=0)
    y[4+i, 0] = True
    x = np.arange(len(y)) + i
    raw = np.stack([(x * j + 3*i) % (j+3) for j in range(1, 6)])
    return y, raw


def test_eight_cells_include_mixed_norm_once_and_preserve_label_roles():
    y, raw = _sample(0)
    p = audit._partition(y, raw)
    assert p == audit._partition(y[::-1], raw[:, ::-1])
    assert p["positive"] == dict(only=4, other=3)
    assert p["negative"] == dict(norm=5, hyp=7, rest=4, mixed=2)
    assert p["mi_with_norm"] == 1
    assert audit._row(p, "MI")["pairs"] == 7*18
    assert audit._row(p, "MI_only")["pairs"] == 4*11
    assert audit._row(p, "MI_norm")["pairs"] == 7*5
    assert audit._row(p, "only/hyp")["pairs"] == 4*7
    assert audit._row(p, "other/rest")["pairs"] == 3*4
    with pytest.raises(ValueError, match="finite"):
        audit._partition(y, raw + np.nan)
    y[4, 2] = False
    with pytest.raises(ValueError, match="NORM"):
        audit._partition(y, raw)


def _direct(y, raw, skip=None):
    pos = np.flatnonzero(y[:, 1] & (y.sum(axis=1) == 1))
    neg = np.flatnonzero(y[:, 4] & ~y[:, 0] & ~y[:, 1])
    pairs = [(p, n) for p in pos for n in neg if skip not in (p, n)]
    net = sum(int(np.sign(raw[1, p] - raw[1, n])) - int(np.sign(raw[0, p] - raw[0, n])) for p, n in pairs)
    return Fraction(net, 2), Fraction(net, 2*len(pairs)), pos, neg


def test_unequal_folds_and_every_fixed_head_deletion_match_naive_pair_counts():
    data = [_sample(i) for i in range(5)]
    parts = [audit._partition(*item) for item in data]
    result = audit._summarize(parts)["hyp"]
    original = [_direct(*item) for item in data]
    gain = sum(r[0] for r in original)
    mean = sum(r[1] for r in original) / 5
    assert result["delta"] == float(mean)
    assert result["pooled_delta"] == float(gain / sum(len(r[2])*len(r[3]) for r in original))
    for i, r in enumerate(original):
        assert result["omit_fold"][i] == dict(net=gain-r[0], delta=float((5*mean-r[1])/4))
    for j, side in enumerate(audit.SIDES):
        values, nets = [], []
        for item, r in zip(data, original, strict=True):
            for skip in r[2+j]:
                net, delta, *_ = _direct(*item, skip)
                values.append(mean + (delta-r[1])/5)
                nets.append(gain + net-r[0])
        assert result[side] == dict(
            n=len(values), minimum=float(min(values)), maximum=float(max(values)),
            reversed=sum(v*mean < 0 for v in values), tied=values.count(0),
            net_min=min(nets), net_max=max(nets), net_reversed=sum(n*gain < 0 for n in nets),
            net_tied=nets.count(0))


def test_public_projections_joint_counts_and_full_restoration():
    data = audit._read("ab_pairs")
    audit.check_public(data)
    s = data["summary"]
    views = s["views"]
    cells = [p + "/" + n for p, n in product(audit.POS, audit.NEG)]
    assert [views[k]["arms"]["AB"]["net"] for k in cells] == [-651, -10, 1438, 58, -953, -192, 527, 7]
    for name, row in views.items():
        arms, masks = row["arms"], row["vs_ab"]["masks"]
        for key, arm in (("10", "ABs"), ("01", "ABpool")):
            assert masks[key]["net"] + masks["11"]["net"] == arms[arm]["net"] - arms["AB"]["net"]
            assert masks[key]["undo_fixed"] + masks["11"]["undo_fixed"] == (
                arms["AB"]["fixed"] - arms[arm]["retained_ab_fixed"])
            assert masks[key]["undo_added"] + masks["11"]["undo_added"] == (
                arms["AB"]["introduced"] - arms[arm]["retained_ab_added"])
        if name == "MI":
            for k, arm in arms.items():
                assert sum(views[c]["arms"][k]["mi_contribution"] for c in cells) == pytest.approx(
                    arm["delta"], abs=1e-18)
    assert views["MI"]["vs_ab"]["masks"]["11"] == dict(
        fixed=8717, introduced=7268, net=1449, undo_added=7315, undo_fixed=5904)
    assert views["MI_only"]["vs_off"]["masks"]["1110"]["net"] == 774
    assert views["MI_only"]["vs_off"]["masks"]["1111"]["net"] == 653
    assert s["joint"]["-+"] == dict(n=91, norm=-205, abnormal=352)
    assert s["hyp"]["pooled_delta"] < 0 < s["hyp"]["delta"]
    assert [r["delta"] < 0 for r in s["hyp"]["omit_fold"]] == [False, False, True, True, True]
    assert [s["hyp"][side]["reversed"] for side in audit.SIDES] == [0, 1]
    assert [s["hyp"][side]["net_reversed"] for side in audit.SIDES] == [37, 71]


@pytest.mark.parametrize("target", ["order", "cell", "joint", "hist", "support", "ties", "summary"])
def test_public_drift_is_rejected(target):
    data = audit._read("ab_pairs")
    p = data["partitions"][0]
    if target == "order":
        data["models"].reverse()
    elif target == "cell":
        mask = p["cells"]["only/hyp"]["rank2"]
        mask[0] -= 2
        mask[31] += 2
    elif target == "joint":
        p["joint"]["++"]["norm"] += 1
    elif target == "hist":
        p["hyp_hist2"]["positive"]["0"] += 1
    elif target == "support":
        p["negative"]["mixed"] += 1
    elif target == "ties":
        p["cells"]["only/rest"]["ties"][0] += 1
    else:
        data["summary"]["hyp"]["positive"]["reversed"] += 1
    with pytest.raises(ValueError):
        audit.check_public(data)
