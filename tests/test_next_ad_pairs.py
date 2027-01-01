"""Synthetic half-pair and matching checks plus public-only AD regression tests."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ad_pairs as audit


def test_only_mi_negatives_disjoint_and_all_mi_positive_against_pure_norm():
    labels = np.array([v for v in product((0, 1), repeat=5) if any(v)], bool)
    cells = audit._sides(labels)
    for k, (p, n) in cells.items():
        if k == "NORM":
            np.testing.assert_array_equal(p, labels[:, 1])
            assert labels[n].astype(int).tolist() == [[1, 0, 0, 0, 0]]
        else:
            assert labels[p].astype(int).tolist() == [[0, 1, 0, 0, 0]]
            h, s, c = map(int, k)
            assert labels[n].astype(int).tolist() == [[0, 0, s, c, h]]
    with pytest.raises(ValueError, match="binary"):
        audit._sides(labels.astype(int))


def test_all_strict_and_tied_orders_and_both_endpoint_sums():
    levels = np.array(list(product((-1, 0, 1), repeat=6)))
    scores = np.vstack((levels, np.zeros(6)))
    cell, (pos, neg), _ = audit._cell(scores, np.arange(len(levels)), np.array([len(levels)]))
    hist = np.zeros((32, 2), int)
    expected = np.zeros_like(pos)
    for i, row in enumerate(levels):
        for threshold in (0, .5):
            base, *others = (1-row)/2 > threshold
            change = [bit != base for bit in others]
            state = int("".join(str(int(x)) for x in change), 2)
            hist[state, int(not base)] += 1
            expected[i, :, int(not base)] += [change[0], all(change[:3])]
    np.testing.assert_array_equal(cell["hist2"], hist)
    np.testing.assert_array_equal(cell["ties"], (levels == 0).sum(0))
    np.testing.assert_array_equal(pos, expected)
    np.testing.assert_array_equal(neg[0], expected.sum(0))
    assert (pos[:, 0, 0]-pos[:, 0, 1]).tolist() == (levels[:, 1]-levels[:, 0]).tolist()
    with pytest.raises(ValueError, match="support"):
        audit._cell(scores, np.arange(len(levels)), np.empty(0, int))


def test_shared_positive_is_counted_once_across_types_even_if_net_zero():
    scores = np.array([[0.]*6, [1., -1., -1., -1., 1., 1.], [-1., 1., 1., 1., 1., -1.]])
    parts = [audit._cell(scores, np.array([0]), np.array([j]))[1] for j in (1, 2)]
    for positive, negative in audit._incident(parts):
        assert positive == [1, 1, 0, 0, 2, 2, 0, 0]
        assert negative == [2, 0, 1, 1, 2, 2, -2, 2]


def test_match_signed_bins_preserve_type_and_equalize_positive_then_strata():
    # Positive 0 has two shared bands, with different pair counts, and positive 1 just one.
    # Further candidates have the wrong sign, type or positive. They cannot enter by proximity.
    p = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5])
    role = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    a = np.array([.005, .004, .002, .006, .010, -.001, -.005, .002, -.002, .001, .002, .003, .002])
    d = np.tile(a[:, None], (1, 6))
    d[:2, 1] = -.001
    d[5, 1] = 0
    kind = np.zeros(len(p), int)
    kind[10] = 1
    row = audit._match(p, np.arange(6, 6+len(p)), d, kind, role)
    assert (row["positives"], row["negatives"], row["strata"]) == (2, 7, 3)
    assert row["pairs"] == [4, 3] and row["net2"] == [-3, 0]
    # Equalizing the two positives cancels one band's two losses against one half win.
    np.testing.assert_array_equal(np.array(row["means"])[:, 2:4], [[.5, 0], [.5, 0]])
    audit._check_match(row)
    with pytest.raises(ValueError, match="common"):
        audit._match(p[7:], np.arange(6), d[7:], kind[7:], role[7:])


def test_strict_changes_and_controls_exclude_ties_and_partial_flips():
    scores = np.array([[.003, -.001, -.001, -.001, 0, -.001],
                       [.002, .002, .001, .003, -.001, .002],
                       [.005, -.002, -.001, 0, -.001, -.001],
                       [.003, -.001, .001, -.001, -.001, -.001]])
    d = np.vstack((scores, -scores))
    near = {k: (np.zeros(8, int), np.arange(8)+1+8*j, d)
            for j, k in enumerate((*audit.TYPES, "NORM"))}
    controls, swaps = audit._matches(near)
    for direction, sign in (("repair", 1), ("regression", -1)):
        row = controls["hyp"][direction]
        assert row["pairs"] == row["eligible"] == [4, 4]
        assert row["strata"] == 4 and row["positives"] == 1
        assert row["means"][0][3:] == [sign, .5*sign, sign]
        assert row["means"][1][3:] == [0, sign, 0]
        audit._check_match(row, direction)
    assert swaps["110"]["pairs"] == [8, 8]


def test_released_folds_restore_cells_and_intersections_without_oof():
    report = audit._read("ad_pairs")
    audit.check_public(report)
    for keys, counts in ((audit.PANELS["MI_only"], (-37, -372, -184)),
                         (audit.HYP, (-159, -175, -81)), (("NORM",), (1441, 1001, 773))):
        for start, expected in zip((16, 28, 31), counts, strict=True):
            row = audit.summary(report, keys, slice(start, None))
            assert row["fixed"] - row["added"] == sum(row["net"]) == expected
    hyp = audit.summary(report, audit.HYP)
    assert hyp["net"] == [18, -141, 77, -125, 12]
    assert hyp["delta"] == float(sum(Fraction(int(n), d) for n, d in
                                     zip(hyp["net"], hyp["pairs"], strict=True))/5)
    assert hyp["delta"] != sum(hyp["net"]) / sum(hyp["pairs"])
    assert audit.summary(report, ("110",))["net"] == [11, -149, 98, -104, -12]
    assert audit.summary(report, ("111",))["net"] == [-17, -15, -47, -37, 8]
    assert not any(sum(c["ties"]) for r in report["folds"] for c in r["cells"].values())
    assert [sum(r["swaps"][k]["positives"] for r in report["folds"]) for k in ("110", "111")] == [848, 403]


@pytest.mark.parametrize("part", ["hist", "incident", "control", "swap"])
def test_public_validation_rejects_drift(part):
    report = audit._read("ad_pairs")
    row = report["folds"][1]
    if part == "hist":
        row["cells"]["110"]["hist2"][0][1] -= 2
        row["cells"]["110"]["hist2"][3][1] += 2
    elif part == "incident":
        row["incident2"]["110"][1][1][4] += 2
    elif part == "control":
        row["controls"]["norm"]["repair"]["net2"][0] -= 2
    else:
        row["swaps"]["110"]["means"][0][0] = -.2
    with pytest.raises(ValueError):
        audit.check_public(report)
