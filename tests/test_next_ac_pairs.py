"""Independent ordinal examples and public-only checks of AC pair intersections."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.next_hl import ac_pairs as audit


def test_five_panels_include_mixed_labels_only_on_the_correct_side():
    y = np.array([[0, 1, 0, 0, 0], [0, 1, 1, 0, 0], [1, 1, 0, 1, 0],
                  [1, 0, 0, 0, 0], [0, 0, 0, 1, 1], [0, 0, 1, 0, 0],
                  [1, 0, 0, 0, 1], [1, 1, 0, 0, 0]], bool)
    actual = {k: [np.flatnonzero(side).tolist() for side in sides]
              for k, sides in audit._sides(y).items()}
    assert actual == {
        "MI": [[0, 1, 2, 7], [3, 4, 5, 6]],
        "MI_only": [[0], [4, 5]],
        "MI_norm": [[0, 1, 2, 7], [3]],
        "MI_only_HYP_neg": [[0], [4]],
        "MI_other_rest": [[1, 2], [5]],
    }
    with pytest.raises(ValueError, match="binary labels"):
        audit._sides(y.astype(int))


def test_all_seven_arm_weak_order_states_keep_tied_half_layers_aligned():
    names = (audit.OFF, *audit.BLOCKS, *audit.CONTROLS)
    positions = [audit.MODELS.index(k) for k in names]
    states = np.array(list(product((-1, 0, 1), repeat=7)))
    raw = np.zeros((len(audit.MODELS), len(states)), int)
    raw[positions] = states.T
    # Give the four discarded bits distinct values, too.
    for j in set(range(len(raw))) - set(positions):
        raw[j] = states[:, j % 7]
    raw = np.repeat(raw, 1 + np.arange(len(states)) % 5, axis=1)
    actual = audit._raw_pattern(raw, np.zeros((len(raw), 1)))
    expected, cube = Counter(), np.zeros((2, 8, 8), int)
    for scores in raw.T:
        losses = (1 - scores) / 2
        for threshold in (0, .5):
            wrong = losses > threshold
            expected["".join(str(int(b)) for b in wrong)] += 1
            off, *arms = wrong[positions]
            flips = [int(b != off) for b in arms]
            d, c, ac, shift, ab, rms = flips
            cube[int(off), 4*d + 2*c + ac, 4*shift + 2*ab + rms] += 1
    assert actual["rank2"] == expected
    assert actual["ties"] == (raw == 0).sum(1).tolist()
    np.testing.assert_array_equal(audit._project(actual), cube)


def test_ties_and_unequal_denominators_reproduce_direct_rank_changes():
    parts, nets, sizes = [], [], []
    fixed, added = Counter(), Counter()
    for i in range(5):
        t = np.arange(11 + 3*i)
        truth = t % 3 == 1
        scores = np.array([(t*(j+2) + i) % (j+4) for j in range(len(audit.MODELS))])
        part = audit.cross_cases._partition(truth, scores, np.full(scores.shape, .5))
        check = audit._raw_pattern(scores[:, truth], scores[:, ~truth])
        assert check == {k: part[k] for k in check}
        parts.append(part)
        diff = scores[:, truth, None] - scores[:, None, ~truth]
        base = np.sign(diff[audit.MODELS.index("AC")])
        sizes.append(base.size)
        net = {}
        for key, d in zip(audit.MODELS, diff, strict=True):
            change = np.sign(d) - base
            fixed[key] += int(change[change > 0].sum())
            added[key] -= int(change[change < 0].sum())
            net[key] = int(change.sum())
        nets.append(net)
    result = audit._panel(audit.cross_cases._summary(parts))
    assert result["pairs"] == sizes
    for key, row in result["from_ac"].items():
        expected = [r[key] for r in nets]
        assert row["fixed"] == fixed[key] / 2
        assert row["introduced"] == added[key] / 2
        assert row["net_by_fold"] == [x / 2 for x in expected]
        assert row["delta"] == float(sum(Fraction(n, 2*d) for n, d in zip(expected, sizes, strict=True))/5)


@pytest.mark.parametrize("bad", [np.empty((11, 0)), np.zeros((10, 1)), np.full((11, 1), np.nan)])
def test_invalid_rank_inputs_fail(bad):
    with pytest.raises(ValueError, match="finite"):
        audit._raw_pattern(bad, np.ones((11, 3)))


def test_rebuild_public_intersections_and_deletion_signs():
    report = audit._read("ac_pairs")
    audit.check_public(report)
    groups = report["groups"]
    for group, expected in zip(audit.GROUPS, [
            (12236, -9772, -1598), (6383, -4415, -1108), (1259, -1701, 224),
            (1627, -1368, -179), (3542, -2636, -529)], strict=True):
        panel = groups[group]
        after = panel["from_ac"]
        assert (panel["vs_off"]["AC"]["net"], after["ACdiag"]["net"], after["ACcross"]["net"]) == expected
        assert not any(panel["ties"])
        assert sum(panel["unchanged"].values()) + sum(
            r["fixed"] + r["introduced"] for r in panel["cells"].values()) == sum(panel["pairs"])
        for keys, cells in [(audit.BLOCKS, panel["cells"]), (audit.CONTROLS, panel["control_cells"])]:
            for j, key in enumerate(keys):
                for field in ("fixed", "introduced", "net"):
                    assert sum(v[field] for b, v in cells.items() if b[j] == "1") == panel["vs_off"][key][field]
        for key, row in panel["ac_overlap"].items():
            for field in ("fixed", "introduced", "net"):
                assert row[field] == sum(v["overlap"][key][field] for b, v in panel["cells"].items()
                                         if b.endswith("1"))
    mi = groups["MI"]
    assert mi["from_ac"]["ACdiag"]["net_by_fold"] == [-2914, -4216, 308, -695, -2255]
    assert mi["from_ac"]["ACcross"]["net_by_fold"] == [-404, -882, -357, -522, 567]
    assert mi["cells"]["011"]["net"] == 6909
    assert mi["cells"]["111"]["introduced"] == 11070
    assert mi["cells"]["001"]["overlap"]["none"]["net"] == -232
    assert groups["MI_only"]["cells"]["001"]["net_by_fold"] == [214, 184, 42, 108, 92]
    assert groups["MI_norm"]["cells"]["001"]["net_by_fold"] == [-106, -60, -401, -105, -246]
    assert groups["MI_only_HYP_neg"]["vs_off"]["ACshift"]["net"] < 0
    assert groups["MI_only_HYP_neg"]["vs_off"]["ACshift"]["delta"] > 0


def test_control_intersection_drift_is_rejected():
    report = audit._read("ac_pairs")
    report["groups"]["MI_norm"]["cells"]["001"]["overlap"]["none"]["net"] += .5
    with pytest.raises(ValueError, match="intersections"):
        audit.check_public(report)
