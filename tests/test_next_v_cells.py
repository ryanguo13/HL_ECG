"""V error intersections, half ties and a cache-free reconciliation of the public report."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import v_cells as audit


def test_six_arm_joint_table_with_all_tie_states_and_unrelated_bits():
    states = np.array(list(product((0., .5, 1.), repeat=6)))
    costs = np.repeat(states, 1 + np.arange(len(states)) % 5, axis=0)
    truth = np.arange(len(costs)+1) < len(costs)
    raw = np.ones((len(audit.MODELS), len(truth)))
    raw[:, -1] = 0
    for j, name in enumerate(audit.ORDER):
        raw[audit.MODELS.index(name), :-1] = .5 - costs[:, j]
    raw[audit.MODELS.index("T"), ::3] *= -1
    raw[audit.MODELS.index("Vdup"), ::7] = 0
    part = audit._partition(truth, raw, np.full_like(raw, .5))
    projected = audit._project(part)
    assert (audit.BITS @ projected / 2).tolist() == costs.sum(0).tolist()
    assert audit._project(part, "fn")[-1] == len(costs)  # p == .5 is negative
    assert audit._project(part, "fp")[0] == 1

    states = ("correct", "added", "fixed", "shared")
    wanted = {k: [0.] * 4 for k in states}
    changed = {k: {s: [0.] * 4 for s in ("fixed", "added")} for k in ("111", "101", "011", "001")}
    for cut in (0., .5):
        for base, r, d, v, raw, cat in (costs > cut).astype(int):
            key = states[2*base + v]
            wanted[key][2*raw + cat] += .5
            if base != v:
                changed[f"{r ^ base}{d ^ base}1"][key][2*raw + cat] += .5
    assert audit._joint(projected / 2) == dict(by_v=wanted, flips=changed)


def test_exact_negative_intersections_exclude_norm_and_comorbid_mi():
    # Two eligible positives followed by all seven nonempty STTC/CD/HYP subsets.
    extra = [[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0, 0]]
    y = np.array([[0, 1, 0, 0, 0]]*2 + [[0, 0, *p] for p in product((0, 1), repeat=3) if any(p)]
                 + extra, bool)
    raw = np.zeros((len(audit.MODELS), *y.shape))
    raw[:, 2:9, 1] = np.arange(-3, 4)
    prob = np.full_like(raw, .5)
    expected = audit._partition(y[:9, 1], raw[:, :9, 1], prob[:, :9, 1])
    cells = audit._split(y, raw, prob, expected)
    assert all(c["negative"] == 1 and sum(c["rank2"]) == 4 for c in cells.values())
    assert [cells[k]["rank2"][-1] for k in ("HYP", "CD", "CD+HYP", "STTC", "STTC+HYP",
                                            "STTC+CD", "STTC+CD+HYP")] == [0, 0, 0, 2, 4, 4, 4]
    expected["ties"][0] += 1
    with pytest.raises(ValueError, match="11-arm"):
        audit._split(y, raw, prob, expected)
    with pytest.raises(ValueError, match="labels"):
        audit._split(y & False, raw, prob, expected)


def test_folds_use_own_denominators_and_no_pooled_ranking():
    counts = np.zeros((5, audit.WIDTH), np.int64)
    counts[0, 4] = 2  # only V incorrect
    counts[1:, 4] = 1
    counts[1:, 0] = 3
    row = audit._summary(counts, [4]*5)
    assert row["net"][2] == 3
    assert row["mean_loss_change"][2] == .4
    assert row["mean_contribution"][2] == .15
    counts[0, 4] = 0
    assert audit._summary(counts)["mean_loss_change"] is None
    counts[0, 4] = 1
    with pytest.raises(ValueError, match="half-pair"):
        audit._summary(counts)


def test_rebuild_public_groups_and_both_controls_from_same_pairs():
    report = audit._read("v_cells")
    audit.check_public(report)
    groups = report["summary"]["groups"]
    mi = groups["MI_only"]
    assert mi["net"] == [1328, 1440, 2760, 236, 320]
    assert [row[2] for row in mi["fold_net"]] == [620, 838, 647, 261, 394]
    assert [sum(t["added"]) - sum(t["fixed"]) for t in mi["flips"].values()] == [225, 306, 1339, 890]
    assert mi["by_v"]["added"] == [9206, 1750, 2149, 4666]
    assert mi["by_v"]["fixed"] == [4733, 1984, 1538, 6756]
    assert sum(groups[k]["pairs"] for k in audit.CELLS) == mi["pairs"]
    assert all(groups[k]["net"][2] > 0 for k in audit.CELLS)
    contributions = [groups[k]["mean_contribution"] for k in audit.CELLS]
    np.testing.assert_allclose(np.sum(contributions, axis=0), mi["mean_loss_change"], atol=1e-18)
    assert [v[1] for v in groups["any_HYP"]["fold_net"]] == [16, 385, 191, 194, 295]
    for row in groups.values():
        states = row["by_v"]
        assert sum(map(sum, states.values())) == row["pairs"]
        for field in ("fixed", "added"):
            assert np.array_equal(np.sum([v[field] for v in row["flips"].values()], axis=0), states[field])
        for j in (1, 2):
            # Vraw correct in columns 0 and 1, Vcat correct in columns 0 and 2.
            repaired = sum(states[k][0] + states[k][j] for k in ("fixed", "shared"))
            added = sum(states[k][3] + states[k][3-j] for k in ("added", "correct"))
            assert added - repaired == row["net"][2+j]


def test_equal_hyp_counts_can_hide_different_misses():
    data = audit._read("v_cells")["summary"]["hyp_threshold"]
    for key, n in (("fn", 7), ("fp", 12)):
        assert data[key]["errors"][0] == data[key]["errors"][3]
        assert sum(data[key]["by_v"]["fixed"]) == sum(data[key]["by_v"]["added"]) == n
    assert data["new_fn"]["changed"] == [11, 13, 12, 11, 13, 14]
    assert data["new_fn"]["also_V"] == [8, 9, 11, 11, 11, 10]
    assert data["recovered_fn"]["changed"] == [1, 0, 3, 1, 0, 0]


def test_detect_public_pattern_or_summary_drift():
    report = audit._read("v_cells")
    counts = report["partitions"][0]["HYP"]["rank2"]
    counts[0] -= 2
    counts[1] += 2
    with pytest.raises(ValueError, match="rank patterns"):
        audit.check_public(report)
    counts[0] += 2
    counts[1] -= 2
    report["summary"]["groups"]["MI_norm"]["by_v"]["shared"][0] += 1
    with pytest.raises(ValueError, match="Changed"):
        audit.check_public(report)
