"""Within-fold pair identities, mixed labels, missing cells and the public P ledger."""

from itertools import product

import numpy as np
import pytest

from scripts.next_hl import p_cells as audit


def test_all_six_arm_rank_outcomes_and_half_loss_intersections():
    # Asymmetric multiplicities, including all 729 outcomes, crossing block boundaries.
    states = np.array(list(product((0., .5, 1.), repeat=6)))
    loss = np.repeat(states, 1 + np.arange(len(states)) % 11, axis=0).T
    raw = np.column_stack((.5 - loss, np.zeros(6)))
    y = np.zeros((raw.shape[1], 5), bool)
    y[:-1, 1] = y[-1, 0] = True
    part = audit._partition(y, raw)
    views = audit._fold(part)
    row = views["single_norm"]
    assert row == views["MI"] == views["single_norm_only"]
    assert part["norm_only_records"]["net"] == (loss[0] - loss[2]).sum()
    assert list(row["ties"].values()) == (loss == .5).sum(axis=1).tolist()
    assert list(row["loss"].values()) == loss.sum(axis=1).tolist()
    for i, ref in enumerate(audit.REFS):
        d = row["vs"][ref]
        fixed = (loss[i] - loss).clip(min=0)
        added = (loss - loss[i]).clip(min=0)
        assert d["fixed"] == fixed[2].sum()
        assert d["introduced"] == added[2].sum()
        assert d["shared"] == np.minimum(loss[i], loss[2]).sum()
        assert d["kept_correct"] == (1 - np.maximum(loss[i], loss[2])).sum()
        for j, name in enumerate(audit.CONTROLS, 3):
            c = d["controls"][name]
            assert c["kept_fixed"] == np.minimum(fixed[2], fixed[j]).sum()
            assert c["kept_introduced"] == np.minimum(added[2], added[j]).sum()
            assert c["lost_fixed"] + c["kept_fixed"] == d["fixed"]
            assert c["undone_introduced"] + c["kept_introduced"] == d["introduced"]
            assert c["lost_fixed"] + c["broke_correct"] == (loss[j] - loss[2]).clip(min=0).sum()
            assert c["undone_introduced"] + c["fixed_shared"] == (loss[2] - loss[j]).clip(min=0).sum()
            assert c["net_vs_reference"] == (loss[i] - loss[j]).sum()


def test_mixed_norm_on_either_side_and_unchanged_registered_target():
    y = np.array([[0, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 1, 0],
                  [0, 0, 1, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 0, 0]], bool)
    raw = np.zeros((6, len(y)))
    raw[2, :3] = [1, -1, 1]
    part = audit._partition(y, raw)
    f = audit._fold(part)
    assert part["mi_with_norm"] == 2
    assert [f[k]["pairs"] for k in audit.CELLS] == [2, 4, 1, 2]
    assert f["single_non_norm"]["vs"]["K"]["net"] == 0
    assert f["MI_only"]["pairs"] == 1
    assert f["MI_only"]["vs"]["K"]["net"] == .5
    assert f["other_norm_mixed"]["vs"]["K"]["net"] == .5
    assert part["norm_only_records"] == dict(improved=1, worse=0, unchanged=0, net=.5, worst=.5)
    assert f["MI"]["pairs"] == 9
    assert f["MI"]["vs"]["K"]["net"] == 1.5
    part["norm_only_records"]["net"] = 0
    with pytest.raises(ValueError, match="record totals"):
        audit._fold(part)


def test_unequal_support_uses_fold_denominators_and_empty_slice_is_undefined():
    a = np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], bool)
    b = np.vstack((a, np.array([[1, 0, 0, 0, 0]] * 2, bool)))
    first = np.zeros((6, len(a)))
    first[0, 0], first[2, 0] = -1, 1
    second = np.zeros((6, len(b)))
    second[:, :2] = -first
    second[:, 2:] = -2
    parts = [audit._partition(a, first)] + [audit._partition(b, second)] * 4
    report = audit._summarize(parts)
    d = report["total"]["single_non_norm"]["vs"]["K"]
    assert d["net"] == -3
    assert d["mean_mi_contribution"] == pytest.approx(-1 / 15)
    assert d["mean_cell_gain"] == -.6
    assert report["total"]["single_norm"]["vs"]["K"]["mean_cell_gain"] is None
    assert report["folds"][0]["single_norm"]["vs"]["K"]["mi_contribution"] == 0
    assert parts[0]["norm_only_records"]["worst"] is None
    assert report["norm_only_records"]["unchanged"] == 8


def test_invalid_labels_scores_and_empty_mi_rejected():
    y = np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], bool)
    raw = np.zeros((6, 2))
    with pytest.raises(ValueError, match="support"):
        audit._partition(y[:1], raw[:, :1])
    with pytest.raises(ValueError, match="aligned"):
        audit._partition(y, raw[:, :1])
    with pytest.raises(ValueError, match="aligned"):
        audit._partition(y, raw + np.nan)
    with pytest.raises(ValueError, match="aligned"):
        audit._partition(y & False, raw)


def test_public_reconciliation_without_private_data_and_tamper_detection():
    report = audit._read("p_cells")
    audit.check_public(report)
    summary = report["summary"]
    total = summary["total"]
    assert total["MI_only"] == total["single_non_norm"]
    assert [total[k]["vs"]["K"]["net"] for k in audit.CELLS] == [762, -1228, 709, -642]
    assert [total[k]["vs"]["T"]["net"] for k in audit.CELLS] == [6706, 2037, 8293, 3587]
    for ref in audit.REFS:
        contributions = sum(total[k]["vs"][ref]["mean_mi_contribution"] for k in audit.CELLS)
        assert contributions == pytest.approx(total["MI"]["vs"][ref]["mean_cell_gain"], abs=1e-16)
    assert summary["mi_with_norm"] == 1
    assert summary["norm_only_records"] == dict(improved=2079, worse=2824, unchanged=2337,
                                                net=-2053, worst=-74)
    total["MI"]["vs"]["K"]["controls"]["Pscatter"]["kept_introduced"] += 1
    with pytest.raises(ValueError, match="summary"):
        audit.check_public(report)
    report["partitions"][0]["ledger"]["only/non_norm"]["half_units"][0] += 1
    with pytest.raises(ValueError, match="supports"):
        audit.check_public(report)
