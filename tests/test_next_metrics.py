"""Synthetic comparison against explicit pair losses and harness metrics."""

from itertools import product
import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from harness.metrics import SUPERCLASS_NAMES, compute_threshold_free_metrics, compute_thresholded_metrics
from scripts.next_hl.metrics import compare


def _inputs():
    # Mixed NORM and abnormal diagnoses distinguish the two-sided exclusions
    # in the MI / HYP / CD comparisons from the simple companion slices.
    tags = ["NORM", "MI", "STTC", "CD", "HYP", "MI STTC", "MI HYP",
            "CD HYP", "NORM CD HYP", "NORM MI", "NORM CD", "MI STTC CD"]
    y = np.array([[c in row.split() for c in SUPERCLASS_NAMES] for row in tags])
    rng = np.random.default_rng(33)
    a, b = rng.integers(-3, 4, size=(2, *y.shape))
    return y, a, np.clip(0.5 + a / 4, 0, 1), b, np.clip(0.5 + b / 4, 0, 1)


def _check(row, inputs, c, pos, neg):
    y, a, ap, b, bp = inputs
    j = SUPERCLASS_NAMES.index(c)
    idx = pos + neg
    assert (row["positive"], row["negative"], row["pairs"]) == (len(pos), len(neg), len(pos) * len(neg))
    assert y[pos, j].all() and not y[neg, j].any()

    def costs(scores):
        return np.array([1.0 if scores[p, j] < scores[n, j] else
                         0.5 if scores[p, j] == scores[n, j] else 0.0 for p, n in product(pos, neg)])

    old, new = costs(a), costs(b)
    assert row["shared"] == np.minimum(old, new).sum()
    assert row["fixed"] == np.maximum(old - new, 0).sum()
    assert row["introduced"] == np.maximum(new - old, 0).sum()
    assert row["base_loss"] == row["fixed"] + row["shared"] == old.sum()
    assert row["loss"] == row["introduced"] + row["shared"] == new.sum()
    assert row["base_rate"] == old.mean()
    assert row["rate"] == new.mean()
    assert row["delta_rate"] == pytest.approx((new - old).mean())
    assert row["delta_auroc"] == pytest.approx(-row["delta_rate"])
    for prefix, scores, prob in (("base_", a, ap), ("", b, bp)):
        raw, calibrated = costs(scores), costs(prob)
        assert row[prefix + "auroc"] == 1 - raw.mean()
        assert row[prefix + "prob_auroc"] == 1 - calibrated.mean()
        assert row[prefix + "ties"] == (raw == 0.5).sum()
        assert row[prefix + "prob_ties"] == (calibrated == 0.5).sum()
        assert row[prefix + "calibration_changed_pairs"] == (raw != calibrated).sum()
        assert row[prefix + "calibration_delta_auroc"] == (raw - calibrated).mean()
        assert row[prefix + "prob_zero"] == (prob[idx, j] == 0).sum()
        assert row[prefix + "prob_one"] == (prob[idx, j] == 1).sum()
        assert row[prefix + "auprc"] == average_precision_score(y[idx, j], scores[idx, j])
        assert row[prefix + "prob_auprc"] == average_precision_score(y[idx, j], prob[idx, j])
        assert row[prefix + "fp"] == (prob[neg, j] > 0.5).sum()
        assert row[prefix + "fn"] == (prob[pos, j] <= 0.5).sum()
    assert row["wins"] + row["both_wrong"] == row["base_fp"] + row["base_fn"]
    assert row["losses"] + row["both_wrong"] == row["fp"] + row["fn"]


def test_explicit_group_membership_and_pair_accounting():
    inputs = _inputs()
    result = compare(*inputs)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    expected = {
        "HYP_CD": ("HYP", [7, 8], [3, 10, 11]),
        "HYP_no_STTC": ("HYP", [4, 6, 7, 8], [0, 1, 3, 9, 10]),
        "STTC_MI": ("STTC", [5, 11], [1, 6, 9]),
        "STTC_no_MI": ("STTC", [2], [0, 3, 4, 7, 8, 10]),
        "HYP_other": ("HYP", [6, 7], [1, 2, 3, 5, 11]),
        "MI_only": ("MI", [1], [2, 3, 4, 7]),
        "CD_other": ("CD", [7, 11], [1, 2, 4, 5, 6]),
    }
    assert set(result["groups"]) == set(expected)
    for key, args in expected.items():
        _check(result["groups"][key], inputs, *args)
    for j, name in enumerate(SUPERCLASS_NAMES):
        truth = inputs[0][:, j]
        _check(result["classes"][name], inputs, name,
               np.flatnonzero(truth).tolist(), np.flatnonzero(~truth).tolist())


def test_macro_and_decisions_match_harness_over_multiple_blocks():
    y, a, ap, b, bp = (np.tile(x, (30, 1)) for x in _inputs())
    result = compare(y, a, ap, b, bp)
    assert result["n"] == len(y)
    for prefix, values in (("base_", a), ("", b), ("base_prob_", ap), ("prob_", bp)):
        reference = compute_threshold_free_metrics(y, values)
        for metric in ("auroc", "auprc"):
            assert result["macro"][prefix + metric] == pytest.approx(reference["macro_" + metric])
    for prefix, values in (("base_", ap), ("", bp)):
        baseline = compute_thresholded_metrics(y, values)["per_class"]
        for key in ("fp", "fn"):
            assert result["decisions"][prefix + key] == sum(r[key] for r in baseline.values())
    wrong0, wrong1 = (ap > 0.5) != y, (bp > 0.5) != y
    assert result["decisions"]["wins"] == (wrong0 & ~wrong1).sum()
    assert result["decisions"]["losses"] == (~wrong0 & wrong1).sum()
    assert result["decisions"]["both_wrong"] == (wrong0 & wrong1).sum()
    assert result["macro"]["delta_auroc"] == pytest.approx(
        result["macro"]["auroc"] - result["macro"]["base_auroc"])
    assert any(row["calibration_changed_pairs"] for row in result["classes"].values())
    assert compare(y[::-1], a[::-1], ap[::-1], b[::-1], bp[::-1]) == result


def test_empty_groups_and_constant_columns_are_json_safe():
    y = np.eye(5, dtype=int)
    half = np.full(y.shape, 0.5)
    result = compare(y, half, half, half, half)
    assert result["decisions"]["fp"] == 0
    assert result["decisions"]["fn"] == result["decisions"]["both_wrong"] == 5
    assert result["groups"]["HYP_CD"]["positive"] == 0
    assert result["groups"]["HYP_CD"]["rate"] is None
    assert result["groups"]["CD_other"]["delta_rate"] is None
    assert result["groups"]["STTC_MI"]["auroc"] is None
    assert result["macro"]["auroc"] == 0.5
    row = result["classes"]["HYP"]
    assert row["fixed"] == row["introduced"] == 0
    assert row["shared"] == 2
    constant = compare(*(x[:1] for x in (y, half, half, half, half)))
    assert constant["classes"]["NORM"]["auprc"] == 1
    assert constant["classes"]["CD"]["auprc"] is None
    assert constant["macro"]["auroc"] is None
    assert constant["groups"]["STTC_MI"]["pairs"] == 0
    json.dumps([result, constant], allow_nan=False)


def test_invalid_inputs_rejected():
    y, a, ap, b, bp = _inputs()
    with pytest.raises(ValueError, match="binary"):
        compare(y * 2, a, ap, b, bp)
    with pytest.raises(ValueError, match="aligned"):
        compare(y, a[:-1], ap, b, bp)
    with pytest.raises(ValueError, match="finite"):
        compare(y, a, ap, np.full(b.shape, np.nan), bp)
    with pytest.raises(ValueError, match="Probabilities"):
        compare(y, a, ap + 1, b, bp)
