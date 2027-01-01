"""Synthetic support and same-pair loss checks. No real observations or outputs."""

import json

import numpy as np
import pytest

from scripts.next_hl import order_support as audit


def test_one_supported_beat_is_enough_and_shift_categories_are_disjoint():
    same = np.zeros((6, 72))
    same[2:, 63] = .1
    shifted = same.copy()
    shifted[1, :2] = [.1, -4.]  # a newly measurable pair also changes timing
    shifted[2, 71] = .6  # repeat direction only on the last pair
    shifted[3, 63] = .2
    shifted[4, 66] = .5
    flags = audit._flags(same, shifted)
    np.testing.assert_array_equal(flags["any_pair"], [0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(flags["timing_only"], [0, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(flags["coverage_changed"], [0, 1, 0, 1, 0, 0])
    result = audit._describe(flags, np.ones(6, bool))
    assert result["counts"] == dict(any_pair=4, no_pair=2, shift_changed=4, timing_only=2, coverage_changed=2)
    assert result["fractions"]["no_pair"] == 1/3
    assert audit._describe(flags, np.zeros(6, bool))["fractions"]["timing_only"] is None


@pytest.mark.parametrize("column,value", [(0, -1.), (9, 1.1), (8, .2), (15, np.nan)])
def test_unsupported_timing_and_invalid_coverage_are_rejected(column, value):
    shifted = np.zeros((2, 72))
    shifted[0, column] = value
    with pytest.raises(ValueError):
        audit._flags(np.zeros_like(shifted), shifted)


def test_populations_use_the_six_original_models_and_strict_half_threshold():
    y = np.zeros((8, 5), int)
    y[:3, 1] = y[3, 2] = y[4, 3] = y[5, 0] = y[6, [1, 2]] = y[7, [0, 1]] = 1
    p = {k: np.full(len(y), .5) for k in (*audit.MODELS, "G")}
    p["G"][0] = p["A"][1] = p["T"][2] = p["T"][4] = .51
    masks = audit._masks(y, p)
    assert {k: np.flatnonzero(m).tolist() for k, m in masks.items()} == {
        "shared_fn": [0], "t_tp": [2], "t_tn": [3], "positive": [0, 1, 2], "negative": [3, 4]}


def test_four_cells_account_for_raw_ties_no_cross_fold_pairs_and_zero_residuals():
    pos = np.array([True, True, False, False])
    supported = np.array([True, False, True, False])
    first = audit._strata(np.array([.3, .5, .3, .4]), np.array([.5, .4, .45, .4]), supported, pos, ~pos)
    assert first["both"]["g_fixed_vs_c"] == .5
    assert first["positive_only"]["g_fixed_vs_c"] == 1
    assert first["negative_only"]["g_introduced_vs_c"] == 1
    assert first["neither"]["g_introduced_vs_c"] == .5
    assert audit._pooled([first])["cells"]["neither"]["shared_loss_share"] is None
    wrong = np.array([0., 0., 1., 1.])
    second = audit._strata(wrong, wrong, supported, pos, ~pos)
    pooled = audit._pooled([first, second])
    assert pooled["total"] == dict(pairs=8, c_loss=5.5, g_loss=5.5, shared_loss=4.,
                                   g_fixed_vs_c=1.5, g_introduced_vs_c=1.5)
    assert pooled["cells"]["neither"]["shared_loss_share"] == .25
    assert pooled["cells"]["neither"]["shared_loss_rate"] == .5
    empty = audit._strata(wrong, wrong, np.ones(4, bool), pos, ~pos)
    assert audit._pooled([empty])["cells"]["neither"]["shared_loss_rate"] is None


def test_analysis_reconstructs_registered_losses_and_checks_original_and_new_digests(tmp_path, monkeypatch):
    counts = [105, 111, 91, 105, 111]
    fold = np.repeat(audit.FOLDS, np.array(counts) + 2)
    y = np.zeros((len(fold), 5), int)
    y[:, 1] = 1
    for i in audit.FOLDS:
        y[np.flatnonzero(fold == i)[-1], 1:3] = [0, 1]
    monkeypatch.setattr(audit, "index", lambda: (y, fold))
    monkeypatch.setattr(audit, "PUBLIC", tmp_path)
    blocks = {k: np.zeros((len(fold), 165)) for k in ("G", "Gshift")}
    monkeypatch.setattr(audit, "additions", lambda: blocks)
    digest = dict(scores_sha256="scores", probabilities_sha256="probabilities")
    records = {k: [] for k in (*audit.MODELS, "G")}
    samples = []
    for i, n in enumerate(counts):
        samples.append(dict(fold=i, events=n, t_tp=1, t_tn=1))
        for rows in records.values():
            rows.append(dict(fold=i, groups={"MI_only": dict(pairs=n+1, loss=(n+1)/2)}, **digest))

    def save(name, data):
        (tmp_path / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")

    save("balanced_neighbors", {"groups": {"MI_only": {"folds": samples}}})
    save("grouped_first", dict(folds={k: records[k] for k in ("T", "A", "B", "E")}))
    save("grouped_second", dict(folds={k: records[k] for k in ("T", "C", "D")}))
    save("grouped_order", dict(folds={k: records[k] for k in ("T", "C", "G")}))
    checks = {k: digest.copy() for k in records}

    def prediction(name, outer):
        score = np.zeros((counts[outer] + 2, 5))
        p = np.full_like(score, .5)
        p[-2, 1] = .51
        return score, p, checks[name]

    monkeypatch.setattr(audit, "prediction", prediction)
    report = audit.analyze()
    assert report["mi_only"]["total"]["pairs"] == 528
    assert report["shared_fn_vs_all_negatives"]["total"]["shared_loss"] == 523/2
    assert report["mi_only"]["cells"]["neither"]["shared_loss_share"] == 1.
    assert report["populations"]["shared_fn"]["counts"]["no_pair"] == 523
    assert all(k not in json.dumps(report, allow_nan=False) for k in ('"scores"', '"prob"', '"fit_index"'))
    for model, field in (("G", "scores_sha256"), ("A", "probabilities_sha256")):
        checks[model][field] = "changed"
        with pytest.raises(ValueError, match="Changed predictions"):
            audit.analyze()
        checks[model][field] = digest[field]
    records["G"][1]["groups"]["MI_only"]["loss"] = -1
    save("grouped_order", dict(folds={k: records[k] for k in ("T", "C", "G")}))
    with pytest.raises(ValueError, match="registered losses"):
        audit.analyze()
