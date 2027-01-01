"""Exact synthetic polynomial contrasts and independent Shapley checks."""

import json

import numpy as np
import pytest

from scripts.next_hl.c_effects import effect_tables


def _rows():
    # t + 2p + 3s + 4tp + 6ts + 8ps + 12tps, evaluated at binary corners.
    corners = {"C0": 0, "Ct": 1, "Cp": 2, "Cs": 3, "Ctp": 7, "Cts": 10, "Cps": 13, "C": 36}
    scales = np.array([2, -1, 0, 1, 3]) / 1024
    return {name: [dict(fold=i, macro={"auroc": 0.75 + v},
                        classes={"MI": {"auroc": 0.75 - v / 2}},
                        groups={"MI_only": {"rate": 0.5 - 2 * v}})
                   for i, v in enumerate(scales * coefficient)] for name, coefficient in corners.items()}


def test_all_contrasts_and_directions_by_fold():
    tables = effect_tables(_rows())
    assert json.loads(json.dumps(tables, allow_nan=False)) == tables
    expected = {"main": {"t": 9, "p": 11, "s": 13},
                "interaction": {"tp": 10, "ts": 12, "ps": 14, "tps": 12},
                "shapley": {"t": 10, "p": 12, "s": 14}}
    for name, factor in (("macro", 1), ("MI", -0.5), ("MI_only", 2)):
        step = np.array([2, -1, 0, 1, 3]) * factor / 1024
        table = tables[name]
        np.testing.assert_array_equal(table["total"]["folds"], 36 * step)
        for category, entries in expected.items():
            for key, coefficient in entries.items():
                stats = table[category][key]
                values = coefficient * step
                np.testing.assert_array_equal(stats["folds"], values)
                assert stats["mean"] == float(values.mean())
                assert stats["positive_folds"] == (3 if factor > 0 else 1)


def test_arbitrary_corners_agree_with_subset_weighting():
    rows = _rows()
    rng = np.random.default_rng(32)
    values = {key: rng.random(5) for key in rows}
    for name, arm in rows.items():
        for i, row in enumerate(arm):
            row["macro"]["auroc"] = values[name][i]
    result = effect_tables(rows)["macro"]
    v = values
    expected_t = ((v["Ct"] - v["C0"] + v["C"] - v["Cps"]) / 3
                  + (v["Ctp"] - v["Cp"] + v["Cts"] - v["Cs"]) / 6)
    np.testing.assert_allclose(result["shapley"]["t"]["folds"], expected_t, atol=1e-15)
    total = np.sum([stats["folds"] for stats in result["shapley"].values()], axis=0)
    np.testing.assert_allclose(total, v["C"] - v["C0"], atol=1e-15)


def test_missing_arms_incomplete_or_misaligned_folds_and_undefined_metrics_fail():
    rows = _rows()
    with pytest.raises(ValueError, match="Cps"):
        effect_tables({k: v for k, v in rows.items() if k != "Cps"})
    with pytest.raises(ValueError, match="five"):
        effect_tables({**rows, "Ct": rows["Ct"][:-1]})
    with pytest.raises(ValueError, match="order"):
        effect_tables({**rows, "Cts": rows["Cts"][::-1]})
    rows["Cs"][2]["groups"]["MI_only"]["rate"] = None
    with pytest.raises(ValueError, match="undefined"):
        effect_tables(rows)
