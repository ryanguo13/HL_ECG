"""Synthetic AD partition checks. Never open the real grid or observation files."""

import numpy as np
import pytest

from scripts.next_hl import conditional_fit as fit


def test_complete_grid_controls_cover_both_references_and_all_other_outputs():
    ref = {k: np.zeros((6, 4, 5)) for k in ("AC", "ACoff")}
    ref["AC"][:, :, 1] = .5
    pred = {k: ref["ACoff"].copy() for k in fit.NAMES}
    pred["ADdup"] = ref["AC"].copy()
    assert fit._controls(pred, ref) == dict.fromkeys(fit.SAME, 0.)
    for k, c in (("ADdup", 1), ("ADoff", 1), ("ADcov", 3)):
        pred[k][5, 3, c] += 1e-6
        with pytest.raises(ValueError):
            fit._controls(pred, ref)
        pred[k][5, 3, c] -= 1e-6


def test_grid_round_trip_and_signatures(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.nested, "GRID", tmp_path/"grid")
    monkeypatch.setattr(fit, "AUDIT", tmp_path/"audit")
    blocks = {k: np.zeros((2, fit.design.width(k))) for k in fit.NAMES}
    missing = np.array([False, True])
    stamp = fit._signature(np.array(7), blocks, missing)
    heads = {k: (np.zeros((6, 5, 5)), np.ones((6, 5))) for k in fit.NAMES}
    held = (0, 3)
    raw = {i: {k: np.full((6, 3, 5), i, float) for k in fit.NAMES} for i in held}
    fit._save(held, stamp, heads, raw)
    restored, stored = fit._load(held, stamp)
    for name in fit.NAMES:
        for i in held:
            np.testing.assert_array_equal(stored[i][name], raw[i][name])
        for actual, expected in zip(restored[name], heads[name], strict=True):
            np.testing.assert_array_equal(actual, expected)
    blocks["ADshift"][0, -1] = .2
    with pytest.raises(ValueError, match="partition"):
        fit._load(held, fit._signature(np.array(7), blocks, missing))
    blocks["ADshift"][1, -1] = .2
    with pytest.raises(ValueError, match="fallback"):
        fit._signature(np.array(7), blocks, missing)
