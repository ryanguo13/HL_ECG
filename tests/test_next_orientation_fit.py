"""Synthetic fit partition and cache controls. No ECG files."""

import numpy as np
import pytest

from scripts.next_hl import orientation_fit as fit


def test_unchanged_three_outputs_and_off_control():
    ref = np.zeros((6, 4, 5))
    pred = {k: ref.copy() for k in fit.NAMES}
    pred["AE"][:, :, [2, 4]] = .5
    assert fit._controls(pred, ref) == dict.fromkeys(fit.SAME, 0.)
    for k, c in (("AEoff", 2), ("AEamp", 1), ("AEskew", 3), ("AEsym", 0)):
        pred[k][5, 3, c] += 1e-6
        with pytest.raises(ValueError):
            fit._controls(pred, ref)
        pred[k][5, 3, c] -= 1e-6


def test_cache_binds_both_independent_fallbacks(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.nested, "GRID", tmp_path/"grid")
    monkeypatch.setattr(fit, "AUDIT", tmp_path/"audit")
    blocks = {k: np.zeros((2, fit.design.width(k))) for k in fit.NAMES}
    missing, missing_i = np.array([True, False]), np.array([False, True])
    blocks["AEpool"][0, -1] = .2  # AC is missing, I is valid.
    stamp = fit._signature(np.array(7), blocks, missing, missing_i)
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
    empty = np.zeros(2, bool)
    for m, mi in ((empty, missing_i), (missing, empty)):
        with pytest.raises(ValueError, match="partition"):
            fit._load(held, fit._signature(np.array(7), blocks, m, mi))
    blocks["AEamp"][0, -1] = .2
    with pytest.raises(ValueError, match="partition"):
        fit._load(held, fit._signature(np.array(7), blocks, missing, missing_i))
    blocks["AEamp"][1, -1] = .2
    with pytest.raises(ValueError, match="fallback"):
        fit._signature(np.array(7), blocks, missing, missing_i)


def test_inner_partition_replays_without_solving_again(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.nested, "GRID", tmp_path/"grid")
    monkeypatch.setattr(fit, "AUDIT", tmp_path/"audit")
    held = (0, 3)
    n = 15
    fold = np.arange(n) % 5
    y = np.tile([1., 0., 1., 0., 1.], (n, 1))
    t, f, z, ac, h = [np.zeros((n, w)) for w in (1895, 408, 408, 960, 639)]
    missing, support = np.arange(n) == 0, np.arange(n) >= 2
    for a in (t, f, z, ac, h):
        a[:, 0] = np.arange(n)
    blocks = {k: np.zeros((n, fit.design.width(k))) for k in fit.NAMES}
    for k in fit.solver.FULL:
        blocks[k][support, 0] = np.arange(support.sum())
    blocks["AEsym"] = blocks["AE"][:, :792]
    monkeypatch.setattr(fit.aa, "_features", lambda *_: (t, f, z, missing))
    ref = np.zeros((6, 4310, 5)), np.tile(y[0], (6, 1))
    raw = {i: np.tile(y[fold == i], (6, 1, 1)) for i in held}
    monkeypatch.setattr(fit, "_reference", lambda *_: (ac, ref, raw, np.array(7)))
    monkeypatch.setattr(fit.design, "load", lambda *_: blocks)
    monkeypatch.setattr(fit.design, "support", lambda *_: support)
    result = fit._partition(held, y, fold, h)
    assert result["train"] == 9 and result["missing"] == 1 and result["missing_i"] == 2
    monkeypatch.setattr(fit.solver, "solve", lambda *_: pytest.fail("replay must not solve"))
    replay = fit._partition(held, y, fold, h, replay=True, observations=(blocks, support))
    assert replay["controls"] == dict.fromkeys(fit.SAME, 0.)
    assert replay["max_error"] == dict(scores=0., probability=0., mean=0., ridge=0.)
