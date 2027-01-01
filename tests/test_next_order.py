"""Synthetic checks of early interval order, the circular control and deployment."""

from pathlib import Path

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a import features as a
from policies.candidates.next_c import features as c
from policies.candidates.next_g import features as g
from policies.candidates.T.builder import sources


def _strip(gap=4):
    t = np.arange(500) * 2 - 500
    r = np.exp(-.5 * (t / 11) ** 2) - .3 * np.exp(-.5 * ((t - 31) / 8) ** 2)
    x = np.tile(r, (12, 10, 1))
    shifts = np.array([0, 2, 4, 6, 0, 2, 4, 6, 0, 0])[:, None]
    for lead, delta in ((6, 0), (7, gap)):
        x[lead] -= .45 * np.exp(-.5 * ((t + 37 - delta - shifts) / 7) ** 2)
    return x.reshape(12, 5000)


def test_half_open_intervals_match_c_duration_and_choose_first_longest():
    beats = np.zeros((2, 12, 161))
    bounds = np.array([[50, 100], [65, 85]])
    beats[0, 0, 50:63] = -.1
    beats[0, 0, 56] = -.025  # two equal runs, equality breaks a run
    beats[0, 1, 50:78] = -.1
    beats[0, 1, 55] = .035  # does not preclude the longer second run
    beats[0, 1, 64] = .036  # does preclude the still longer third run
    beats[0, 2, 50:75] = -.2
    beats[0, 2, 55] = .036
    beats[0, 3, 74:90] = -.1  # clip at 60 ms
    beats[1, 6, 75:90] = -.1  # clip at QRS offset
    beats[1, 7, 80:91] = -.1
    start, end, valid = g._g_intervals(beats, bounds)
    np.testing.assert_array_equal(start[0, :5], [0, 6, 0, 24, 0])
    np.testing.assert_array_equal(end[0, :5], [6, 14, 5, 30, 0])
    np.testing.assert_array_equal(valid[0, :5], [True, True, False, True, False])
    np.testing.assert_array_equal(start[1, 6:8], [10, 15])
    np.testing.assert_array_equal(end[1, 6:8], [20, 20])
    np.testing.assert_array_equal(valid[1, 6:8], [True, False])
    for i in range(len(beats)):
        full, _ = c._c_summarize(beats[i:i+1], bounds[i:i+1])
        np.testing.assert_array_equal(2 * (end[i] - start[i]), full[4:61:5])


def test_c_and_lead_marginals_can_match_while_order_changes():
    # Four nine-sample runs. In the shifted strip the overlaps are 6, 8, 8, 8
    # instead of 8, 8, 8, 8. Both the C median and 12 ms rate stay unchanged.
    beats = np.zeros((4, 12, 161))
    bounds = np.tile([50, 100], (4, 1))
    for i, left in enumerate((50, 50, 52, 52)):
        beats[i, 6, left:left+9] = -.2
        beats[i, 7, left+1:left+10] = -.2
    shifted = beats.copy()
    shifted[:, 7] = np.roll(beats[:, 7], 1, axis=0)
    np.testing.assert_array_equal(c._c_summarize(beats, bounds)[0],
                                  c._c_summarize(shifted, bounds)[0])
    intervals = g._g_intervals(beats, bounds)
    other = g._g_intervals(shifted, bounds)
    for original, moved in zip(intervals, other, strict=True):
        np.testing.assert_array_equal(np.sort(original, axis=0), np.sort(moved, axis=0))
    full = g._g_summary(*intervals)
    control = g._g_summary(*intervals, shift=1)
    np.testing.assert_array_equal(control, g._g_summary(*other))
    np.testing.assert_array_equal(full[:9], [1, 2, 1, 0, 1, 2, 1, 0, 1])
    np.testing.assert_array_equal(control[:9], [1, 2, .75, .25, .5, 2, .75, .25, .5])
    assert not full[9:].any() and not control[9:].any()


def test_direction_ties_and_repetition_are_conditional_on_joint_support():
    start = np.zeros((5, 12), dtype=int)
    end = np.zeros_like(start)
    start[:, 1], end[:, 1] = 6, 20
    start[:4, 5], end[:4, 5] = [8, 9, 5, 6], [18, 17, 21, 18]
    row = g._g_summary(start, end, end > start).reshape(8, 9)
    # II -> aVF, with one entry tie among the four jointly valid beats.
    np.testing.assert_array_equal(row[5], [.8, 2, .5, .25, 1 / 6, -4, .25, .75, .5])
    assert not np.delete(row, 5, axis=0).any()


def test_control_rolls_missing_beats_before_intersection_and_keeps_wraparound():
    start = np.zeros((4, 12), dtype=int)
    end = np.zeros_like(start)
    start[:2, 0], end[:2, 0] = 2, 12
    start[[0, 3], 4], end[[0, 3], 4] = [3, 5], [13, 14]
    valid = end > start
    full = g._g_summary(start, end, valid)
    shifted = g._g_summary(start, end, valid, shift=1)
    np.testing.assert_array_equal(full[-9:], [.25, 2, 1, 0, 0, 2, 1, 0, 0])
    np.testing.assert_array_equal(shifted[-9:], [.5, 4, 1, 0, 1, 3, 1, 0, 1])
    for n in (0, 1):
        args = start[:n], end[:n], valid[:n]
        same = g._g_summary(*args)
        np.testing.assert_array_equal(same, g._g_summary(*args, shift=1))
        assert same[-9] == n and same[-5] == same[-1] == 0.


def test_g_uses_exactly_c_beats_baseline_masks_and_bounds(monkeypatch):
    x = _strip()
    x[10] = 50.
    measured = []
    original_c, original_g = c._c_summarize, g._g_intervals

    def capture(fun):
        def observe(beats, bounds):
            measured.append((beats.copy(), bounds.copy()))
            return fun(beats, bounds)
        return observe

    monkeypatch.setattr(c, "_c_summarize", capture(original_c))
    monkeypatch.setattr(g, "_g_intervals", capture(original_g))
    c.features(x)
    full, control = g.features(x)
    (beats, bounds), (other, other_bounds) = measured
    np.testing.assert_array_equal(beats, other)
    np.testing.assert_array_equal(bounds, other_bounds)
    assert not beats[:, 10].any()
    intervals = original_g(beats, bounds)
    np.testing.assert_array_equal(full, g._g_summary(*intervals))
    np.testing.assert_array_equal(control, g._g_summary(*intervals, shift=1))
    assert full[8] == 1. and control[8] < full[8]


def test_dc_invariance_missing_leads_and_invalid_inputs():
    x = _strip()
    dc = np.linspace(-.4, .4, 12)[:, None]
    for before, after in zip(g.features(x), g.features(x + dc), strict=True):
        np.testing.assert_array_equal(before, after)
    x[6] = 50.
    for row in g.features(x):
        assert not row[:9].any()
    for row in g.features(np.zeros_like(x)):
        assert row.shape == (72,) and not row.any()
    for wrong in (x[:, 1:], x.astype(int), np.full_like(x, np.nan), np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            g.features(wrong)


def test_column_order_pruning_and_audited_source_round_trip():
    assert len(set(g.G_FULL_NAMES)) == 72
    assert g.G_FULL_NAMES[0] == "g.V1_V2.valid_rate"
    assert g.G_FULL_NAMES[-1] == "g.I_aVL.exit_repeat"
    assert g.G_PRUNED_INDEX.shape == (40,)
    np.testing.assert_array_equal(g.G_PRUNED_INDEX,
                                  [i for i, k in enumerate(g.G_FULL_NAMES) if ".exit_" not in k])
    parts = [sources()[0]]
    for letter, module in (("a", a), ("c", c), ("g", g)):
        code = Path(module.__file__).read_bytes()
        body = b"\n".join(line for line in code.splitlines()
                          if not line.startswith(b"from policies.candidates."))
        parts.append(body.replace(b"def features(x):", f"def block_{letter}(x):".encode()))
    records = [_strip().astype(np.float32), np.asfortranarray(_strip(-4))]
    for x in records:
        x.flags.writeable = False
    reference = [g.features(x) for x in records]
    with _modules(_compile("inference.py", b"\n\n".join(parts))) as package:
        for i in (0, 1, 1, 0):
            actual = package.inference.block_g(records[i])
            for value, expected in zip(actual, reference[i], strict=True):
                assert value.shape == (72,) and value.dtype == np.float64
                assert np.isfinite(value).all()
                np.testing.assert_array_equal(value, expected)
