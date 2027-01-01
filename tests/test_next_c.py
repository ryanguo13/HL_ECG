"""Synthetic timing, lead identity and deployment tests for C."""

from pathlib import Path

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a import features as a
from policies.candidates.next_c import features as c
from policies.candidates.T.builder import sources as t_sources


def _strip(q=0.):
    t = np.arange(5000) * 2 % 1000 - 500

    def pulse(at, sigma):
        return np.exp(-.5 * ((t - at) / sigma) ** 2)

    r = np.array([.8, 1., .3, -.9, .4, .7, .2, .4, .7, 1.2, 1., .8])[:, None]
    s = np.array([.1, .1, .1, -.1, .05, .1, .9, 1., .8, .5, .2, .1])[:, None]
    x = (r * pulse(0, 11) - s * pulse(31, 8) - .05 * r * pulse(-28, 6)
         + .12 * r * pulse(-155, 19) + .25 * r * pulse(260, 48))
    x[7:9] -= q * pulse(-30, 10)
    return x


def _named(result):
    full, control = result
    assert full.shape == (93,) and control.shape == (1,)
    np.testing.assert_array_equal(full[:1], control)
    return dict(zip(c.C_FULL_NAMES, full, strict=True))


def _summary(beats, end=100):
    return _named(c._c_summarize(beats, np.tile([50, end], (len(beats), 1))))


def test_composed_deployment_audit_and_determinism():
    code_a = Path(a.__file__).read_bytes().replace(b"def features(x):", b"def a_features(x):")
    code_c = Path(c.__file__).read_bytes().replace(b"def features(x):", b"def c_features(x):")
    dependency = b"from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth"
    assert code_c.count(dependency) == 1
    source = b"\n\n".join((t_sources()[0], code_a, code_c.replace(dependency, b"")))
    assert len(set(c.C_FULL_NAMES)) == 93
    assert c.C_FULL_NAMES[:1] == c.C_CONTROL_NAMES
    assert c.C_FULL_NAMES[77] == "c.V1_V2.common_mv_ms"
    inputs = [_strip().astype(np.float32), np.asfortranarray(_strip(.5))]
    for x in inputs:
        x.flags.writeable = False
    expected = [c.features(x) for x in inputs]
    with _modules(_compile("inference.py", source)) as package:
        assert len(package.inference.FEATURE_NAMES) == 1895
        for i in (0, 1, 1, 0):
            output = package.inference.c_features(inputs[i])
            for actual, ref in zip(output, expected[i], strict=True):
                assert actual.dtype == np.float64 and np.isfinite(actual).all()
                np.testing.assert_array_equal(actual, ref)


def test_areas_use_milliseconds_and_stop_before_s_or_end():
    beats = np.zeros((1, 12, 161))
    beats[0, 0, 50:60] = -.1
    beats[0, 0, 60:70] = -.2
    beats[0, 0, 70:85] = -.3
    beats[0, 1, 50:55] = -.1
    beats[0, 1, 55] = .036
    beats[0, 1, 56:79] = -1.
    row = _summary(beats)
    assert row["c.I.area0_20_mv_ms"] == pytest.approx(2.)
    assert row["c.I.area20_40_mv_ms"] == pytest.approx(4.)
    assert row["c.I.area40_60_mv_ms"] == pytest.approx(6.)
    assert row["c.I.longest_ms"] == 60
    assert row["c.II.area0_20_mv_ms"] == pytest.approx(1.)
    assert row["c.II.area20_40_mv_ms"] == row["c.II.area40_60_mv_ms"] == 0.
    assert row["c.II.longest_ms"] == 10 and row["c.II.rate20"] == 0.
    assert row["c.max_lead_median_area_mv_ms"] == pytest.approx(12.)
    short = _summary(beats, end=72)
    assert short["c.I.area40_60_mv_ms"] == pytest.approx(1.2)
    assert short["c.I.longest_ms"] == 44


def test_consecutive_duration_and_same_sample_overlap():
    beats = np.zeros((3, 12, 161))
    beats[:, 1, 50:60] = -.3
    beats[0, 5, 54:64] = -.2
    beats[1, 5, 55:65] = -.2
    beats[2, 5, 60:70] = -.2
    beats[:, 2, 50:65] = -.2
    beats[:, 2, 57] = -.025
    row = _summary(beats)
    assert row["c.II.rate20"] == row["c.aVF.rate20"] == 1.
    assert row["c.II_aVF.sync_rate12"] == pytest.approx(1 / 3)
    assert row["c.II_aVF.common_mv_ms"] == pytest.approx(2.)
    assert row["c.III.longest_ms"] == 14 and row["c.III.rate20"] == 0.


def test_identical_marginals_do_not_imply_same_beat_synchrony():
    aligned = np.zeros((4, 12, 161))
    aligned[:2, 0, 50:63] = -.4
    aligned[:2, 4, 50:63] = -.3
    separate = aligned.copy()
    separate[:, 4] = separate[::-1, 4].copy()
    both = _summary(aligned)
    apart = _summary(separate)
    for key in c.C_FULL_NAMES[:77]:
        assert both[key] == apart[key]
    assert both["c.I_aVL.sync_rate12"] == .5 and apart["c.I_aVL.sync_rate12"] == 0.
    assert both["c.I_aVL.common_mv_ms"] > apart["c.I_aVL.common_mv_ms"]


def test_control_uses_one_lead_and_precludes_switching_across_beats():
    beats = np.zeros((3, 12, 161))
    beats[np.arange(3), [6, 7, 8], 50:60] = -.5
    row = _summary(beats)
    assert row["c.max_lead_median_area_mv_ms"] == 0.
    assert row["c.V1.rate20"] == row["c.V2.rate20"] == row["c.V3.rate20"] == pytest.approx(1 / 3)


def test_chest_balance_drop_and_missing_lead_do_not_create_transition():
    beats = np.zeros((2, 12, 161))
    beats[:, 6, 55] = -.3
    beats[0, 7, 58] = .4
    beats[1, 7, 58] = .049
    beats[:, 8, 55] = -.4
    row = _summary(beats)
    assert row["c.V1.balance"] == pytest.approx(-.3 / .35)
    assert row["c.V1_V2.transition_rate"] == .5
    assert row["c.V2_V3.drop"] == pytest.approx(.4 / .45)
    assert row["c.V3_V4.transition_rate"] == row["c.V4_V5.drop"] == 0.


def test_end_to_end_early_negative_pair_and_fixed_dc():
    ordinary = _named(c.features(_strip()))
    x = _strip(.5)
    shifted = x + np.linspace(-.4, .4, 12)[:, None]
    row = _named(c.features(x))
    assert ordinary["c.V2_V3.sync_rate12"] == 0.
    assert row["c.V2_V3.sync_rate12"] == 1.
    assert row["c.V2_V3.common_mv_ms"] > ordinary["c.V2_V3.common_mv_ms"] + 5.
    for before, after in zip(c.features(x), c.features(shifted), strict=True):
        np.testing.assert_allclose(before, after, atol=1e-12)
    x[7] = 50.
    missing = _named(c.features(x))
    assert missing["c.V3.rate20"] > 0.
    assert all(v == 0. for key, v in missing.items() if "V2" in key)


def test_unusable_and_invalid_strips():
    flat = np.zeros((12, 5000))
    lone = flat.copy()
    lone[1] = _strip()[1]
    for x in (flat, lone):
        assert not any(_named(c.features(x)).values())
    for x in (flat[:, 1:], flat.astype(int), np.full_like(flat, np.nan), np.full_like(flat, np.inf)):
        with pytest.raises(ValueError):
            c.features(x)
