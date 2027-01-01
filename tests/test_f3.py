"""Synthetic waveforms only. Exercise the standalone and composed F3 paths."""

import numpy as np
import pytest

from harness.audit_rules import runtime_guard
from harness.evaluate_policy import _compile, _modules
from policies.candidates.F3 import extension as f3
from scripts.build_candidate import sources


def _strip(*, width=1., qt_shift=0., p_shift=0., inverted=False, notch=False):
    # The periodic coordinate is in ms, with R centered on zero.
    time = (np.arange(5000) * 2 + 500) % 1000 - 500

    def pulse(at, sigma):
        return np.exp(-.5 * ((time - at) / sigma) ** 2)

    r = np.array([.8, 1., .3, -.9, .4, .7, .2, .4, .7, 1.2, 1., .8])[:, None]
    s = np.array([.1, .1, .1, -.1, .05, .1, .9, 1., .8, .5, .2, .1])[:, None]
    t = r * (-.25 if inverted else .25)
    x = (r * pulse(0, 11 * width) - s * pulse(31 * width, 8 * width)
         - .14 * r * pulse(-28 * width, 6 * width)
         + .12 * r * pulse(-155 - p_shift, 19)
         + t * pulse(260 + qt_shift, 48))
    if notch:
        x[6:8] += .8 * pulse(62, 10)
    return x


def _measure(x):
    values = f3.extra_features(x)
    assert values.dtype == np.float64
    assert values.shape == (len(f3.EXTRA_NAMES),)
    assert np.isfinite(values).all()
    return dict(zip(f3.EXTRA_NAMES, values, strict=True))


def test_guard_and_pruning():
    x = _strip().astype(np.float32)
    x.flags.writeable = False
    with runtime_guard():
        ref = f3.extra_features(x)
    for prune in (False, True):
        ib, tb = sources("F3", prune)
        with _modules(_compile("inference.py", ib), _compile("training.py", tb)) as candidate:
            mod = candidate.inference
            names = mod.EXTRA_NAMES
            batch = mod.features_batch(np.stack((x, x)))
            one = mod.features(x)
        n = len(ref) - (len(f3.F3_REDUNDANT) if prune else 0)
        assert names == f3.EXTRA_NAMES[:n]
        assert len(mod.FEATURE_NAMES) == len(set(mod.FEATURE_NAMES)) == 294 + n
        np.testing.assert_array_equal(one[294:], ref[:n])
        np.testing.assert_array_equal(batch, np.stack((one, one)))


def test_intervals_notching_and_polarity():
    normal = _measure(_strip())
    wide = _measure(_strip(width=1.55))
    delayed = _measure(_strip(p_shift=50, qt_shift=65))
    inverted = _measure(_strip(inverted=True))
    notched = _measure(_strip(notch=True))
    assert not normal["f3.anchor_missing"]
    assert normal["f3.rr_s"] == 1.
    assert .7 < normal["f3.qrs_100ms"] < 1.12
    assert wide["f3.qrs_100ms"] > normal["f3.qrs_100ms"] + .3
    assert wide["f3.wide_qrs"] > normal["f3.wide_qrs"]
    assert delayed["f3.pr_200ms"] > normal["f3.pr_200ms"] + .15 > .7
    assert delayed["f3.qt_400ms"] > normal["f3.qt_400ms"] + .1 > .9
    assert inverted["f3.qrst_angle_90deg"] > normal["f3.qrst_angle_90deg"] + .5
    assert inverted["f3.V5.t_0p25mv"] < 0 < normal["f3.V5.t_0p25mv"]
    assert notched["f3.right_rsr"] > normal["f3.right_rsr"] + .5


def test_voltage_distribution_preserves_physical_scale():
    x = _strip()
    moderate = _measure(x)
    high = _measure(2 * x)
    for field in ("sokolow_lyon_3mv", "cornell_2mv", "paired_mv", "peguero_3mv"):
        key = "f3." + field
        assert high[key] == pytest.approx(2 * moderate[key], rel=.03)
    # Moving an equally tall R from V5 to V3 breaks the S(V1) + R(V5/V6) pair.
    x[10] *= 2.5
    paired = _measure(x)
    x[[8, 10]] = x[[10, 8]]
    isolated = _measure(x)
    assert paired["f3.sokolow_lyon_3mv"] > isolated["f3.sokolow_lyon_3mv"] + .35
    assert paired["f3.paired_mv"] > isolated["f3.paired_mv"] + .35


def test_regional_pairs_and_reciprocity():
    x = _strip()
    time = (np.arange(5000) * 2 + 500) % 1000 - 500
    q = .4 * np.exp(-.5 * ((time + 33) / 12) ** 2)
    st = .18 * ((time > 50) & (time < 165))
    x[1] += st - q
    single = _measure(x)
    x[5] += st - q
    x[[0, 4]] -= st
    pair = _measure(x)
    assert pair["f3.inferior.q_pair"] > single["f3.inferior.q_pair"] + .3
    assert pair["f3.inferior.st_up_pair"] > single["f3.inferior.st_up_pair"] + 1.
    assert pair["f3.inferior_reciprocal"] > single["f3.inferior_reciprocal"] + .5


def test_axis_reversal_and_baseline_invariance():
    x = _strip()
    normal = _measure(x)
    shifted = _measure(x + np.linspace(-.6, .6, 12)[:, None])
    x[5] *= -1
    reversed_avf = _measure(x)
    assert normal["f3.axis_sin"] > .5 and reversed_avf["f3.axis_sin"] < -.5
    assert reversed_avf["f3.leftward"] > normal["f3.leftward"]
    for name in ("f3.qrs_100ms", "f3.sokolow_lyon_3mv", "f3.V5.st20_0p1mv", "f3.axis_cos"):
        assert normal[name] == pytest.approx(shifted[name], abs=1e-12)


def test_missing_channels_and_degenerate_inputs():
    x = _strip()
    x[0] = np.nan
    x[2] = 50.
    x[8] = 0.
    x[10] = np.where(np.arange(5000) % 2, -1., 1.)
    f = _measure(x)
    assert f["f3.axis_missing"] and f["f3.vcg_missing"]
    assert not f["f3.anchor_missing"] and f["f3.V6.r_mv"] > .5
    for lead in ("I", "III", "V3", "V5"):
        assert f[f"f3.{lead}.missing"]
        assert f[f"f3.{lead}.r_mv"] == 0
    lone = np.zeros_like(x)
    lone[7] = x[7]
    spike = np.zeros_like(x)
    spike[:, 2500] = 1.
    for bad in (np.zeros_like(x), np.full_like(x, np.nan), np.full_like(x, np.inf), lone, spike):
        f = _measure(bad)
        assert f["f3.anchor_missing"] and f["f3.qt_missing"]
        assert f["f3.sokolow_lyon_3mv"] == 0.
    with pytest.raises(ValueError):
        f3.extra_features(x[:, :-1])
