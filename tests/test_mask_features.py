"""Synthetic binary masks only. All intervals are half-open at 500 Hz."""

from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source, runtime_guard
from policies.track_b import mask_features as b1


def _strip(starts=(200, 700, 1200, 1700), shift=0):
    x = np.zeros((24, 5000), dtype=np.uint8)
    for i in range(12):
        for start in starts:
            a = start + (shift if i == 11 else 0)
            x[i, a:a + 50] = 1
            x[i + 12, a + 50:a + 200] = 1
    return x


def _values(x):
    with np.errstate(all="raise"):
        z = b1.features(x)
    assert z.shape == (len(b1.FEATURE_NAMES),)
    assert z.dtype == np.float64 and np.isfinite(z).all()
    return dict(zip(b1.FEATURE_NAMES, z, strict=True))


def test_mask_order_half_open_durations_and_dice():
    z = _values(_strip(shift=5))
    assert z["b1.qrs.I.width_100ms.median"] == 1
    assert z["b1.stt.I.width_100ms.median"] == 3
    assert z["b1.qrs.V6.start_lag_50ms"] == z["b1.stt.V6.end_lag_50ms"] == .2
    assert z["b1.qrs.I.start_lag_50ms"] == 0
    assert z["b1.qrs.dice.I.V6"] == .9
    assert z["b1.stt.dice.I.V6"] == pytest.approx(145 / 150)
    assert z["b1.qrs.dice.I.II"] == 1
    assert z["b1.qt.V6.mean_400ms"] == z["b1.qt.V6.qrs_paired_fraction"] == 1
    assert z["b1.qt.V6.sd_400ms"] == z["b1.rr_proxy.rmssd_s"] == 0
    assert z["b1.rr_proxy.seconds.median"] == 1


def test_consensus_rhythm_and_lag_survive_missed_beat():
    x = _strip((200, 600, 1200, 1700), shift=-10)
    x[11, 590:640] = 0  # ST-T retained without its QRS
    z = _values(x)
    assert z["b1.qrs.consensus_per_10"] == .4
    assert z["b1.qrs.V6.consensus_hit"] == .75
    assert z["b1.qrs.V6.start_lag_50ms"] == -.4
    assert z["b1.stt.V6.consensus_hit"] == 1
    assert z["b1.qt.V6.stt_paired_fraction"] == .75
    assert z["b1.rr_proxy.seconds.mean"] == pytest.approx(1.)
    assert z["b1.rr_proxy.seconds.range"] == pytest.approx(.4)
    assert z["b1.rr_proxy.rmssd_s"] == pytest.approx(np.sqrt(.1))
    assert z["b1.rr_proxy.pnn50"] == 1


def test_censor_edges_and_reject_collisions_without_losing_independent_runs():
    x = np.zeros((24, 5000), dtype=bool)
    x[0, :12] = x[12, 12:162] = True
    x[0, 4890:4940] = x[12, 4940:] = True
    x[2, 500:621] = x[14, 621:640] = True  # overlong QRS, short ST-T
    x[3, 670:780] = x[15, 779:879] = True  # one-sample overlap
    x[16, 100:401] = True
    x[6, 200:320] = x[18, 320:620] = True
    x[7, 400:401] = x[19, 401:421] = True
    x[8, 400:450] = x[20, 451:601] = True  # gap is not a complete QT
    z = _values(x)
    assert z["b1.qrs.I.edge_fraction"] == z["b1.stt.I.edge_fraction"] == .5
    assert z["b1.qrs.I.width_100ms.mean"] == 1
    assert z["b1.stt.I.width_100ms.mean"] == 3
    assert z["b1.qt.I.qrs_paired_fraction"] == z["b1.qt.V3.stt_paired_fraction"] == 0
    assert z["b1.qrs.III.bad_width_fraction"] == z["b1.stt.III.bad_width_fraction"] == 1
    assert z["b1.stt.aVL.bad_width_fraction"] == 1
    assert z["b1.qrs.aVR.overlap_fraction"] == z["b1.stt.aVR.overlap_fraction"] == 1
    assert z["b1.qrs.aVR.missing"] == z["b1.stt.aVR.missing"] == 1
    assert z["b1.qt.V1.mean_400ms"] == pytest.approx(420 / 200)
    assert z["b1.qt.V2.mean_400ms"] == pytest.approx(21 / 200)


def test_width_variation_sparse_rhythm_and_unusable_masks():
    for level in (0, 1):
        z = _values(np.full((24, 5000), level))
        assert z["b1.qrs.active_fraction"] == z["b1.stt.active_fraction"] == 0
        assert z["b1.rr_proxy.missing"] == 1
        assert z["b1.qrs.I.edge_fraction"] == level
    assert _values(_strip((100,)))["b1.rr_proxy.missing"] == 1
    x = _strip((100, 600))
    x[0, 140:150] = 0
    z = _values(x)
    assert z["b1.rr_proxy.single_interval"] == 1 and z["b1.rr_proxy.rmssd_s"] == 0
    assert z["b1.qrs.I.width_100ms.mean_abs_step"] == pytest.approx(.2)
    assert z["b1.qrs.I.width_100ms.sd"] == pytest.approx(.1)
    x.fill(0)
    x[0, ::2] = 1
    assert _values(x)["b1.rr_proxy.below_240ms_fraction"] == 1


def test_audited_determinism_across_layout_dtype_and_translation():
    audit_source(Path(b1.__file__).read_bytes(), "inference.py")
    x = _strip(shift=3)
    x.flags.writeable = False
    shifted = np.asfortranarray(np.roll(x, 23, axis=1), dtype=np.float32)
    assert len(set(b1.FEATURE_NAMES)) == len(b1.FEATURE_NAMES)
    with runtime_guard():
        original = b1.features(x)
        moved = b1.features(shifted)
        repeated = b1.features(x)
    np.testing.assert_array_equal(original, repeated)
    np.testing.assert_array_equal(original, moved)


@pytest.mark.parametrize("invalid", [-1, .25, 2, np.nan, np.inf])
def test_reject_nonbinary_values_and_wrong_layout(invalid):
    x = _strip().astype(float)
    x[23, -1] = invalid
    with pytest.raises(ValueError, match="binary"):
        b1.features(x)
    with pytest.raises(ValueError, match="binary"):
        b1.features(_strip().T)
