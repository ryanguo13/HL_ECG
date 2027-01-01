"""Synthetic controls for same-beat, same-pair repolarization."""

from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source, runtime_guard
from policies.candidates.next_b import features as b
from policies.candidates.T.builder import sources


def _strip():
    # Ten identical QRS complexes, 1 s apart at 500 Hz.
    ms = np.arange(500) * 2 - 350
    qrs = np.exp(-.5 * (ms / 10) ** 2) - .16 * np.exp(-.5 * ((ms - 28) / 7) ** 2)
    qrs[np.abs(ms) > 54] = 0.
    return np.tile(qrs, (12, 10)).reshape(12, 10, 500)


def _change(x, leads, first, last, st=0., t=0., slope=0.):
    ms = np.arange(500) * 2 - 350
    # Disjoint supports, including the halo of the T smoothing window.
    plateau = np.clip(np.minimum(ms - 48, 116 - ms) / 14, 0., 1.)
    wave = np.maximum(0., 1. - np.abs(ms - 258) / 70)
    x[leads, first:last] += (st + slope * (ms - 92) / 40) * plateau + t * wave


def _blocks(x):
    full, control = b.features(x.reshape(12, 5000))
    assert full.shape == (268,) and control.shape == (192,)
    assert full.dtype == control.dtype == np.float64 and np.isfinite(full).all()
    np.testing.assert_array_equal(full[:192], control)
    return control.reshape(12, 4, 4), full[192:-4].reshape(4, 6, 3), full[-4:]


def test_disjoint_beats_match_all_marginals_but_lose_cooccurrence():
    together, apart = _strip(), _strip()
    for x in together, apart:
        _change(x, [0, 4], 0, 5, st=-.13)
    _change(together, [0, 4], 0, 5, t=-.20)
    _change(apart, [0, 4], 5, 10, t=-.20)
    control, same, _ = _blocks(together)
    other, split, _ = _blocks(apart)
    np.testing.assert_allclose(control, other, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(control[0, [1, 3], 3], [.5, .5])
    np.testing.assert_array_equal(same[2, 0, :2], [.5, 5])
    np.testing.assert_array_equal(split[2, 0, :2], [0., 0.])
    assert same[2, 0, 2] > .30 > split[2, 0, 2]


def test_pairs_cannot_switch_mid_run_or_cross_nonadjacent_leads():
    x = _strip()
    _change(x, [4, 0], 0, 4, st=-.13, t=-.2)
    _change(x, [11, 10], 4, 10, st=-.13, t=-.2)
    _change(x, [1, 2], 0, 10, st=-.13, t=-.2)  # aVF absent between II and III
    _, local, _ = _blocks(x)
    np.testing.assert_array_equal(local[2, 0, :2], [.6, 6])
    np.testing.assert_array_equal(local[3, 0, :2], [0., 0.])


def test_reciprocal_polarity_slope_and_main_qrs_direction():
    x = _strip()
    _change(x, [1, 5], 0, 8, st=.12, t=.2, slope=.08)
    _change(x, [4, 0], 0, 8, st=-.12, t=-.2, slope=-.08)
    _, local, mirror = _blocks(x)
    np.testing.assert_array_equal(local[2, :, 0], [.8, 0., .8, 0., .8, .8])
    np.testing.assert_array_equal(local[3, :, 0], [0., .8, 0., .8, 0., 0.])
    assert mirror[0] == .8 and mirror[1] > .4 and mirror[2] == 0.
    _, inverted, reverse = _blocks(-x)
    np.testing.assert_array_equal(inverted[:, 4:], local[:, 4:])
    np.testing.assert_array_equal(reverse, mirror[[2, 3, 0, 1]])
    x[[4, 0], :, :198] *= -1  # invert QRS alone
    _, changed, _ = _blocks(x)
    np.testing.assert_array_equal(changed[2, 4:, 0], [0., 0.])


def test_incomplete_window_breaks_runs_and_never_counts_as_a_miss():
    valid = np.array([True, True, False, True, True, True])
    margins = np.full((5, 2, 1), 2.)
    margins[:2, 1] = 5.
    margins[2, 1] = .9  # second pair is stronger but less frequent
    stats = b._b_pairs(margins, valid, ((0, 2),))
    np.testing.assert_allclose(stats[0, 0], [1., 3., 2 / 3])


def test_t_limits_exclude_next_qrs_and_short_cycles(monkeypatch):
    # Isolate the time bounds from variability in synthetic peak detection.
    centers = np.array([200, 300, 500, 1000])
    monkeypatch.setattr(b, "_f3_anchors", lambda x: (np.ones(12, bool), centers, .4))
    monkeypatch.setattr(b, "_f3_template", lambda *args: (None, 120, 160))
    x = np.zeros((12, 5000))
    x[:, centers] = 3.
    x[:, 420:440] = -.25
    x[:, 700:720] = .3
    x[:, 1170:1190] = .4  # beyond the final beat's median-RR cap
    values, valid = b._b_measure(x)
    np.testing.assert_array_equal(valid, [False, True, True, True])
    np.testing.assert_allclose(values[:, 0, 3], [-.25, .3, 0.], atol=1e-12)
    centers[:] = [200, 300, 400, 500]
    monkeypatch.setattr(b, "_f3_anchors", lambda x: (np.ones(12, bool), centers, .2))
    assert not b.features(x)[0].any()


def test_baseline_quality_and_degenerate_inputs():
    x = _strip()
    _change(x, [6, 7], 0, 10, st=.13, t=.2)
    raw = x.reshape(12, 5000)
    shifted = raw + np.linspace(-.4, .5, 12)[:, None]
    np.testing.assert_allclose(b.features(raw)[0], b.features(shifted)[0], atol=1e-12)
    raw[7] = 0.
    control, local, _ = _blocks(raw)
    assert not control[7].any() and not local[0].any()
    for flat in (np.zeros_like(raw), np.full_like(raw, np.nan)):
        assert not b.features(flat)[0].any()
    with pytest.raises(ValueError):
        b.features(raw[:, :-1])


def test_composed_t_source_is_audited_and_order_independent():
    parent, _ = sources()
    extra = Path(b.__file__).read_bytes()
    line = b"from policies.candidates.F3.extension import _f3_anchors, _f3_template"
    assert extra.count(line) == 1
    extra = extra.replace(line, b"").replace(b"def features(x):", b"def _next_b(x):")
    source = parent + b"\n\n" + extra
    audit_source(source, "inference.py")
    code = compile(source, "inference.py", "exec")
    x = _strip()
    _change(x, [6, 7], 1, 7, st=-.13, t=-.2)
    records = np.stack((x, -x, _strip())).reshape(3, 12, 5000).astype(np.float32)
    records.flags.writeable = False
    reference = [b.features(row) for row in records]
    namespace = {"__name__": "_hl_candidate.inference"}
    with runtime_guard():
        exec(code, namespace)
        observed = [namespace["_next_b"](row) for row in records[::-1]]
    for expected, actual in zip(reference, reversed(observed), strict=True):
        for left, right in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(left, right)
