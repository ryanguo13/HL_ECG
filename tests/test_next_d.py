"""D uses only synthetic QRS complexes and known measurement tables here."""

from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source
from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a import features as a
from policies.candidates.next_d import features as d
from policies.candidates.T.builder import sources


def _strip(wide=(), delayed=()):
    time = np.arange(500) * 2 - 500
    width = np.ones((10, 1))
    width[list(wide)] = 1.65
    qrs = (np.exp(-.5 * (time / (11 * width)) ** 2)
           - .3 * np.exp(-.5 * ((time - 32 * width) / (9 * width)) ** 2))
    x = np.tile(qrs, (12, 1, 1))
    x[6:8, list(delayed)] += .52 * np.exp(-.5 * ((time - 70) / 9) ** 2)
    return x.reshape(12, 5000)


def test_only_repeated_morphology_changes_a_fixed_template():
    steady, template, _ = d.features(_strip())
    single, _, _ = d.features(_strip(wide=(2,)))
    np.testing.assert_array_equal(single, steady)
    assert single[6] == 0. and single[15] == 1.
    wide, same, _ = d.features(_strip(wide=(2, 3, 4)))
    delayed, same_again, _ = d.features(_strip(delayed=(1, 3, 5)))
    np.testing.assert_array_equal(same, template)
    np.testing.assert_array_equal(same_again, template)
    assert wide[7] >= 24. and not wide[8:13].any()
    assert delayed[8] >= 16. and delayed[12] == delayed[8]
    np.testing.assert_array_equal(delayed[13:16], [.7, .3, 0.])


def test_rearranging_beats_changes_only_continuity():
    run, _, reduced = d.features(_strip(wide=(2, 3, 4)))
    separate, _, other = d.features(_strip(wide=(1, 3, 5)))
    np.testing.assert_array_equal(reduced, other)
    np.testing.assert_array_equal(run[-3:], [5, 3, 2 / 9])
    np.testing.assert_array_equal(separate[-3:], [4, 1, 6 / 9])


def test_terminal_medians_use_valid_leads_threshold_and_qrs_window():
    beats = np.zeros((3, 12, 161))
    beats[:, :, 60] = 1.
    beats[0, 6, 80] = .2  # equality counts
    beats[0, 7, 80] = .199
    beats[0, 10, 69] = .3
    beats[0, 4, 66] = .3
    beats[0, 8] = 0.  # missing V3, but V4 is usable
    beats[0, 1, 120] = 4.  # outside QRS
    beats[1, 8:10, 60] = .024  # neither anterior lead reaches the absolute floor
    values, valid = d._d_measure(beats, np.array([[50, 111], [50, 111], [-1, -1]]))
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_array_equal(values[0], [122, 20, 0, 6, 0, 20])
    assert not values[1:].any()


def test_mode_distances_are_inclusive_with_deterministic_ties():
    values = np.zeros((4, 6))
    values[:, 0] = [116, 80, 104, 92]
    # Nearest pairs are 12 ms apart. This arrangement also offers a central
    # neighborhood with three beats, leaving too few for the second group.
    valid = np.ones(4, bool)
    assert d._d_groups(values, valid)[8] == 1.
    values[:, 0] = [116, 80, 128, 92]
    first = d._d_groups(values, valid)
    reverse = d._d_groups(values[::-1], valid)
    np.testing.assert_array_equal(first, reverse)
    np.testing.assert_array_equal(first[[0, 6, 7, 8]], [36, .5, .5, 0])
    # With identical widths, the regional shift alone can meet separation.
    values[:, 0] = 80
    values[::2, 1] = 15
    assert d._d_groups(values, valid)[8] == 1.
    values[::2, 1] = 16
    assert d._d_groups(values, valid)[1] == 16


def test_rejected_beats_and_unassigned_outliers_break_runs():
    values = np.zeros((9, 6))
    values[:, 0] = [80, 80, 80, 80, 160, 120, 120, 80, 120]
    valid = np.ones(9, bool)
    valid[[2, 7]] = False
    groups = d._d_groups(values, valid)
    np.testing.assert_array_equal(groups[[0, 6, 7, 8]], [40, 3 / 7, 3 / 7, 0])
    np.testing.assert_array_equal(groups[-3:], [2, 2, 0.])


def test_missing_data_and_dc_rejection():
    x = _strip(delayed=(1, 4, 9))
    baseline = d.features(x)[0]
    shifted = d.features(x + np.linspace(-.4, .4, 12)[:, None])[0]
    np.testing.assert_array_equal(baseline, shifted)
    x[6:8] = 0.
    for bad in (x, np.zeros_like(x)):
        missing = d.features(bad)[0]
        np.testing.assert_array_equal(np.flatnonzero(missing), [6, 15])
        np.testing.assert_array_equal(missing[[6, 15]], [1., 1.])
    for wrong in (x[:, :-1], x.astype(int), np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            d.features(wrong)


def test_appended_source_passes_audit_and_matches_in_both_orders():
    parent, _ = sources()
    shared = Path(a.__file__).read_bytes().replace(b"def features(x):", b"def a_features(x):")
    body = Path(d.__file__).read_bytes()
    line = b"from policies.candidates.next_a.features import _a_detect, _a_bounds, _a_smooth"
    assert body.count(line) == 1
    body = body.replace(line, b"").replace(b"def features(x):", b"def d_features(x):")
    combined = b"\n\n".join((parent, shared, body))
    audit_source(combined, "inference.py")
    records = [_strip(wide=(3, 4)).astype(np.float32),
               np.asfortranarray(_strip(delayed=(1, 3, 6)))]
    records[0].flags.writeable = False
    reference = [d.features(x) for x in records]
    with _modules(_compile("inference.py", combined)) as package:
        for i in (0, 1, 1, 0):
            actual = package.inference.d_features(records[i])
            for value, expected, length in zip(actual, reference[i], (19, 7, 16), strict=True):
                assert value.shape == (length,) and value.dtype == np.float64
                assert np.isfinite(value).all()
                np.testing.assert_array_equal(value, expected)
                np.testing.assert_array_equal(value, actual[0][:length])
