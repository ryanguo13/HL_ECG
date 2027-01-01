"""Synthetic identities and independent public checks of the grouped-fit AG audit."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import ag_moments as audit
from scripts.next_hl.transfer_verify import _reference


def _sample(beats=5):
    t = np.arange(beats*16*12).reshape(beats, 16, 12)
    u = np.sin(.17*t+.0004*t*t)/4
    r = np.cos(.03*t[:, :12]+.00051*t[:, :12]**2)
    expected, _ = _reference(u, r)
    codes = np.stack([expected[k] for k in audit.ARMS])
    return u, r, codes


@pytest.mark.parametrize("beats", [1, 2, 5, 6])
def test_temporal_projection_replays_all_controls_and_partitions(beats):
    u, r, codes = _sample(beats)
    d = audit._measure(u, r, codes)
    np.testing.assert_allclose(d["mean"]+d["scatter"], codes[0], atol=1e-14)
    assert d["errors"].max() < 1e-14
    np.testing.assert_allclose(np.ptp(d["energy"][:, 0], axis=1), 0, atol=1e-14)
    s = d["spectrum"]
    np.testing.assert_allclose(s[:, 4], s[:, 5:8].sum(1), atol=1e-14)
    if beats <= 2:
        np.testing.assert_allclose(d["residual"], 0, atol=1e-14)
        np.testing.assert_allclose(d["pivot_mean"], d["mean"], atol=1e-14)
    else:
        assert np.linalg.norm(d["residual"]) > .001
    if beats == 1:
        assert np.isnan(d["turns"]).all() and np.isnan(d["stability"]).all()


def test_nonadditive_median_two_orders_and_tied_pivot():
    m = np.array([0., 10., 8.])[:, None, None]
    s = np.array([9., 0., 1.])[:, None, None]
    pooled, parts = audit._allocation(m+s, m, s)
    assert pooled.item() == 9
    # Both single medians sum to 9 in this tied case. Stable middle is the last beat.
    np.testing.assert_allclose(parts[:, 0]*np.sqrt(2*(9**2+1/144)), [8, 1, 0, 8])
    s[0] = 20.
    pooled, parts = audit._allocation(m+s, m, s)
    assert pooled.item() == 10
    np.testing.assert_allclose(parts[:, 0]*np.sqrt(2*(10**2+1/144)), [8.5, 1.5, 1, 10])


def test_stationary_measured_and_zero_reference_have_no_projection():
    x = np.ones((3, 16, 12))*.1
    ref = np.zeros((3, 12, 12))
    for a, b in ((x, ref+np.arange(12)[None, :, None]/50), (x*np.arange(16)[None, :, None], ref)):
        parts, d = audit._block(a, b, np.zeros((3, 192)))
        assert not parts.any() and not d["energy"].any()
        assert np.isnan(d["turns"]).all()


def test_gram_minor_matches_explicit_turn_comparison():
    x = _sample()[0]
    p, q = np.triu_indices(12, k=1)
    area = x[:, :-1, p]*x[:, 1:, q] - x[:, :-1, q]*x[:, 1:, p]
    a, b = np.triu_indices(len(x), k=1)
    for col, target in enumerate((area[b], -area[b, ::-1], np.roll(area[b], 7, axis=1))):
        expected = 2*np.sum(area[a]*target)/np.sum(area[a]**2+target**2)
        assert audit._turns(x)[col] == pytest.approx(expected, abs=1e-12)
    duplicated = np.repeat(x[:1], 2, axis=0)
    assert audit._turns(duplicated)[0] == pytest.approx(1.)
    duplicated[1] = duplicated[1, ::-1]
    assert audit._turns(duplicated)[1] == pytest.approx(1.)


def test_drift_and_empty_input_fail_closed():
    u, r, codes = _sample()
    codes[1, 127] += .01
    with pytest.raises(ValueError, match="drift"):
        audit._measure(u, r, codes)
    with pytest.raises(ValueError, match="Invalid"):
        audit._measure(u[:0], r[:0], codes)


def test_half_pair_gains_have_positive_endpoint_bins():
    truth = np.array([True, False, True, False])
    scores = np.array([[2, 1, 0, 2], [1, 1, 1, 2], [2, 1, 0, 2], [0, 1, 2, 2]], float)
    panel = audit._partition(truth, scores, {"g": np.array([2, 0, 1, 0])})
    assert panel["cells"]["g"] == [[0]*7, [1, 0, 1, 0, 0, 0, 3], [1, 2, 0, 0, 0, 3, 0]]
    assert audit.effects([panel], "g", 1, "AC")["rate"] == -.25
    assert audit.effects([panel], "g", 0, "AC")["rate"] is None
    with pytest.raises(ValueError, match="levels"):
        audit._partition(truth, scores, {"g": np.array([0, 3, 0, 2])})


def test_public_energies_and_bitmaps():
    report = audit._read("ag_moments")
    audit.check_public(report)
    assert report["supported"]["beats"] == 195714
    assert report["supported"]["n"] == 17054 and report["one_beat"] == 8
    assert report["hyp_cd_no_sttc"]["with_MI"][0]["n"] == 100
    assert report["hyp_cd_no_sttc"]["without_MI"][0]["n"] == 235
    for group, expected in (("STTC_MI", [285, 123, -53]), ("HYP_no_STTC", [408, 383, 869])):
        panel = report["outcomes"][group]
        for k, ref in enumerate(audit.REFERENCES):
            assert sum(sum(audit.effects(panel, "Q_weak", j, ref)["net"]) for j in range(3)) == expected[k]
    altered = deepcopy(report)
    altered["outcomes"]["STTC_MI"][0]["cells"]["Q_weak"][1][1] += 1
    with pytest.raises(ValueError, match="bitmaps"):
        audit.check_public(altered)
    altered = deepcopy(report)
    altered["supported"]["Q"]["energy"][0][1] += .01
    with pytest.raises(ValueError, match="energy"):
        audit.check_public(altered)
