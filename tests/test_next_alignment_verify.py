"""Synthetic waves and public aggregate contract for the independent AF replay."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_af.features import _af_codes
from scripts.next_hl import alignment_design as design, alignment_verify as verify
from test_next_cross_design import _dictionary, _waves


@pytest.mark.parametrize("count", [0, 1, 2, 7, 12])
def test_direct_products_independent_control_transforms_and_shrinkage(count):
    rng = np.random.default_rng(481)
    v = rng.normal(size=(count, 16, 12))
    u = v/np.sqrt(.03 + np.sum(v*v, axis=-1, keepdims=True))
    r = np.tanh(rng.normal(size=(count, 12, 12)))
    expected, errors = verify._reference(u, r)
    actual = _af_codes(u, r, design.NAMES)
    assert set(errors) == set(verify.IDENTITIES) and max(errors.values()) < 2e-15
    for k, n in verify.WIDTHS.items():
        assert expected[k].shape == (n,)
        assert verify._error(actual[k], expected[k]) < 2e-15
    np.testing.assert_array_equal(actual["AFrrank"][192:], actual["AFwedge"])
    if count == 0:
        assert not any(x.any() for x in actual.values())


def test_constant_norm_ties_and_signed_lead_order():
    u = np.tile(.5*np.eye(12), (2, 1))[:16][None, :, :]
    r = np.tile(np.eye(12)[1], (1, 12, 1))
    a, errors = verify._reference(u, r)
    assert max(errors.values()) < 2e-15
    for k in ("AFqrank", "AFrrank"):
        np.testing.assert_array_equal(a[k], a["AF"])
    dot, area = a["AFdot"].reshape(16, 12), a["AFwedge"].reshape(16, 66)
    assert (dot[1] > 0).all() and not dot[0].any()
    assert area[0, 0] > 0 and area[2, 11] < 0 and not area[1].any()
    actual = _af_codes(u, r, design.NAMES)
    for k in design.NAMES:
        assert verify._error(actual[k], a[k]) < 2e-15
    _, order = verify._rank(u[:, ::-1])
    np.testing.assert_array_equal(order[0], np.arange(16))
    with pytest.raises(ValueError, match="replay"):
        verify._error(a["AF"], a["AFturn"])


def test_full_strip_detection_tail_and_disabled_leads():
    wave = _waves()[1].astype(float)
    wave[0] = 0.
    wave[1] *= -1
    wave[5, 1234] = 11.
    wave[:, 1800:2350] = 0.
    u, r, q = verify._beats(wave)
    assert len(q) > 1
    assert not u[:, :, [0, 5]].any() and not r[:, :, [0, 5]].any()
    with _modules(_compile("inference.py", design.source("AF"))) as pkg:
        actual = pkg.inference._af_beats(wave)
    for x, y in zip((u, r, q), actual, strict=True):
        assert verify._error(x, y) < 1e-13
    assert verify._qrs(np.zeros((12, 161)), 12) is None
    assert not len(verify._beats(np.zeros_like(wave))[0])


def test_cpu_fallbacks_and_record_perturbations(monkeypatch):
    monkeypatch.setattr(verify, "SAMPLE", 2)
    full = _waves()
    short = full[0].copy()
    short[:, 1150:] = 0.
    waves = np.concatenate((full, short[None]))
    waves.flags.writeable = False
    dictionary = _dictionary(172)
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AFoff"))) as pkg:
        old = pkg.inference.features_batch(waves, dictionary)[:, -639:]
    with _modules(_compile("inference.py", design.source("AF"))) as pkg:
        data, supported = design.encode(pkg.inference, waves, old[:, -288:])
    codes = dict(zip(design.CODES, data.transpose(1, 0, 2), strict=True))
    codes.update(AFdot=codes["AF"][:, :192], AFwedge=codes["AF"][:, 192:], AFoff=codes["AF"][:, :0])
    np.testing.assert_array_equal(supported, [1, 1, 0, 1])
    ac = np.array([True, True, False, False])
    with threadpool_limits(1):
        row = verify._fold(0, np.arange(4), waves, dictionary, codes, old, supported, ac)
    assert row["missing_both"] == row["missing"] == 1 and row["ac_missing"] == 2
    assert row["checked"] == 3 and max(row["errors"].values()) < 1e-12
    assert row["perturbations"]["AFrrank"]["wedge_changed"] == 0
    for p in row["perturbations"].values():
        assert p["rms_distance"]**2 == pytest.approx(
            p["dot_rms_distance"]**2 + p["wedge_rms_distance"]**2, abs=1e-14)
    codes["AFturn"] = codes["AFturn"].copy()
    codes["AFturn"][0, 0] += .001
    with pytest.raises(ValueError, match="replay"):
        verify._fold(0, np.arange(4), waves, dictionary, codes, old, supported, ac)


def test_sample_union_includes_ac_only_and_joint_missing():
    present = np.ones(101, bool)
    ac = present.copy()
    present[[0, 5, 99]] = False
    ac[[8, 9, 99, 100]] = False
    valid, sample, fallback = verify._selected(np.arange(101), present, ac)
    np.testing.assert_array_equal(fallback, [0, 5, 8, 9, 99, 100])
    np.testing.assert_array_equal(sample, np.union1d(valid[np.linspace(0, 97, 32, dtype=int)], fallback))
    with pytest.raises(ValueError, match="support"):
        verify._selected(np.arange(20), present, ac)


@pytest.mark.parametrize("drift", ["width", "support", "area", "rank", "changed", "rms", "summary"])
def test_public_summary_contract(drift):
    rows = []
    for ref in verify._read("orientation_verify")["folds"]:
        controls = {}
        for name in verify.CONTROLS:
            w = 0. if name == "AFrrank" else .4
            controls[name] = dict(changed=41, dot_changed=41, wedge_changed=0 if w == 0 else 41,
                                  rms_distance=np.hypot(.3, w), dot_rms_distance=.3,
                                  wedge_rms_distance=w, mean_dot=.2)
        rows.append(dict(ref, errors=dict.fromkeys(verify.CHECKS, 0.), perturbations=controls))
    report = dict(split="fit", widths=verify.WIDTHS.copy(), folds=rows, summary=verify._summary(rows))
    verify.check_public(report)
    if drift == "width":
        report["widths"]["AF"] += 1
    elif drift == "support":
        rows[0]["ac_missing"] -= 1
    elif drift == "area":
        rows[0]["errors"]["area"] = verify.TOL
    elif drift == "rank":
        rows[0]["perturbations"]["AFrrank"]["wedge_changed"] = 1
    elif drift == "changed":
        rows[0]["perturbations"]["AFturn"]["changed"] = 0
    elif drift == "rms":
        rows[0]["perturbations"]["AFqrank"]["dot_rms_distance"] = .07
    else:
        report["summary"]["max_error"] += .1
    with pytest.raises(ValueError):
        verify.check_public(report)
