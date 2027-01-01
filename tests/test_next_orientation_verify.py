"""Synthetic raw-waveform and aggregate checks for the independent AE replay."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ae.features import _ae_codes
from scripts.next_hl import orientation_verify as verify
from test_next_cross_design import _dictionary, _waves


@pytest.mark.parametrize("count", [0, 1, 2, 9, 14])
def test_independent_direct_matrix_controls(count):
    rng = np.random.default_rng(827)
    q = rng.uniform(-1, 1, (count, 12))
    r = rng.uniform(-1, 1, (count, 12, 12))
    expected, check = verify._reference(q, r)
    actual = _ae_codes(q, r, verify.design.NAMES)
    assert max(check.values()) < 2e-15
    for k, width in verify.WIDTHS.items():
        assert expected[k].shape == (width,)
        assert verify._error(expected[k], actual[k]) < 2e-15


def test_replay_cpu_distinguishes_single_beat_from_no_beat(monkeypatch):
    monkeypatch.setattr(verify, "SAMPLE", 2)
    full = _waves()
    short = full[0].copy()
    short[:, 1150:] = 0.
    waves = np.concatenate((full, short[None]))
    waves.flags.writeable = False
    dictionary = _dictionary(152)
    with threadpool_limits(1), _modules(_compile("inference.py", verify.design.source("AEoff"))) as pkg:
        inf = pkg.inference
        old = inf.features_batch(waves, dictionary)[:, -639:]
        ac = np.array([len(inf._p_slots(inf._f3_anchors(x.astype(float))[1])) >= 200 for x in waves])
    with _modules(_compile("inference.py", verify.design.source("AE"))) as pkg:
        data, present = verify.design.encode(pkg.inference, waves, old[:, -288:])
    codes = dict(zip(verify.design.CODES, data.transpose(1, 0, 2), strict=True))
    codes.update(AEsym=codes["AE"][:, :792], AEskew=codes["AE"][:, 792:], AEoff=codes["AE"][:, :0])
    np.testing.assert_array_equal(ac, [1, 1, 0, 0])
    np.testing.assert_array_equal(present, [1, 1, 0, 1])
    with threadpool_limits(1):
        row = verify._fold(0, np.arange(4), waves, dictionary, codes, old, present, ac)
    assert row["ac_missing"] == 2 and row["missing"] == row["missing_both"] == 1
    assert row["checked"] == 3 and max(row["errors"].values()) < 1e-12


def test_rr_tail_baseline_and_phase_order():
    wave = _waves()[1].astype(float)
    wave[0] = 0.
    wave[3] *= -1
    wave[:, 1500:2000] = 0.
    with _modules(_compile("inference.py", verify.design.source("AE"))) as pkg:
        r, q = pkg.inference._ae_beats(wave)
    qq, rr = verify._beats(wave)
    assert len(q) > 1 and not rr[:, :, 0].any()
    assert verify._error(qq, q) < 1e-13 and verify._error(rr, r) < 1e-13
    with pytest.raises(ValueError):
        verify._error(-qq, q)


def test_independent_sampling_includes_both_fallback_sets():
    present = np.ones(101, bool)
    ac = present.copy()
    present[[0, 5, 99]] = False
    ac[[8, 9, 99, 100]] = False
    valid, sample, fallback = verify._selected(np.arange(101), present, ac)
    np.testing.assert_array_equal(fallback, [0, 5, 8, 9, 99, 100])
    np.testing.assert_array_equal(sample, np.union1d(valid[np.linspace(0, 97, 32, dtype=int)], fallback))
    with pytest.raises(ValueError):
        verify._selected(np.arange(20), present, ac)


@pytest.mark.parametrize("drift", ["energy", "width", "support", "controls", "summary", "overlap"])
def test_summary_contract(monkeypatch, drift):
    previous = []
    rows = []
    for i in range(5):
        n, m = 3414 + int(i < 2), 5 + int(i == 0)
        previous.append(dict(support=n-m, missing=m))
        rows.append(dict(outer=i, support=n-11, missing=11, direct=32, ac_missing=m, missing_both=2,
                         checked=43, errors=dict.fromkeys(verify.CHECKS, 0.),
                         perturbations={k: dict(changed=41, rms_distance=.2, mean_dot=.2)
                                        for k in verify.CONTROLS}))
    monkeypatch.setattr(verify, "_read", lambda name: dict(folds=previous))
    report = dict(split="fit", widths=verify.WIDTHS.copy(), folds=rows, summary=verify._summary(rows))
    verify.check_public(report)
    if drift == "energy":
        rows[0]["errors"]["energy"] = verify.TOL
    elif drift == "width":
        report["widths"]["AE"] += 1
    elif drift == "support":
        rows[0]["support"] -= 1
    elif drift == "controls":
        rows[0]["perturbations"]["AEpool"]["changed"] = 0
    elif drift == "summary":
        report["summary"]["max_error"] += .001
    else:
        rows[0]["missing_both"] = 32
    with pytest.raises(ValueError):
        verify.check_public(report)
