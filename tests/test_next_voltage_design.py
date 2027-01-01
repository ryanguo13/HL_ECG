"""N uses only T columns. All waveform and dictionary inputs below are synthetic."""

from math import tanh

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.T.builder import sources
from scripts.next_hl import voltage_design as design


def test_t_source_layout_and_audited_training_fragment():
    compiled = _compile("inference.py", sources()[0])
    training = _compile("training.py", design.training_source())
    rng = np.random.default_rng(17)
    t = rng.uniform(0., 1., size=(7, 1895))
    expected = design.additions(t)
    with _modules(compiled, training) as mod:
        names = mod.inference.FEATURE_NAMES
        assert len(names) == 1895
        assert names[314:316] == ("f3.sokolow_lyon_3mv", "f3.cornell_2mv")
        leads = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
        assert tuple(leads[i] for i in design.LATERAL) == ("aVL", "I", "V6", "V5")
        assert tuple(leads[i] for i in design.ANTERIOR) == ("V1", "V2", "V3", "V4")
        for i, lead in enumerate(leads):
            assert names[330 + i] == f"f3.{lead}.missing"
            for offset, field in ((0, "r_mv"), (15, "t_inverted"), (10, "st20_0p1mv"),
                                  (11, "st_slope_0p1mv")):
                assert names[342 + 18*i + offset] == f"f3.{lead}.{field}"
        replay = mod.training.additions(t)
    for k in design.NAMES:
        np.testing.assert_array_equal(replay[k], expected[k])


def test_hand_computed_strain_uses_fixed_denominator_and_clipped_t_columns():
    t = np.zeros((4, 1895))
    t[:, 314:316] = [[.5, 2.], [2., .5], [1., 1.], [0., 0.]]
    t[:, 318:320] = 6.  # Neither existing aggregate gives the requested leadwise strain.
    for lead, data in {
        4: (.7, .8, -1., .6),     # aVL contributes tanh(1) * .8 * tanh(.7).
        0: (1.4, 1., -.1, 1.),   # I has no depression after the slope adjustment.
        11: (6., .5, -6., 6.),    # V6 stored extremes give a depression argument of 3.
        6: (.35, .6, 0., -.8),   # V1 contributes only to the location control.
        2: (2., 1., -4., -1.),   # III is outside both groups.
    }.items():
        t[:3, 342 + 18*lead + np.array([0, 15, 10, 11])] = data
    t[:, 330 + 10] = 1.  # Missing V5 retains its all-zero F3 measurements.
    t[3, 294] = 1.  # Missing template.
    t.flags.writeable = False
    lateral = (tanh(1.) * .8 * tanh(.7) + tanh(6./.7) * .5 * tanh(3.)) / 4.
    anterior = tanh(.5) * .6 * tanh(.4) / 4.
    result = design.additions(t)
    assert tuple(result) == design.NAMES == ("N", "Nsort", "Nshift", "NS", "NC", "Nzero")
    assert [design.width(k) for k in result] == [2, 2, 2, 1, 1, 0]
    np.testing.assert_allclose(result["N"], t[:, 314:316] * lateral, atol=1e-15, rtol=0)
    np.testing.assert_allclose(result["Nshift"], t[:, 314:316] * anterior, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(result["Nsort"], np.sort(result["N"], axis=1)[:, ::-1])
    np.testing.assert_array_equal(result["Nsort"][0], result["Nsort"][1])
    np.testing.assert_array_equal(result["NS"], result["N"][:, :1])
    np.testing.assert_array_equal(result["NC"], result["N"][:, 1:])
    assert result["Nzero"].shape == (len(t), 0)
    for k, a in result.items():
        assert a.dtype == np.float64 and not a[3].any()
        assert not np.shares_memory(a, t)
        assert design.additions(t[:0])[k].shape == (0, design.width(k))
        assert design.additions(t.astype(np.float32))[k].dtype == np.float64


def test_standalone_sources_single_and_batch_match_synthetic_irel(monkeypatch):
    monkeypatch.setattr(design.blocks, "t_sources", sources)
    dictionary = dict(pca_mean=np.zeros(91), pca_whitening=np.eye(91, 16),
                      gmm_priors=np.full(24, 1/24), gmm_means=np.zeros((24, 16)), gmm_vars=np.ones((24, 16)))
    t = np.arange(5000) % 500 - 180
    qrs = np.exp(-.5 * (t / 5.)**2) - .35 * np.exp(-.5 * ((t - 15) / 4.)**2)
    st = np.exp(-.5 * ((t - 49) / 15.)**2)
    wave = np.exp(-.5 * ((t - 112) / 24.)**2)
    gain = np.linspace(.45, 1.4, 12)[:, None]
    x = np.repeat((gain * qrs - .13 * st - .26 * gain[::-1] * wave)[None, :, :], 2, axis=0)
    x[1, 4] -= 1.3 * st  # aVL crosses the F3 clipping boundary.
    x[1, 10] = 0.  # A real missing-lead path in F3, without loading any ECG.
    original = design.blocks.inference("Irel")
    with _modules(_compile("inference.py", original)) as mod:
        base = mod.inference.features_batch(x, dictionary)
        names = mod.inference.FEATURE_NAMES
    assert base.shape == (2, 2534) and base[1, 340] == 1.
    assert np.all(base[1, 342 + 10*18:342 + 11*18] == 0.)
    assert base[1, 352 + 4*18] == -6.
    z = design.additions(base[:, :1895])
    assert np.all(z["N"] > 0) and np.all(z["Nshift"] > 0)
    assert not np.array_equal(z["Nshift"], z["N"])
    encoded = {k: design.source(k) for k in design.NAMES}
    assert len(set(encoded.values())) == 6 and encoded["Nzero"] == original
    for k, src in encoded.items():
        expected = np.column_stack((base, z[k]))
        coef = .002 * np.cos(np.arange(expected.shape[1] * 5).reshape(-1, 5))
        params = dict(dictionary, coef=coef, bias=np.zeros(5), slope=np.ones(5), offset=np.zeros(5))
        with _modules(_compile("inference.py", src)) as mod:
            inf = mod.inference
            assert inf.FEATURE_NAMES[:2534] == names
            assert len(inf.FEATURE_NAMES) == expected.shape[1]
            actual = inf.features_batch(x, dictionary)
            model = inf.Predictor(params)
            single = [model.observe(row.copy()) for row in x]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(np.stack([a[0] for a in single]), expected, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.stack([a[1] for a in single]), expected @ coef, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("bad", [np.zeros(1895), np.zeros((2, 583)), np.zeros((2, 2534)),
                                 np.full((2, 1895), np.inf), np.zeros((2, 1895), dtype=complex)])
def test_invalid_t_or_unknown_design_is_rejected(bad):
    with pytest.raises(ValueError, match="T matrix"):
        design.additions(bad)
    for function in (design.source, design.width):
        with pytest.raises(ValueError, match="Unregistered"):
            function("Irel")
