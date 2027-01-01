import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.T.builder import sources
from scripts.next_hl import spatial_design as spatial


@pytest.mark.parametrize("name", spatial.NAMES)
def test_phase_major_layout_and_unmodified_columns(name):
    z = np.arange(3 * 639).reshape(3, 639)
    z.flags.writeable = False
    pairs = ((6, 9), (7, 10), (8, 11)) if name == "Lfar" else ((6, 7), (8, 9), (10, 11))
    expected = []
    for row in z:
        values = list(row[:351])
        for offset, keep in ((351, "Lprod"), (495, "Lwave")):
            for phase in range(12):
                start = offset + phase * 12
                leads = row[start:start + 12]
                values.extend(leads if name == keep else leads[:6])
                if name != keep:
                    values.extend((leads[a] + leads[b]) / 2 for a, b in pairs)
        expected.append(values)
    result = spatial.transform(name, z)
    assert result.shape == (3, 603 if name in ("Lwave", "Lprod") else 567)
    np.testing.assert_array_equal(result, expected)
    assert spatial.transform(name, z[:0]).shape == (0, spatial.width(name))


@pytest.mark.parametrize("offset,phase,lead", [(351, 1, 6), (495, 9, 7)])
def test_far_control_collapses_opposing_responses_that_local_pairs_retain(offset, phase, lead):
    z = np.zeros((2, 639))
    col = offset + phase * 12 + lead
    z[0, [col, col + 3]] = [.8, -.8]
    z[1, [col, col + 3]] = [-.8, .8]
    far, local = (spatial.transform(name, z) for name in ("Lfar", "Lboth"))
    np.testing.assert_array_equal(far[0], far[1])
    assert np.count_nonzero(local[0] != local[1]) == 2
    # Conversely, opposite V1 and V2 disappear only under adjacent pooling.
    z.fill(0.)
    z[1, offset + 6:offset + 8] = [.5, -.5]
    assert not spatial.transform("Lboth", z).any()
    assert spatial.transform("Lfar", z).any()


def test_standalone_predictors_match_training_transform_on_waveforms(monkeypatch):
    # Only deterministic synthetic parameters and strips. No dictionary fit.
    monkeypatch.setattr(spatial.blocks, "t_sources", sources)
    d = dict(pca_mean=np.zeros(91), pca_whitening=np.eye(91, 16),
             gmm_priors=np.full(24, 1 / 24), gmm_means=np.zeros((24, 16)), gmm_vars=np.ones((24, 16)))
    t = np.arange(5000) % 500 - 200
    gain = np.linspace(-.95, 1., 12)[:, None]
    qrs = np.exp(-.5 * (t / 5.)**2) - .35 * np.exp(-.5 * ((t - 15) / 4.)**2)
    wave = .15 * np.exp(-.5 * ((t - 125) / 25.)**2)
    x = np.stack([gain * qrs + sign * gain[::-1] * wave for sign in (1., -1.)])
    with _modules(_compile("inference.py", spatial.blocks.inference("Irel"))) as mod:
        original = mod.inference.features_batch(x, d)
    assert np.any(original[:, 1895 + 495:]) and np.any(original[:, 1895 + 351:1895 + 495])
    for name in spatial.NAMES:
        z = spatial.transform(name, original[:, 1895:])
        expected = np.column_stack((original[:, :1895], z))
        w = np.sin(np.arange(expected.shape[1] * 5).reshape(-1, 5)) * .002
        with _modules(_compile("inference.py", spatial.source(name))) as mod:
            inf = mod.inference
            assert len(inf.FEATURE_NAMES) == 1895 + spatial.width(name)
            batch = inf.features_batch(x, d)
            model = inf.Predictor(dict(d, coef=w, bias=np.zeros(5), slope=np.ones(5), offset=np.zeros(5)))
            single = [model.observe(row.copy()) for row in x]
        np.testing.assert_array_equal(batch, expected)
        np.testing.assert_allclose(np.stack([a[0] for a in single]), expected, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.stack([a[1] for a in single]), expected @ w, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("bad", [np.zeros(639), np.zeros((2, 495)), np.full((2, 639), np.nan)])
def test_invalid_design_rejected(bad):
    with pytest.raises(ValueError, match="Irel"):
        spatial.transform("Lboth", bad)
    for f in (spatial.width, spatial.source):
        with pytest.raises(ValueError, match="Unregistered"):
            f("Irel")
