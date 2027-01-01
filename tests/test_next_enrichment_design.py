"""Registered V transforms and deployable CPU scorers on synthetic strips."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_v import features as v
from scripts.next_hl import blocks, enrichment_design as design, enrichment_verify as verify
from scripts.next_hl import fisher_repeat, p_background


def test_relative_is_antisymmetric_and_d_vanishes_at_equal_conditionals():
    qa, qb = np.array([[.5, .25, 0., .25]]), np.array([[.25, .5, .25, 0.]])
    x = np.array([-.5, .25, 1.5])
    sa, sb = qa[..., None] * x, qb[..., None] * x
    r, d = v._v_relative(qa, sa, qb, sb, 400., 580.)
    np.testing.assert_array_equal(d, 0.)
    np.testing.assert_allclose(r, (qa - qb) / np.sqrt(qa + qb + 1/400 + 1/580))
    a, b = v._v_relative(qa, sa, qb, 2 * sb, 400., 580.)
    c, e = v._v_relative(qb, 2 * sb, qa, sa, 580., 400.)
    np.testing.assert_allclose(a, -c)
    np.testing.assert_allclose(b, -e)
    assert b[0, 0, 0] > 0 and not b[0, 2:].any()


def test_complement_cancellation_is_checked_before_clipping():
    qa = np.array([[.25, .75]])
    sa = qa[..., None] * .1
    qb, sb = np.array([[0., 1.]]), np.array([[[0.], [-1.]]])
    na, nb = np.array([[440]]), np.array([[540]])
    qf, sf = (440 * qa + 540 * qb) / 980, (440 * sa + 540 * sb) / 980
    mass, scatter = v._v_background(qa, sa, qf - 1e-12, sf - 1e-12, na, nb)
    assert mass[0, 0] == 0. and np.all(scatter >= -mass[..., None])
    for bad_q, bad_s in ((qf - 1e-8, sf), (qf, sf - 1e-8)):
        with pytest.raises(ValueError, match="complementary"):
            v._v_background(qa, sa, bad_q, bad_s, na, nb)


def test_smoothed_power_preserves_sign_zero_and_independent_scale():
    prior = np.array([.2, .8])
    raw = np.array([[1e-14, -.001], [.6, .7], [0., 0.]])
    scaled = raw / np.sqrt(prior)
    expected = scaled / np.sqrt(np.abs(scaled) + 1 / 980)
    expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), 1e-12) * np.sqrt(2)
    np.testing.assert_allclose(v._v_smooth(raw, prior), expected)


def _data():
    rng = np.random.default_rng(77)
    dictionary = dict(pca_mean=rng.normal(0, .04, 91), pca_whitening=np.eye(91, 16),
                      gmm_priors=rng.dirichlet(np.ones(24)), gmm_means=rng.normal(0, .4, (24, 16)),
                      gmm_vars=rng.uniform(.15, 1.2, (24, 16)))
    t = np.arange(5000) % 400 - 140
    pulse = np.exp(-.5*(t/4.)**2) - .4*np.exp(-.5*((t-16)/5.)**2)
    wave = np.linspace(.45, 1.3, 12)[:, None] * (pulse - .2*np.exp(-.5*((t-125)/26.)**2))
    return np.stack((wave, np.roll(wave, 27, axis=1), np.zeros_like(wave))).astype(np.float32), dictionary


def test_compiled_programs_preserve_old_columns_and_match_independent_sums():
    assert design.NAMES == ("V", "Vshift", "Vraw", "Vcat", "Vdup", "Vfull", "VnoR", "VnoD")
    assert [design.width(k) for k in design.NAMES] == [816]*5 + [408, 792, 432]
    for fn in (design.source, design.width):
        with pytest.raises(ValueError, match="Unregistered"):
            fn("Vnone")
    waves, d = _data()
    waves.flags.writeable = False
    expected = []
    with threadpool_limits(1), _modules(_compile("inference.py", blocks.inference("Irel"))) as mod:
        inf = mod.inference
        old, names = inf.features_batch(waves, d), inf.FEATURE_NAMES
        for x in waves:
            mask = np.zeros(980, bool)
            slots = fisher_repeat.windows(inf._f3_anchors(x.astype(float))[1])
            if len(slots) >= 5:
                mask[slots.ravel()] = True
            q, s, _ = p_background._strip(inf, x, d, mask)
            expected.append(verify._expected(q, s, mask.sum(), d["gmm_priors"]))
    assert np.linalg.norm(expected[0]["V"] - expected[0]["Vshift"]) > .01
    for key in design.NAMES:
        extra = np.stack([r[key] for r in expected])
        matrix = np.column_stack((old[:, :1895], extra, old[:, 1895:]))
        coef = .001 * np.cos(np.arange(matrix.shape[1] * 5).reshape(-1, 5))
        params = dict(d, coef=coef, bias=np.arange(5.)/10, slope=np.ones(5), offset=np.zeros(5))
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(key))) as mod:
            inf = mod.inference
            assert inf.FEATURE_NAMES[:1895] + inf.FEATURE_NAMES[1895 + design.width(key):] == names
            assert len(set(inf.FEATURE_NAMES)) == matrix.shape[1]
            model = inf.Predictor(params)
            batch = inf.features_batch(waves, d)
            single, raw = map(np.stack, zip(*(model.observe(x)[:2] for x in waves), strict=True))
            forward = np.stack([model.predict_proba(x) for x in waves])
            reverse = np.stack([model.predict_proba(x) for x in waves[::-1]])
        np.testing.assert_array_equal(forward, reverse[::-1])
        np.testing.assert_allclose(single, matrix, atol=2e-10, rtol=0)
        np.testing.assert_allclose(batch, matrix, atol=2e-10, rtol=0)
        np.testing.assert_allclose(raw, matrix @ coef + params["bias"], atol=2e-10, rtol=0)
        assert not single[-1, 1895:1895 + design.width(key)].any()
