"""Test independent AR replay, special-case sampling and public accounting."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import replicate_design as design, replicate_verify as audit
from test_next_cross_design import _dictionary, _waves


@pytest.fixture(scope="module")
def source():
    return _compile("inference.py", design.source("AR"))


@pytest.mark.parametrize("k", [0, 1, 4, 5, 6, 13])
def test_independent_replay_all_arms_and_diagnostics(k, source):
    rng = np.random.default_rng(833)
    q, r = rng.normal(0., .4, (k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    stats = np.full((3, 2, len(audit.STAT_NAMES)), np.nan)
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        observed = inf._ar_codes(q, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(q, r, stats, inf)
        assert tuple(errors) == audit.IDENTITIES and max(errors.values()) < 1.e-12
        for name, width in audit.WIDTHS.items():
            assert expected[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-12)
        stats[1, 1, 7] += 1.e-4
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, stats, inf)


@pytest.mark.parametrize("drift", [
    "alignment", "assignment", "beta", "prediction", "half", "axes", "projection",
    "coefficients", "directions", "reconstruction", "channel", "short",
])
def test_reject_changed_alignment_or_reconstruction(drift, source):
    rng = np.random.default_rng(842)
    k = 4 if drift == "short" else 11
    q, r = rng.normal(size=(k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        broken = SimpleNamespace(**{name: getattr(inf, name) for name in (
            "_al_offsets", "_al_interpolate", "_ao_predict", "_ar_products", "_ar_compress",
            "_ar_medians", "_ar_residual", "_ar_reconstruct")})
        if drift == "alignment":
            broken._al_offsets = lambda x: -inf._al_offsets(x)
        elif drift == "assignment":
            broken._ar_products = lambda x, y: inf._ar_products(x, y)[[1, 0, 2]]
        elif drift == "short":
            broken._ar_products = lambda x, y: np.ones((3, 336))
        elif drift == "half":
            def wrong_half(x):
                p, e = inf._ar_medians(x)
                if len(x) < k:
                    p[0, 0] += .01
                return p, e
            broken._ar_medians = wrong_half
        elif drift == "channel":
            broken._ar_compress = lambda x, scale: -inf._ar_compress(x, scale)
        elif drift in ("axes", "projection"):
            def change_axis(p, e):
                values = inf._ar_residual(p, e)
                values[0 if drift == "axes" else 2][1, 1] += .01
                return values
            broken._ar_residual = change_axis
        elif drift in ("coefficients", "directions", "reconstruction"):
            def change_ridge(v):
                values = inf._ar_reconstruct(v)
                values[("coefficients", "directions", "reconstruction").index(drift)].flat[2] += .01
                return values
            broken._ar_reconstruct = change_ridge
        else:
            def change(x):
                observed = inf._ao_predict(x)
                observed[("beta", "prediction").index(drift)][0, 1, 2] += .01
                return observed
            broken._ao_predict = change
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, inf=broken)


def test_excludes_held_beat_target_and_redundant_limb_leads(source):
    x = np.random.default_rng(729).normal(0., .4, (7, 16, 12))
    # Registration precedes the leave-one-beat-out operation.
    with _modules(source) as mod:
        inf = mod.inference
        beta, p = inf._ao_predict(x)[:2]
        explicit, error = audit._predict(x, beta)
        assert error < audit.TOL
        np.testing.assert_allclose(explicit[0], beta, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(explicit[1], p, atol=1.e-13, rtol=0.)
        for i in (0, 2, len(x)-1):
            outlier = x.copy()
            outlier[i, :, 6] *= 1.e9
            actual = inf._ao_predict(outlier)
            np.testing.assert_array_equal(actual[0][i], beta[i])
            np.testing.assert_array_equal(actual[1][i, :, 0], p[i, :, 0])
        x[:, :, 2:6] = 1.e9
        for before, after in zip((beta, p), inf._ao_predict(x)[:2], strict=True):
            np.testing.assert_array_equal(before, after)


def _check(key, x, y):
    np.testing.assert_allclose(x, y, atol=1.e-13, rtol=0., err_msg=key)


@pytest.mark.parametrize("n", [11, 15])
def test_lead_omission_directions_and_shift(n, source):
    v = np.zeros((2, n, 6))
    v[0, n//2, 0], v[1, 0, 1] = 1., 2.
    with _modules(source) as mod:
        inf = mod.inference
        _, fitted, result = inf._ar_reconstruct(v)
        expected = audit._reconstruct(v, inf, _check)
        np.testing.assert_allclose(expected, result, atol=1.e-13, rtol=0.)
        assert not result[:2].any()
        # Only delayed lead 1 of the other half can explain lead 0 here.
        assert fitted[2, 0, n//2, 0] > 0.
        assert np.count_nonzero(fitted) == 1
        assert result[2, n//2, 0] == fitted[2, 0, n//2, 0]/2.
        v[1, :, 0] = 1.e5
        np.testing.assert_array_equal(inf._ar_reconstruct(v)[1][:, 0, :, 0], fitted[:, 0, :, 0])
        # A lead cannot explain itself, including when the halves agree exactly.
        v[:, :, 1] = 0.
        assert not inf._ar_reconstruct(v)[1].any()


@pytest.mark.parametrize("scale", [0., 1.e-14, 1.e-12, np.nextafter(1.e-12, 1.), .2])
def test_axis_cutoff_and_linear_dependence(scale, source):
    p = np.zeros((11, 6))
    p[5, 0] = scale
    p[:, 1] = .25
    e = np.ones_like(p)
    with _modules(source) as mod:
        inf = mod.inference
        a, b, v = inf._ar_residual(p, e)
        np.testing.assert_allclose(v, audit._residual(p, e, inf, _check), atol=1.e-13, rtol=0.)
        assert bool(a[5, 0]) == (scale > 1.e-12)
        assert not b[:, 1].any()
        np.testing.assert_allclose(v[:, 1], 0., atol=1.e-15)
        np.testing.assert_array_equal(v[:, 2:], e[:, 2:])


def test_half_registration_starts_from_original_samples(source):
    x = np.random.default_rng(58).normal(0., .1, (9, 16, 12))
    with _modules(source) as mod:
        inf = mod.inference
        assert not inf._al_offsets(x[1::2]).any()
        assert inf._al_offsets(x[::2]).any()
        aligned = inf._al_interpolate(x, inf._al_offsets(x))
        assert not np.allclose(inf._ar_medians(x[1::2])[0], inf._ar_medians(aligned[1::2])[0])
        observed = inf._ar_block(x, .05, .01)
        actual = observed.reshape(3, 16, 12)
        energy = np.sum(observed**2, axis=1)
        assert np.ptp(energy) > 1.e-7
        rows = actual*np.sqrt(2./(1.-2.*energy[:, None, None]))
        for arm in rows:
            np.testing.assert_allclose(arm[:, :6], rows[0, :, :6], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(audit._block(x, .05, .01, None, _check)[0], observed,
                                   atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("nonzero", [0, 1])
def test_isolated_chest_lead_gives_one_zero_segment(nonzero, source):
    rng = np.random.default_rng(701)
    segments = [np.zeros((5, n, 12)) for n in (16, 12)]
    segments[nonzero][:] = rng.normal(0., .2, segments[nonzero].shape)
    # An isolated chest lead cannot be predicted from zero inputs.
    segments[1-nonzero][:, 1, 6] = 1.
    stats = np.empty((3, 2, len(audit.STAT_NAMES)))
    with _modules(source) as mod:
        codes = mod.inference._ar_products(*segments, stats)
    q, r = np.split(codes, [192], axis=1)
    assert (q, r)[nonzero].any() and not (q, r)[1-nonzero].any()
    assert stats[:, 1-nonzero, 1].all() and not stats[:, nonzero, 1].any()


def test_sample_includes_every_special_row_once_and_only_in_target_fold():
    ids = np.arange(0, 200, 2)
    beats = np.full(200, 5)
    beats[:8:2] = [0, 1, 3, 4]
    ac = np.ones(200, dtype=bool)
    ac[[0, 2, 3, 8, 10]] = False
    fallback = np.zeros((200, 2), bool)
    fallback[[8, 10, 12, 16], 0] = True
    fallback[[12, 18, 19], 1] = True
    direct, sample, special = audit._selected(ids, beats, ac, fallback)
    np.testing.assert_array_equal(direct, 2*np.linspace(4, 99, audit.SAMPLE, dtype=int))
    np.testing.assert_array_equal(special, [0, 2, 4, 6, 8, 10, 12, 16, 18])
    np.testing.assert_array_equal(sample, np.union1d(direct, special))
    with pytest.raises(ValueError, match="Insufficient"):
        audit._selected(ids[:35], beats, ac, fallback)


def test_fold_from_synthetic_strips_including_cpu_fallback(monkeypatch, source):
    waves = _waves()
    waves[:2] += np.random.default_rng(112).normal(scale=.001, size=waves[:2].shape)
    dictionary = _dictionary(113)
    monkeypatch.setattr(audit, "SAMPLE", 2)
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        old = inf.features_batch(waves, dictionary)[:, -639:]
        stats = np.empty((3, 3, 2, len(audit.STAT_NAMES)))
        _, supported = design.encode(inf, waves, old, stats)
        rows = [inf._ar_codes(*inf._al_beats(x)[:2], design.NAMES) for x in waves]
    codes = {k: np.stack([row[k] for row in rows]) for k in design.NAMES}
    with threadpool_limits(1):
        result = audit._fold(0, np.arange(3), waves, dictionary, codes, old, supported, supported, stats)
    assert result["checked"] == 3 and result["direct"] == 2
    assert result["missing_both"] == result["missing"] == result["ac_missing"] == 1
    assert max(result["errors"].values()) < audit.TOL
    audit._check_distances(result, {"timing": result["energy"]["AR"]})
    for column in (1, 3, 5, 6, 7):
        broken = stats.copy()
        broken[0, 0, 0, column] += .01
        with pytest.raises(ValueError):
            audit._diagnostics(broken, codes, np.arange(3))


@pytest.fixture
def report(monkeypatch):
    # Synthetic populations exercise intersections with the prior samples.
    prior, rows = [], []
    for i in audit.FOLDS:
        n = 3414 + int(i < 2)
        fixed = dict(outer=i, support=n-3, missing=3, direct=32, short=4, ac_missing=5+int(i == 0),
                     missing_both=1, short_ac_missing=1, direct_ac_missing=1)
        size = 3+4+32+fixed["ac_missing"]-3
        prior.append(dict(**fixed, checked=size+1, extra_fallback=1,
                          timing={s: dict(beats=30008, eligible_beats=30000) for s in audit.SIDES}))
        energy = {a: {s: dict(beats=30008, eligible_beats=30000, target=300., actual=300.,
                             delta2=0. if a == "AR" else 60., prediction2=180., reconstruction2=120.,
                             near_zero_prediction=0, near_zero_reconstruction=0, max_energy_error=0.,
                             max_shared_error=0., raw_prediction2=50., raw_reconstruction2=2.)
                      for s in audit.SIDES} for a in audit.ADJUSTED}
        count = fixed["support"]
        dist = {a: dict(mean_dot=540./count, changed=3000, q_changed=2500, r_changed=2200,
                        rms_distance=np.sqrt(120./count), q_rms_distance=np.sqrt(60./count),
                        r_rms_distance=np.sqrt(60./count)) for a in audit.CONTROLS}
        rows.append(dict(**fixed, checked=size+2, extra_fallback=2, q_fallback=2, r_fallback=2, fallback=3,
                         errors=dict.fromkeys(audit.CHECKS, 0.), energy=energy, perturbations=dist))
    monkeypatch.setattr(audit, "_read", lambda key: {"folds": prior} if key == "warp_verify" else None)
    return dict(split="fit", widths=dict(audit.WIDTHS), folds=rows, summary=audit._summary(rows))


def test_public_coverage_and_aggregate_energy(report):
    audit.check_public(report)
    s = report["summary"]
    assert s["direct"] == 160 and s["ac_missing"] == 26 and s["extra_fallback"] == 10
    assert s["checked"] == 160+26+15+20-15+10
    assert s["energy"]["ARwithin"]["R"]["delta2"] == 300.
    assert s["energy"]["AR"]["Q"]["prediction2"] == 900. and s["max_error"] == 0.


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("extra_fallback",),
    ("r_fallback",), ("fallback",), ("errors", "beta"), ("errors", "products"),
    ("errors", "registration"), ("errors", "equation"), ("errors", "axes"),
    ("errors", "orthogonal"), ("errors", "projection"), ("errors", "shift_gram"),
    ("errors", "ridge_equation"), ("errors", "directions"), ("energy", "ARwithin", "R", "raw_reconstruction2"),
    ("energy", "ARshift", "R", "raw_prediction2"), ("energy", "AR", "Q", "near_zero_reconstruction"),
    ("energy", "ARwithin", "R", "near_zero_prediction"), ("energy", "ARwithin", "Q", "max_shared_error"),
    ("energy", "ARshift", "R", "max_shared_error"), ("energy", "AR", "Q", "eligible_beats"),
    ("energy", "AR", "Q", "prediction2"), ("energy", "ARshift", "R", "reconstruction2"),
    ("energy", "AR", "Q", "target"), ("energy", "AR", "R", "delta2"),
    ("energy", "ARwithin", "Q", "actual"), ("energy", "ARshift", "R", "max_energy_error"),
    ("perturbations", "ARwithin", "q_rms_distance"), ("perturbations", "ARshift", "mean_dot"),
])
def test_public_drift_rejected(report, path):
    changed = deepcopy(report)
    value = changed["folds"][0]
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
