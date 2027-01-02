"""Test independent AQ replay, special-case sampling and public accounting."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import passage_design as design, passage_verify as audit
from test_next_cross_design import _dictionary, _waves


@pytest.fixture(scope="module")
def source():
    return _compile("inference.py", design.source("AQ"))


@pytest.mark.parametrize("k", [0, 1, 4, 5, 6, 13])
def test_independent_replay_all_arms_and_diagnostics(k, source):
    rng = np.random.default_rng(833)
    q, r = rng.normal(0., .4, (k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    stats = np.full((3, 2, len(audit.STAT_NAMES)), np.nan)
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        observed = inf._aq_codes(q, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(q, r, stats, inf)
        assert tuple(errors) == audit.IDENTITIES and max(errors.values()) < 1.e-12
        for name, width in audit.WIDTHS.items():
            assert expected[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-12)
        stats[1, 1, 7] += 1.e-4
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, stats, inf)


@pytest.mark.parametrize("drift", ["alignment", "assignment", "beta", "p", "travel", "channel", "short"])
def test_reject_reversed_alignment_or_wrong_prediction(drift, source):
    rng = np.random.default_rng(842)
    k = 4 if drift == "short" else 7
    q, r = rng.normal(size=(k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        broken = SimpleNamespace(**{name: getattr(inf, name) for name in (
            "_al_offsets", "_al_interpolate", "_ao_predict", "_aq_products", "_aq_channels", "_aq_travel")})
        if drift == "alignment":
            broken._al_offsets = lambda x: -inf._al_offsets(x)
        elif drift == "assignment":
            broken._aq_products = lambda x, y: inf._aq_products(x, y)[[1, 0, 2]]
        elif drift == "short":
            broken._aq_products = lambda x, y: np.ones((3, 336))
        elif drift == "travel":
            def change_travel(x):
                a, errors = inf._aq_travel(x)
                a[0, 1] += .01
                return a, errors
            broken._aq_travel = change_travel
        elif drift == "channel":
            def change_channel(x, scale):
                rows, norm, length, errors = inf._aq_channels(x, scale)
                rows[0, 1, 6] += .01
                return rows, norm, length, errors
            broken._aq_channels = change_channel
        else:
            def change(x):
                observed = inf._ao_predict(x)
                observed[("beta", "p").index(drift)][0, 1, 2] += .01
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


@pytest.mark.parametrize("direction", [-1., 1.])
def test_rank_walk_distributes_net_travel_equally_on_repeated_crossings(source, direction):
    p = np.zeros((15, 6))
    p[:5, 0] = [3., -2., 2., -2., 3.]
    p[:5, 1] = [3., -2., 2., -2., -1.]
    p[:4, 2] = [-1., 0., 3., -1.]
    p *= direction
    expected = np.zeros_like(p)
    expected[[0, 2, 4], 0] = [1.+2./3., 2./3., 1.+2./3.]
    expected[2, 2] = 1.
    a, errors = audit._travel(p, _check)
    np.testing.assert_allclose(a, expected)
    assert max(errors) < 1.e-14
    with _modules(source) as mod:
        np.testing.assert_allclose(mod.inference._aq_travel(p)[0], expected)


@pytest.mark.parametrize("n,scale", [(15, .05), (11, .02)])
def test_rotation_sign_time_controls_and_rms_row(n, scale, source):
    p = np.random.default_rng(746).normal(0., .05, (n, 6))
    p[0] = 0.
    p[:, -1] = 0.
    with _modules(source) as mod:
        rows, norm, length, errors = mod.inference._aq_channels(p, scale)
    h, magnitude, size, _ = audit._channels(p, scale, _check)
    np.testing.assert_allclose(rows, h, atol=1.e-14, rtol=0.)
    assert np.isclose(norm, magnitude) and np.isclose(length, size) and max(errors) < 1.e-14
    back, net = np.split(rows, 2, axis=2)
    u = np.tanh(np.vstack((p, np.sqrt(np.mean(p*p, axis=0))))/scale)
    np.testing.assert_allclose(back**2+net**2, np.broadcast_to(u**2, back.shape), atol=1.e-15)
    np.testing.assert_array_equal(rows[:, -1], np.repeat(rows[:1, -1], 3, axis=0))
    assert not rows[:, 0].any() and not rows[:, :, [5, 11]].any()
    assert (back*net >= 0).all()
    assert not np.allclose(h[0], h[1]) and not np.allclose(h[0], h[2])


@pytest.mark.parametrize("scale", [0., 1.e-14, 1.e-10, np.nextafter(1.e-10, 1.), 1.])
def test_joint_floor_and_single_nonzero_cell(scale, source):
    p = np.zeros((15, 6))
    p[1, 0] = scale
    with _modules(source) as mod:
        rows, norm, length, errors = mod.inference._aq_channels(p, .05)
    assert length == scale and not any(errors)
    np.testing.assert_allclose(rows, audit._channels(p, .05, _check)[0], atol=1.e-15)
    if scale <= 1.e-10:
        assert not rows.any() and norm == 0.
    else:
        np.testing.assert_array_equal(rows[0], rows[1])
        assert rows[0, 1, 6] > 0 and rows[2, 1, 6] == 0.
        assert rows[2, 1, 0] > 0 and rows[0, -1, 6] > 0


@pytest.mark.parametrize("nonzero", [0, 1])
def test_zero_prediction_triggers_only_one_segment_fallback(nonzero, source):
    rng = np.random.default_rng(701)
    segments = [np.zeros((5, n, 12)) for n in (16, 12)]
    segments[nonzero][:] = rng.normal(0., .2, segments[nonzero].shape)
    # An isolated chest lead cannot be predicted from zero inputs.
    segments[1-nonzero][:, 1, 6] = 1.
    stats = np.empty((3, 2, len(audit.STAT_NAMES)))
    with _modules(source) as mod:
        codes = mod.inference._aq_products(*segments, stats)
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
        rows = [inf._aq_codes(*inf._al_beats(x)[:2], design.NAMES) for x in waves]
    codes = {k: np.stack([row[k] for row in rows]) for k in design.NAMES}
    with threadpool_limits(1):
        result = audit._fold(0, np.arange(3), waves, dictionary, codes, old, supported, supported, stats)
    assert result["checked"] == 3 and result["direct"] == 2
    assert result["missing_both"] == result["missing"] == result["ac_missing"] == 1
    assert max(result["errors"].values()) < audit.TOL
    audit._check_distances(result, {"timing": result["energy"]["AQ"]})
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
                             delta2=0. if a == "AQ" else 60., return2=180., net2=120.,
                             near_zero_prediction=0, near_zero_net=0, max_energy_error=0.,
                             max_cell_error=0., max_absolute_error=0., max_signed_error=0.)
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
    assert s["energy"]["AQflat"]["R"]["delta2"] == 300.
    assert s["energy"]["AQ"]["Q"]["return2"] == 900. and s["max_error"] == 0.


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("extra_fallback",),
    ("r_fallback",), ("fallback",), ("errors", "beta"), ("errors", "products"),
    ("errors", "registration"), ("errors", "equation"), ("errors", "absolute"),
    ("errors", "signed"), ("errors", "step_bounds"), ("errors", "crossings"),
    ("errors", "travel"), ("errors", "cell_energy"), ("energy", "AQflat", "R", "max_signed_error"),
    ("energy", "AQshift", "R", "max_absolute_error"), ("energy", "AQ", "Q", "near_zero_net"),
    ("energy", "AQflat", "R", "near_zero_prediction"), ("energy", "AQflat", "Q", "max_cell_error"),
    ("energy", "AQshift", "R", "max_cell_error"), ("energy", "AQ", "Q", "eligible_beats"),
    ("energy", "AQ", "Q", "return2"), ("energy", "AQshift", "R", "net2"),
    ("energy", "AQ", "Q", "target"), ("energy", "AQ", "R", "delta2"),
    ("energy", "AQflat", "Q", "actual"), ("energy", "AQshift", "R", "max_energy_error"),
    ("perturbations", "AQflat", "q_rms_distance"), ("perturbations", "AQshift", "mean_dot"),
])
def test_public_drift_rejected(report, path):
    changed = deepcopy(report)
    value = changed["folds"][0]
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
