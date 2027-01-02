"""Test independent AO replay, special-case sampling and public accounting."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import innovation_design as design, innovation_verify as audit
from test_next_cross_design import _dictionary, _waves


@pytest.fixture(scope="module")
def source():
    return _compile("inference.py", design.source("AO"))


@pytest.mark.parametrize("k", [0, 1, 4, 5, 6, 13])
def test_independent_replay_all_arms_and_diagnostics(k, source):
    rng = np.random.default_rng(833)
    q, r = rng.normal(0., .4, (k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    stats = np.full((3, 2, len(audit.STAT_NAMES)), np.nan)
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        observed = inf._ao_codes(q, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(q, r, stats, inf)
        assert tuple(errors) == audit.IDENTITIES and max(errors.values()) < 1.e-12
        for name, width in audit.WIDTHS.items():
            assert expected[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-12)
        stats[1, 1, 7] += 1.e-4
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, stats, inf)


@pytest.mark.parametrize("drift", ["alignment", "assignment", "beta", "p", "e", "shift", "error", "short"])
def test_reject_reversed_alignment_or_wrong_prediction(drift, source):
    rng = np.random.default_rng(842)
    k = 4 if drift == "short" else 7
    q, r = rng.normal(size=(k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        broken = SimpleNamespace(**{name: getattr(inf, name) for name in (
            "_al_offsets", "_al_interpolate", "_ao_predict", "_ao_products")})
        if drift == "alignment":
            broken._al_offsets = lambda x: -inf._al_offsets(x)
        elif drift == "assignment":
            broken._ao_products = lambda x, y: inf._ao_products(x, y)[[1, 0, 2]]
        elif drift == "short":
            broken._ao_products = lambda x, y: np.ones((3, 336))
        else:
            def change(x):
                observed = inf._ao_predict(x)
                observed[("beta", "p", "e", "shift", "error").index(drift)][0, 1, 2] += .01
                return observed
            broken._ao_predict = change
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, inf=broken)


def test_excludes_held_beat_redundant_limb_leads_and_only_shifts_predictors(source):
    x = np.random.default_rng(729).normal(0., .4, (7, 16, 12))
    # Work on registered voltages. Original AL registration itself uses all beats/leads.
    with _modules(source) as mod:
        inf = mod.inference
        beta, p, e, shift, se = original = inf._ao_predict(x)
        for i in (0, 2, len(x)-1):
            outlier = x.copy()
            outlier[i] *= 1.e9
            actual = inf._ao_predict(outlier)
            np.testing.assert_array_equal(actual[0][i], beta[i])
            np.testing.assert_array_equal(actual[3][i], shift[i])
        x[:, :, 2:6] = 1.e9
        for before, after in zip(original, inf._ao_predict(x), strict=True):
            np.testing.assert_array_equal(before, after)
        y = np.diff(x[:, :, 6:], axis=1)
        np.testing.assert_allclose(p+e, y, atol=1.e-15)
        np.testing.assert_allclose(shift+se, y, atol=1.e-15)
        np.testing.assert_allclose(shift[-1, :, 5], np.diff(x[0], axis=0)[:, [0, 1, 6, 7, 8, 9, 10]] @ beta[-1, 5],
                                   rtol=0., atol=1.e-15)
        assert not np.allclose(np.roll(p, -1, axis=0), shift)


@pytest.mark.parametrize("scale", [0., 1.e-14, 1.e-8, 1.])
def test_ridge_floor_rms_and_joint_degeneracy(source, scale):
    x = np.zeros((5, 16, 12))
    x[:, 1, 6] = scale
    stats = np.empty((3, 2, len(audit.STAT_NAMES)))
    with _modules(source) as mod:
        inf = mod.inference
        codes = inf._ao_products(x, np.zeros((5, 12, 12)), stats)
        assert not inf._ao_predict(x)[0].any()
        rows = codes[:, :192].reshape(3, 16, 12)
        assert not rows[:, :, :6].any() and not codes[:, 192:].any() and stats[:, 1, 1].all()
        if scale < 1.e-10:
            assert not codes.any() and stats[:, 0, 1].all()
        else:
            assert not stats[:, 0, 1].any()
            np.testing.assert_allclose(rows[0], rows[1], atol=1.e-15, rtol=0.)
            np.testing.assert_array_equal(rows[0, -1], rows[2, -1])
            np.testing.assert_array_equal(np.sort(rows[0, :-1, 6]), rows[2, :-1, 6])
            np.testing.assert_allclose(rows[0, -1, 6]/rows[0, 0, 6],
                                       np.tanh(scale*np.sqrt(2/15)/.01)/np.tanh(scale/.01))


@pytest.mark.parametrize("y, failed", [([-1, -1, 0, 1, 0], 0), ([-1, -1, 1, 0, 1], 1)])
def test_joint_fallback_if_only_one_direction_is_degenerate(source, y, failed):
    # Only I and V1 change, and only in the first interval. One of the two
    # predictions leaves a nonzero median error, the other a zero median.
    x = np.zeros((5, 16, 12))
    x[:4, 1:, 0] = -1.
    x[:, 1:, 6] = np.array(y)[:, None]
    with _modules(source) as mod:
        s = np.empty((3, len(design.STATS)))
        assert not mod.inference._ao_block(x, .05, .01, s).any()
        assert s[:, 1].all() and s[failed, 2] == 0. and s[1-failed, 2] > 0.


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
        rows = [inf._ao_codes(*inf._al_beats(x)[:2], design.NAMES) for x in waves]
    codes = {k: np.stack([row[k] for row in rows]) for k in design.NAMES}
    with threadpool_limits(1):
        result = audit._fold(0, np.arange(3), waves, dictionary, codes, old, supported, supported, stats)
    assert result["checked"] == 3 and result["direct"] == 2
    assert result["missing_both"] == result["missing"] == result["ac_missing"] == 1
    assert max(result["errors"].values()) < audit.TOL
    audit._check_distances(result, {"timing": result["energy"]["AO"]})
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
                             delta2=0. if a == "AO" else 60., prediction2=180., residual2=120.,
                             prediction_mv2=27., residual_mv2=6., max_energy_error=0.)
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
    assert s["energy"]["AOshift"]["R"]["delta2"] == 300.
    assert s["energy"]["AO"]["Q"]["prediction2"] == 900. and s["max_error"] == 0.


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("extra_fallback",),
    ("r_fallback",), ("fallback",), ("errors", "beta"), ("errors", "products"),
    ("errors", "registration"), ("errors", "equation"), ("energy", "AO", "Q", "eligible_beats"),
    ("energy", "AO", "Q", "prediction2"), ("energy", "AOsort", "R", "residual_mv2"),
    ("energy", "AO", "Q", "target"), ("energy", "AO", "R", "delta2"),
    ("energy", "AOshift", "Q", "actual"), ("energy", "AOsort", "R", "max_energy_error"),
    ("perturbations", "AOshift", "q_rms_distance"), ("perturbations", "AOsort", "mean_dot"),
])
def test_public_drift_rejected(report, path):
    changed = deepcopy(report)
    value = changed["folds"][0]
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
