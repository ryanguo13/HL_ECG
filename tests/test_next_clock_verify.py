"""Test independent AM replay, special-case sampling and public accounting."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import clock_design as design, clock_verify as audit
from test_next_cross_design import _dictionary, _waves


@pytest.fixture(scope="module")
def source():
    return _compile("inference.py", design.source("AM"))


@pytest.mark.parametrize("k", [0, 1, 4, 5, 6, 13])
def test_independent_replay_all_arms_and_diagnostics(k, source):
    rng = np.random.default_rng(833)
    q, r = rng.normal(0., .4, (k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    stats = np.full((3, 2, len(audit.STAT_NAMES)), np.nan)
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        observed = inf._am_codes(q, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(q, r, stats, inf)
        assert tuple(errors) == audit.IDENTITIES and max(errors.values()) < 1.e-12
        for name, width in audit.WIDTHS.items():
            assert expected[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-12)
        stats[1, 1, 7] += 1.e-4
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, stats, inf)


@pytest.mark.parametrize("drift", ["clock", "assignment", "sign", "short"])
def test_reject_reversed_or_misassigned_timing(drift, source):
    rng = np.random.default_rng(842)
    k = 4 if drift == "short" else 7
    q, r = rng.normal(size=(k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        broken = SimpleNamespace(**{name: getattr(inf, name) for name in (
            "_al_offsets", "_al_interpolate", "_am_position", "_am_products")})
        if drift == "clock":
            broken._al_offsets = lambda x: -inf._al_offsets(x)
        elif drift == "sign":
            broken._am_position = lambda x: (-inf._am_position(x)[0], 0)
        elif drift == "assignment":
            broken._am_products = lambda x, y: inf._am_products(x, y)[[1, 0, 2]]
        else:
            broken._am_products = lambda x, y: np.ones((3, 336))
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, inf=broken)


def test_independent_energy_cutoff_and_shared_fallback():
    x = np.zeros((5, 6, 12))
    x[:, 1:, 0] = 1.e-6
    x[1:, -1, 1] = 2.e-6
    d, low, residual = audit._positions(x)
    assert low == 1 and residual < 1.e-15
    assert d[0] < 0 < d[1] and not d[2:].any()
    h = np.zeros((16, 12))
    h[0, 0] = 1.
    codes, stats = audit._block(h, d, low, 5)
    assert not codes.any() and stats[:, 1].all()
    assert stats[0, 3] > 0 and stats[1, 3] == 0
    h[2, 6] = 2.
    codes, stats = audit._block(h, d, low, 5)
    assert not stats[:, 1].any()
    np.testing.assert_allclose(codes[0], -codes[2], rtol=0., atol=1.e-15)
    np.testing.assert_allclose(stats[:, 6], stats[0, 4]*np.array([0., 2., 4.]), atol=1.e-15)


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
        rows = [inf._am_codes(*inf._al_beats(x)[:2], design.NAMES) for x in waves]
    codes = {k: np.stack([row[k] for row in rows]) for k in design.NAMES}
    with threadpool_limits(1):
        result = audit._fold(0, np.arange(3), waves, dictionary, codes, old, supported, supported, stats)
    assert result["checked"] == 3 and result["direct"] == 2
    assert result["missing_both"] == result["missing"] == result["ac_missing"] == 1
    assert max(result["errors"].values()) < audit.TOL
    audit._check_distances(result, result)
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
        timing = {s: dict(beats=30008, eligible_beats=30000, low=7, position2=4.) for s in audit.SIDES}
        energy = {a: {s: dict(beats=30008, target=300., actual=300., delta2=0. if a == "AM" else 60.,
                             max_energy_error=0.) for s in audit.SIDES} for a in audit.ADJUSTED}
        count = fixed["support"]
        dist = {a: dict(mean_dot=540./count, changed=3000, q_changed=2500, r_changed=2200,
                        rms_distance=np.sqrt(120./count), q_rms_distance=np.sqrt(60./count),
                        r_rms_distance=np.sqrt(60./count)) for a in audit.CONTROLS}
        rows.append(dict(**fixed, checked=size+2, extra_fallback=2, q_fallback=2, r_fallback=2, fallback=3,
                         errors=dict.fromkeys(audit.CHECKS, 0.), timing=timing, energy=energy, perturbations=dist))
    monkeypatch.setattr(audit, "_read", lambda key: {"folds": prior} if key == "warp_verify" else None)
    return dict(split="fit", widths=dict(audit.WIDTHS), folds=rows, summary=audit._summary(rows))


def test_public_coverage_and_aggregate_energy(report):
    audit.check_public(report)
    s = report["summary"]
    assert s["direct"] == 160 and s["ac_missing"] == 26 and s["extra_fallback"] == 10
    assert s["checked"] == 160+26+15+20-15+10
    assert s["energy"]["AMturn"]["R"]["delta2"] == 300.
    assert s["timing"]["Q"]["low"] == 35 and s["max_error"] == 0.


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("extra_fallback",),
    ("r_fallback",), ("fallback",), ("errors", "position"), ("errors", "products"),
    ("errors", "registration"), ("timing", "Q", "eligible_beats"), ("timing", "R", "low"),
    ("timing", "Q", "position2"), ("energy", "AM", "Q", "target"), ("energy", "AM", "R", "delta2"),
    ("energy", "AMturn", "Q", "actual"), ("energy", "AMabs", "R", "max_energy_error"),
    ("perturbations", "AMturn", "q_rms_distance"), ("perturbations", "AMabs", "mean_dot"),
])
def test_public_drift_rejected(report, path):
    changed = deepcopy(report)
    value = changed["folds"][0]
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
