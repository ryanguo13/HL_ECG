"""Test independent AN replay, special-case sampling and public accounting."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import transport_design as design, transport_verify as audit
from test_next_cross_design import _dictionary, _waves


@pytest.fixture(scope="module")
def source():
    return _compile("inference.py", design.source("AN"))


@pytest.mark.parametrize("k", [0, 1, 4, 5, 6, 13])
def test_independent_replay_all_arms_and_diagnostics(k, source):
    rng = np.random.default_rng(833)
    q, r = rng.normal(0., .4, (k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    stats = np.full((3, 2, len(audit.STAT_NAMES)), np.nan)
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        observed = inf._an_codes(q, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(q, r, stats, inf)
        assert tuple(errors) == audit.IDENTITIES and max(errors.values()) < 1.e-12
        for name, width in audit.WIDTHS.items():
            assert expected[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-12)
        stats[1, 1, 7] += 1.e-4
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, stats, inf)


@pytest.mark.parametrize("drift", ["alignment", "assignment", "edges", "center", "short"])
def test_reject_reversed_alignment_or_wrong_graph(drift, source):
    rng = np.random.default_rng(842)
    k = 4 if drift == "short" else 7
    q, r = rng.normal(size=(k, 16, 12)), rng.normal(0., .1, (k, 12, 12))
    with threadpool_limits(1), _modules(source) as mod:
        inf = mod.inference
        broken = SimpleNamespace(**{name: getattr(inf, name) for name in (
            "_al_offsets", "_al_interpolate", "_an_graphs", "_an_products")})
        if drift == "alignment":
            broken._al_offsets = lambda x: -inf._al_offsets(x)
        elif drift in ("edges", "center"):
            def change(x):
                observed = inf._an_graphs(x)
                if drift == "edges":
                    observed[0][1, 1, 2] += .01
                else:
                    observed[2][0] += .01
                return observed
            broken._an_graphs = change
        elif drift == "assignment":
            broken._an_products = lambda x, y: inf._an_products(x, y)[[1, 0, 2]]
        else:
            broken._an_products = lambda x, y: np.ones((3, 336))
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, inf=broken)


def test_preserve_energy_and_center_but_remove_split_turn_from_flat_graph(source):
    # Leads 0 and 1 have equal energy. Only lead 1 has two separated transitions.
    x = np.zeros((5, 6, 12))
    x[:2, 3:, 0] = 1.
    x[0, 1:, 1] = 1.
    x[1, 5:, 1] = 1.
    with _modules(source) as mod:
        inf = mod.inference
        graphs, e, c, p, flat, a = inf._an_graphs(x)
        np.testing.assert_array_equal(e[:2], [2., 2.])
        np.testing.assert_array_equal(c[:2], [.5, .5])
        np.testing.assert_array_equal(flat[0], flat[1])
        np.testing.assert_array_equal(p[1], flat[1])
        assert graphs[0, 0, 1] == a[0]*a[1]/2
        assert graphs[1, 6, 7] == graphs[0, 0, 1]
        assert not graphs[2].any() and not graphs[0, 2:].any()
        # Flat has no edges. It alone forces all three outputs to zero.
        h = np.zeros((5, 16, 12))
        h[:, 0, [0, 6]] = 1.
        s = np.empty((3, len(audit.STAT_NAMES)))
        assert not inf._an_block(h, x, s).any()
        assert s[:, 1].all() and s[0, 3] > 0 and s[1, 3] > 0 and s[2, 3] == 0.


@pytest.mark.parametrize("m", [5, 7])
def test_energy_cutoff_both_levels_and_turn_only_failure(source, m):
    x = np.zeros((5, m+1, 12))
    x[0, 1:, 0] = 1.e-6
    with _modules(source) as mod:
        inf = mod.inference
        assert not inf._an_graphs(x)[0].any()
        x[0, 1:, 1], x[0, -1, 2] = .5, 1.
        actual, expected = inf._an_graphs(x), audit._graphs(x)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=0., atol=1.e-15)
        graphs, e, c, p, flat, trust = actual
        assert e[0] == 1.e-12 and c[0] == trust[0] == 0.
        assert not p[0].any() and not flat[0].any()
        assert graphs[0, 1, 2] == graphs[2, 1, 2] > 0.
        h = np.zeros((5, 12, 12))
        h[:, 0, 1] = 1.
        s = np.empty((3, len(audit.STAT_NAMES)))
        assert not inf._an_block(h, x, s).any()
        assert s[:, 1].all() and s[0, 3] > 0 and s[2, 3] > 0 and s[1, 3] == 0.
        h[:, 1, 7] = 1.
        codes = inf._an_block(h, x, s)
        assert not s[:, 1].any()
        np.testing.assert_allclose(codes[0], codes[2], rtol=0., atol=1.e-15)
        np.testing.assert_allclose(s[:, 6], s[0, 4]*np.array([0., 2., 0.]), atol=1.e-15)
        np.testing.assert_allclose(codes.reshape(3, -1, 12).sum(2), 0., atol=1.e-15)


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
        rows = [inf._an_codes(*inf._al_beats(x)[:2], design.NAMES) for x in waves]
    codes = {k: np.stack([row[k] for row in rows]) for k in design.NAMES}
    with threadpool_limits(1):
        result = audit._fold(0, np.arange(3), waves, dictionary, codes, old, supported, supported, stats)
    assert result["checked"] == 3 and result["direct"] == 2
    assert result["missing_both"] == result["missing"] == result["ac_missing"] == 1
    assert max(result["errors"].values()) < audit.TOL
    audit._check_distances(result, {"timing": result["graphs"]})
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
        graphs = {s: dict(beats=30008, eligible_beats=30000, low=1, weak=14,
                          energy=100., weight=20., flat_weight=10.) for s in audit.SIDES}
        energy = {a: {s: dict(beats=30008, target=300., actual=300., delta2=0. if a == "AN" else 60.,
                             max_energy_error=0.) for s in audit.SIDES} for a in audit.ADJUSTED}
        count = fixed["support"]
        dist = {a: dict(mean_dot=540./count, changed=3000, q_changed=2500, r_changed=2200,
                        rms_distance=np.sqrt(120./count), q_rms_distance=np.sqrt(60./count),
                        r_rms_distance=np.sqrt(60./count)) for a in audit.CONTROLS}
        rows.append(dict(**fixed, checked=size+2, extra_fallback=2, q_fallback=2, r_fallback=2, fallback=3,
                         errors=dict.fromkeys(audit.CHECKS, 0.), graphs=graphs, energy=energy, perturbations=dist))
    monkeypatch.setattr(audit, "_read", lambda key: {"folds": prior} if key == "warp_verify" else None)
    return dict(split="fit", widths=dict(audit.WIDTHS), folds=rows, summary=audit._summary(rows))


def test_public_coverage_and_aggregate_energy(report):
    audit.check_public(report)
    s = report["summary"]
    assert s["direct"] == 160 and s["ac_missing"] == 26 and s["extra_fallback"] == 10
    assert s["checked"] == 160+26+15+20-15+10
    assert s["energy"]["ANturn"]["R"]["delta2"] == 300.
    assert s["graphs"]["Q"]["low"] == 5 and s["max_error"] == 0.


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("extra_fallback",),
    ("r_fallback",), ("fallback",), ("errors", "centroid"), ("errors", "products"),
    ("errors", "registration"), ("graphs", "Q", "eligible_beats"), ("graphs", "R", "low"),
    ("graphs", "Q", "flat_weight"), ("graphs", "R", "weight"), ("graphs", "Q", "weak"), ("energy", "AN", "Q", "target"), ("energy", "AN", "R", "delta2"),
    ("energy", "ANturn", "Q", "actual"), ("energy", "ANflat", "R", "max_energy_error"),
    ("perturbations", "ANturn", "q_rms_distance"), ("perturbations", "ANflat", "mean_dot"),
])
def test_public_drift_rejected(report, path):
    changed = deepcopy(report)
    value = changed["folds"][0]
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
