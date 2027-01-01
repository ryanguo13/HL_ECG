"""Synthetic checks of AH's waveform contract, order controls, and energy floors."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ag.features import _ag_codes
from policies.candidates.next_ah.features import _ah_center, _ah_codes, _ah_match, _ah_moment
from scripts.next_hl import lag_design as design
from test_next_cross_design import _dictionary, _waves


@pytest.mark.parametrize("n", [12, 16])
def test_non_cyclic_edges_preserve_total_endpoint_weights(n):
    x = np.sin(np.arange(n*12).reshape(n, 12)**2*.119)
    mu = x.mean(0)
    z = x-mu
    # Construct the transition weights independently as a directed path with half loops.
    a = np.eye(n, k=1)
    a[0, 0] = a[-1, -1] = .5
    np.testing.assert_equal(a.sum(0)+a.sum(1), 2*np.ones(n))
    pi = [0, *[1+((3*j+1) % (n-2)) for j in range(n-2)], n-1]
    assert sorted(pi) == list(range(n)) and np.min(abs(np.diff(pi))) > 1
    for order, jump in ((np.arange(n), False), (pi, True)):
        expected = np.outer(mu, mu)+(z[order].T @ a @ z[order])/n
        actual = _ah_moment(x[None], jump)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-15)
        assert np.linalg.norm(actual-actual.T) > .1
        step = np.diff(z[order], axis=0)
        np.testing.assert_allclose((actual+actual.T)/2, x.T @ x/n-step.T @ step/(2*n), atol=1e-15)
        np.testing.assert_allclose(_ah_moment(x[order][None, ::-1])[0], actual.T, atol=1e-15)


def test_energy_floor_cap_zero_and_equalities():
    v = np.array([0., .1, 1e-14, 2., 1., 0.])[:, None, None]
    w = np.array([0., 2., 1e-12, 1., 12., 1.])[:, None, None]
    stat = np.zeros(len(design.STATS))
    out = _ah_match(v, w, stat)
    np.testing.assert_allclose(out.ravel(), [0., 1.2, 1e-14, 1., 12., 0.], rtol=1e-15)
    assert stat[:3].tolist() == [6, 2, 2]
    assert stat[4] == 5 and stat[9] == 12
    assert stat[8] == 0 and stat[-1] < 1e-14


@pytest.mark.parametrize("beats", [1, 2, 7])
def test_ahsame_ag_identity_and_forward_deletions(beats):
    rng = np.random.default_rng(102)
    x = rng.normal(size=(beats, 16, 12))
    u = x/np.sqrt(.03+np.sum(x*x, axis=2, keepdims=True))
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    stat = np.zeros((3, 2, len(design.STATS)))
    data = _ah_codes(u, r, design.NAMES, stat)
    design._check_stats(stat[None], np.ones(1, dtype=bool))
    assert np.array_equal(data["AHsame"], _ag_codes(u, r, ("AG",))["AG"])
    assert np.array_equal(data["AH"], np.r_[data["AHq"], data["AHr"]])
    for k in design.NAMES:
        assert data[k].shape == (design.width(k),)
        np.testing.assert_array_equal(_ah_codes(u, r, (k,))[k], data[k])
    for k in design.CODES[1:]:
        assert np.linalg.norm(data["AH"]-data[k]) > .01
    assert not _ah_center(np.full_like(u, .4)).any()
    for code in _ah_codes(u[:0], r[:0], design.NAMES).values():
        assert not code.any()
    with pytest.raises(ValueError):
        _ah_codes(u, r[:, :-1], design.CODES)
    with pytest.raises(ValueError):
        _ah_codes(u, r, ("unknown",))


def test_all_cpu_sources_share_original_ac_and_irel():
    assert design.NAMES == ("AH", "AHrev", "AHjump", "AHsame", "AHq", "AHr", "AHoff")
    assert [design.width(k) for k in design.NAMES] == [336]*4+[192, 144, 0]
    assert design.source("AHoff") == design.cross_design.source("AC")
    waves, dictionary = _waves(), _dictionary(44)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AHoff"))) as mod:
        old = mod.inference.features_batch(waves, dictionary)
        names = mod.inference.FEATURE_NAMES
    assert old.shape == (3, 4310)
    for k in design.NAMES[:-1]:
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(k))) as mod:
            inf = mod.inference
            codes, valid = design.encode(inf, waves, old[:, -639:])
            out = inf.features_batch(waves, dictionary)
            assert out.shape == (len(waves), 4310+design.width(k))
            assert inf.FEATURE_NAMES[:3671]+inf.FEATURE_NAMES[-639:] == names
            np.testing.assert_array_equal(np.column_stack((out[:, :3671], out[:, -639:])), old)
            np.testing.assert_array_equal(valid, [True, True, False])
            group = dict(zip(design.CODES, codes.transpose(1, 0, 2), strict=True))
            group.update(AHq=group["AH"][:, :192], AHr=group["AH"][:, 192:])
            np.testing.assert_array_equal(group[k], out[:, 3671:-639])
            np.testing.assert_array_equal(inf.features(waves[0], dictionary), out[0])
            with pytest.raises(ValueError, match="prefix changed"):
                bad = old[:, -639:].copy()
                bad[0, 0] += .1
                design.encode(inf, waves, bad)
            with pytest.raises(ValueError, match="suffix changed"):
                design.encode(inf, waves, old[:, -288:] + .1)


@pytest.mark.parametrize("drift", ["digest", "order", "stats", "same", "support"])
def test_ah_shard_digest_layout_and_energies(tmp_path, monkeypatch, drift):
    monkeypatch.setattr(design, "CACHE", tmp_path)
    monkeypatch.setattr(design, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(design, "_inputs", lambda: {})
    monkeypatch.setattr(design.p_shards, "_manifest", lambda f: {"sample": 1})
    monkeypatch.setattr(design.cross_design, "_training", lambda f: {"0": "a"})
    monkeypatch.setattr(design.observe, "chunks", lambda f: [("sample", np.arange(3))])
    fold = np.array([0, 0, 0])
    path = tmp_path / "sample.npz"
    valid = np.array([True, True, False])

    def save(changed):
        values = np.zeros((3, 4, 336))
        values[0, 0, 191:193] = [.1, .2]
        if changed == "same":
            values[2, 3, 0] = .1
        stats = np.zeros((3, 3, 2, len(design.STATS)))
        stats[:2, :, :, 0] = 2
        if changed == "stats":
            stats[0, 1, 0, 9] = 13
        rows = np.arange(3)[::-1] if changed == "order" else np.arange(3)
        observed = valid.astype(np.int64) if changed == "support" else valid
        np.savez(path, rows=rows, valid=observed, codes=values, stats=stats)
        lock = dict(inputs={}, hashes={"sample": "bad" if changed == "digest" else design.observe.digest(path)},
                    training={"0": "a"})
        design.MANIFEST.write_text(json.dumps(lock), encoding="utf-8")

    save(None)
    arrays = design.load((0,), fold)
    assert tuple(arrays) == design.NAMES
    assert arrays["AHq"][0, -1] == .1 and arrays["AHr"][0, 0] == .2
    np.testing.assert_array_equal(design.support(fold), valid)
    assert design.diagnostics(fold)[0, 0, 0, 0] == 2
    save(drift)
    with pytest.raises(ValueError):
        design.load((0,), fold)
