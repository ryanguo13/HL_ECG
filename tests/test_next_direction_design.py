"""Synthetic AB mirror controls, CPU source, grouped dictionary and shard checks."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ab.features import _ab_reduce
from scripts.next_hl import direction_design as design


def _dictionary(seed):
    rng = np.random.default_rng(seed)
    return dict(pca_mean=rng.normal(0, .03, 91), pca_whitening=np.eye(91, 16),
                gmm_priors=rng.dirichlet(np.ones(24)), gmm_means=rng.normal(0, .3, (24, 16)),
                gmm_vars=rng.uniform(.2, 1.3, (24, 16)))


def _waves():
    t = np.arange(5000) % 427 - 110
    profile = np.exp(-.5*(t/4.)**2) - .41*np.exp(-.5*((t-16)/5.)**2)
    wave = np.linspace(.5, 1.4, 12)[:, None] * (profile - .18*np.exp(-.5*((t-136)/27.)**2))
    return np.stack((wave, np.roll(wave, 20, axis=1), np.zeros_like(wave))).astype(np.float32)


def test_mirror_signs_balanced_lags_and_exact_zero_division():
    r = np.zeros((5, 16, 4))
    r[:, :, 0] = np.arange(16)
    r[:, :, 1] = -r[:, :, 0]
    r[:, 8:, 2] = 2.
    r[:2, 8:, 2] = -3.
    r[:, :, 3] = 7.
    ab, alt, unsigned, mean, pool = _ab_reduce(r, design.CODES)
    np.testing.assert_array_equal(ab, [8., -8., 0., 0.])
    np.testing.assert_array_equal(alt, np.zeros(4))
    np.testing.assert_array_equal(unsigned, [8., 8., 2.4, 0.])
    np.testing.assert_array_equal(mean, ab)
    np.testing.assert_array_equal(pool, [7.5, -7.5, 0., 7.])
    r[0, 8:, 2] = 2.
    assert _ab_reduce(r, ("AB",))[0, 2] == pytest.approx(1./2.2)
    reverse = _ab_reduce(r[:, ::-1], design.CODES)
    np.testing.assert_allclose(reverse, _ab_reduce(r, design.CODES) * np.array([-1, -1, 1, -1, 1])[:, None])
    with pytest.raises(ValueError, match="Unexpected"):
        _ab_reduce(r, ("other",))


def _explicit(patches, d):
    # Direct diagonal densities, explicit mirror indexing and separate block norms.
    z = np.clip((patches - d["pca_mean"]) @ d["pca_whitening"], -12., 12.)
    var, prior = d["gmm_vars"], d["gmm_priors"]
    u2 = (z[:, None, :] - d["gmm_means"])**2 / var
    q = np.exp(-.5*(u2 + np.log(var)).sum(2))*prior
    q /= q.sum(1, keepdims=True)
    raw = np.column_stack((q, (q[:, :, None]*(u2-1)).reshape(len(q), -1)))
    pairs = np.stack([raw[16*j+15-i] - raw[16*j+i] for j in range(len(q)//16) for i in range(8)])
    signs = np.tile([-1, 1, 1, -1, 1, -1, -1, 1], len(q)//16)
    a, m, alt = abs(pairs).mean(0), pairs.mean(0), signs @ pairs / len(pairs)
    values = np.stack([m*abs(m)/a, alt*abs(alt)/a, a, m, raw.mean(0)])
    values /= np.sqrt(np.r_[prior, np.repeat(prior, 16)])
    values /= np.sqrt(abs(values) + 1./980)
    for block in (values[:, :24], values[:, 24:]):
        block /= np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)*np.sqrt(2.)
    return values


def test_all_cpu_sources_preserve_vraw_and_match_explicit_posterior():
    assert design.NAMES == ("AB", "ABalt", "ABabs", "ABmean", "ABpool", "ABq", "ABs", "ABoff")
    assert list(map(design.width, design.NAMES)) == [408]*5 + [24, 384, 0]
    with pytest.raises(ValueError, match="Unregistered"):
        design.source("ABfull")
    assert design.source("ABoff") == design.enrichment_design.source("Vraw")
    waves, d = _waves(), _dictionary(81)
    waves.flags.writeable = False
    expected = np.zeros((5, len(waves), 408))
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("ABoff"))) as mod:
        inf = mod.inference
        old, names = inf.features_batch(waves, d), inf.FEATURE_NAMES
        for i, wave in enumerate(waves[:2]):
            slots = inf._p_slots(inf._f3_anchors(wave.astype(float))[1])
            assert len(slots) >= 200
            ticks = [slots[start+j] for start in range(0, len(slots), 40) for j in range(16)]
            expected[:, i] = _explicit(inf.sample_descriptors(wave, inf.CENTERS)[ticks], d)
    assert np.linalg.norm(expected[0] - expected[1]) > .1
    for name, extra in design._arms(expected).items():
        matrix = np.column_stack((old[:, :2711], extra, old[:, 2711:]))
        coef = .001 * np.sin(np.arange(matrix.shape[1]*5).reshape(-1, 5))
        params = dict(d, coef=coef, bias=np.arange(5.)/10, slope=np.ones(5), offset=np.zeros(5))
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(name))) as mod:
            inf = mod.inference
            assert inf.FEATURE_NAMES[:2711]+inf.FEATURE_NAMES[2711+design.width(name):] == names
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
        assert not single[-1, 1895:-639].any()


def test_roundtrip_uses_only_five_codes_and_checks_drift(tmp_path, monkeypatch):
    obs = design.observe
    fold = np.array([2, 4, 1, 0, 3, 1], dtype=np.uint8)
    waves = np.repeat(_waves(), 2, axis=0)
    ds = {"0": _dictionary(1), "23": _dictionary(2)}
    monkeypatch.setattr(design, "CACHE", tmp_path / "ab")
    monkeypatch.setattr(design, "MANIFEST", design.CACHE / "manifest.json")
    monkeypatch.setattr(design.occupancy_design, "CACHE", tmp_path / "p")
    monkeypatch.setattr(obs, "PARTS", ((0,), (2, 3)))
    monkeypatch.setattr(obs, "index", lambda: (np.zeros((len(fold), 5)), fold))
    monkeypatch.setattr(obs, "raw_data", lambda: waves)
    monkeypatch.setattr(obs, "dictionaries", lambda: ds)
    monkeypatch.setattr(obs, "verify_raw", lambda: None)
    monkeypatch.setattr(design.nested, "verify_inputs", lambda: None)
    monkeypatch.setattr(design, "_inputs", lambda: {"registered": True})
    monkeypatch.setattr(design, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))
    mask = np.zeros((len(waves), 980), bool)
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AB"))) as mod:
        inf = mod.inference
        for row, wave in zip(mask, waves, strict=True):
            row[inf._p_slots(inf._f3_anchors(wave.astype(float))[1])] = True
        expected = {k: inf.features_batch(waves, d)[:, 2711:3119] for k, d in ds.items()}
        with pytest.raises(ValueError, match="windows differ"):
            design.encode(inf, waves, ds, np.zeros_like(mask))
    p = {}
    for key, ids in obs.chunks(fold):
        path = design.occupancy_design.CACHE / "support" / (key + ".npz")
        obs.save(path, rows=ids, mask=mask[ids])
        p[key] = {"support": obs.digest(path)}
    monkeypatch.setattr(design.p_shards, "_manifest", lambda fold: p)
    design.prepare()
    assert not np.array_equal(expected["0"], expected["23"])
    for held in obs.PARTS:
        matrices = design.load(held, fold)
        assert tuple(matrices) == design.NAMES
        np.testing.assert_array_equal(matrices["AB"], expected[obs.token(held)])
        for name, data in matrices.items():
            assert data.shape == (len(fold), design.width(name)) and not data[~mask.any(1)].any()
        assert np.shares_memory(matrices["AB"], matrices["ABq"])
        np.testing.assert_array_equal(np.column_stack((matrices["ABq"], matrices["ABs"])), matrices["AB"])
    ids, outer = design.read((0,), fold, outer_only=True)
    np.testing.assert_array_equal(ids, np.flatnonzero(fold == 0))
    np.testing.assert_array_equal(outer["AB"], expected["0"][ids])
    with pytest.raises(ValueError, match="Expected one"):
        design.read((2, 3), fold, outer_only=True)
    with pytest.raises(ValueError, match="already complete"):
        design.prepare()
    path = design.CACHE / "0" / "0-00.npz"
    with np.load(path, allow_pickle=False) as shard:
        assert shard["codes"].shape == (1, 5, 408)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        design.load((0,), fold)


def test_invalid_fallback_and_bad_norm_are_rejected():
    data = np.zeros((2, 5, 408))
    valid = np.array([True, False])
    data[1, 0, 0] = .1
    with pytest.raises(ValueError, match="fallback"):
        design._check(data, valid)
    data[1, 0, 0] = 0.
    data[0, 1, 24] = .75
    with pytest.raises(ValueError, match="normalization"):
        design._check(data, valid)
