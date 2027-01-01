"""Synthetic controls for the AC cross moments, packed shards and CPU deployment."""

from contextlib import nullcontext
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ac.features import _ac_blocks, _ac_moments
from scripts.next_hl import cross_design as design


def _dictionary(seed):
    rng = np.random.default_rng(seed)
    return dict(pca_mean=rng.normal(0, .05, 91), pca_whitening=np.eye(91, 16),
                gmm_priors=rng.dirichlet(np.ones(24)), gmm_means=rng.normal(0, .3, (24, 16)),
                gmm_vars=rng.uniform(.2, 1.3, (24, 16)))


def _waves():
    t = np.arange(5000) % 453 - 135
    profile = np.exp(-.5*(t/4.)**2) - .41*np.exp(-.5*((t-16)/5.)**2)
    wave = np.linspace(.5, 1.4, 12)[:, None] * (profile - .21*np.exp(-.5*((t-122)/28.)**2))
    return np.stack((wave, np.roll(wave, 19, axis=1), np.zeros_like(wave))).astype(np.float32)


def _explicit(u, q):
    """Direct products without packed arrays or Gram matrix extraction."""
    diagonal = (q[:, :, None] * (u**2 - 1)).mean(0)
    left, right = zip(*(ij for a in range(0, 16, 4) for ij in combinations(range(a, a+4), 2)), strict=True)
    np.testing.assert_array_equal(np.bincount(left + right), np.full(16, 3))
    v = np.sqrt(q[:, :, None]) * u
    x, y = v[:, :, left], v[:, :, right]
    shifted = np.roll(y.reshape(-1, 16, 24, 24), 8, axis=1).reshape(y.shape)
    cross = np.stack(((x*y).mean(0), (x*shifted).mean(0), abs(x*y).mean(0),
                      np.sqrt((x*x).mean(0)*(y*y).mean(0))))
    return diagonal, cross


@pytest.mark.parametrize("beats", [5, 11, 24])
def test_moments_against_explicit_products_and_zero_support(beats):
    rng = np.random.default_rng(46)
    q = rng.dirichlet(np.ones(24), 16*beats)
    q[:, 0] += q[:, -1]
    q[:, -1] = 0
    u = rng.normal(size=(len(q), 24, 16))
    d, c = _ac_moments(u, q)
    for actual, expected in zip((d, c), _explicit(u, q), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    assert not c[:, -1].any() and not d[-1].any()
    assert np.all(abs(c[0]) <= c[2] + 1e-14) and np.all(c[2] <= c[3] + 1e-14)
    assert np.all(abs(c[1]) <= c[3] + 1e-14)


def test_opposite_signs_change_cross_but_not_diagonal_or_magnitudes():
    q = np.zeros((80, 24))
    q[:, 0] = 1.
    u = np.zeros((80, 24, 16))
    u[:, 0, :2] = np.tile(np.repeat([1., -1.], 8), 5)[:, None]
    d, c = _ac_moments(u, q)
    u[:, :, 1] *= -1.
    flipped, other = _ac_moments(u, q)
    np.testing.assert_array_equal(d, flipped)
    np.testing.assert_array_equal(c[:, 0, 0], [1, -1, 1, 1])
    np.testing.assert_array_equal(other[:, 0, 0], [-1, 1, 1, 1])
    assert not c[:, :, 1:].any()
    for size in (0, 64, 81, 400):
        with pytest.raises(ValueError, match="beat windows"):
            _ac_moments(np.zeros((size, 24, 16)), np.zeros((size, 24)))


def _reference(patches, d):
    prior, var = d["gmm_priors"], d["gmm_vars"]
    z = np.clip((patches - d["pca_mean"]) @ d["pca_whitening"], -12., 12.)
    u = (z[:, None, :] - d["gmm_means"]) / np.sqrt(var)
    q = np.exp(-.5*(u*u + np.log(var)).sum(2)) * prior
    q /= q.sum(1, keepdims=True)
    diagonal, cross = _explicit(u, q)

    def code(raw):
        x = (raw / np.sqrt(prior[:, None])).ravel()
        x /= np.sqrt(abs(x) + 1/980)
        return x / (np.sqrt(2.) * max(1e-12, np.linalg.norm(x)))

    return np.concatenate([code(v) for v in (diagonal, *cross)])


def test_all_cpu_sources_and_exact_deletions():
    assert design.NAMES == ("AC", "ACshift", "ACabs", "ACrms", "ACraw", "ACdiag", "ACcross", "ACoff")
    assert list(map(design.width, design.NAMES)) == [960]*5 + [384, 576, 0]
    assert design.source("ACoff") == design.enrichment_design.source("Vraw")
    waves, d = _waves(), _dictionary(81)
    waves.flags.writeable = False
    codes = np.zeros((3, 2688))
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("ACoff"))) as mod:
        inf = mod.inference
        old, names = inf.features_batch(waves, d), inf.FEATURE_NAMES
        for i, wave in enumerate(waves[:2]):
            slots = inf._p_slots(inf._f3_anchors(wave.astype(float))[1])
            assert len(slots) >= 200
            select = [slots[start+j] for start in range(0, len(slots), 40) for j in range(16)]
            codes[i] = _reference(inf.sample_descriptors(wave, inf.CENTERS)[select], d)
    expected = design._arms(codes)
    raw = codes[:, :384].reshape(-1, 24, 16)
    centered = (raw - raw.mean(2, keepdims=True)).reshape(len(waves), -1)
    for i, name in enumerate(design.NAMES[:4]):
        np.testing.assert_array_equal(expected[name][:, :384], centered)
        np.testing.assert_array_equal(expected[name][:, 384:], codes[:, 384 + 576*i:960 + 576*i])
    np.testing.assert_array_equal(expected["ACraw"], codes[:, :960])
    np.testing.assert_array_equal(expected["ACdiag"], centered)
    np.testing.assert_array_equal(expected["ACcross"], codes[:, 384:960])
    assert np.linalg.norm(centered[0]) < np.linalg.norm(raw[0])
    for name, extra in expected.items():
        matrix = np.column_stack((old[:, :2711], extra, old[:, 2711:]))
        coef = .001 * np.sin(np.arange(matrix.shape[1]*5).reshape(-1, 5))
        params = dict(d, coef=coef, bias=np.arange(5.)/10, slope=np.ones(5), offset=np.zeros(5))
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(name))) as mod:
            inf = mod.inference
            assert inf.FEATURE_NAMES[:2711]+inf.FEATURE_NAMES[2711+design.width(name):] == names
            assert len(set(inf.FEATURE_NAMES)) == matrix.shape[1]
            model = inf.Predictor(params)
            batch = inf.features_batch(waves, d)
            single, scores = map(np.stack, zip(*(model.observe(x)[:2] for x in waves), strict=True))
            forward = np.stack([model.predict_proba(x) for x in waves])
            reverse = np.stack([model.predict_proba(x) for x in waves[::-1]])
        np.testing.assert_array_equal(forward, reverse[::-1])
        np.testing.assert_allclose(single, matrix, atol=2e-10, rtol=0)
        np.testing.assert_allclose(batch, matrix, atol=2e-10, rtol=0)
        np.testing.assert_allclose(scores, matrix @ coef + params["bias"], atol=2e-10, rtol=0)
        assert not single[-1, 1895:-639].any()


def test_packed_shards_verify_masks_order_and_training_partitions(tmp_path, monkeypatch):
    obs = design.observe
    fold = np.array([2, 4, 1, 0, 3, 1], dtype=np.uint8)
    waves = np.repeat(_waves(), 2, axis=0)
    ds = {"0": _dictionary(1), "23": _dictionary(2)}
    monkeypatch.setattr(design, "CACHE", tmp_path / "ac")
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
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AC"))) as mod:
        inf = mod.inference
        for row, wave in zip(mask, waves, strict=True):
            row[inf._p_slots(inf._f3_anchors(wave.astype(float))[1])] = True
        expected = {k: inf.features_batch(waves, d)[:, 2711:3671] for k, d in ds.items()}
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
        np.testing.assert_array_equal(matrices["AC"], expected[obs.token(held)])
        for name, data in matrices.items():
            assert data.shape == (len(fold), design.width(name)) and not data[~mask.any(1)].any()
        np.testing.assert_array_equal(np.column_stack((matrices["ACdiag"], matrices["ACcross"])), matrices["AC"])
    ids, outer = design.read((0,), fold, outer_only=True)
    np.testing.assert_array_equal(ids, np.flatnonzero(fold == 0))
    np.testing.assert_array_equal(outer["AC"], expected["0"][ids])
    with pytest.raises(ValueError, match="Expected one"):
        design.read((2, 3), fold, outer_only=True)
    with pytest.raises(ValueError, match="already complete"):
        design.prepare()
    with pytest.raises(ValueError, match="training rows"):
        design.read((0,), np.roll(fold, 1))
    path = design.CACHE / "0" / "0-00.npz"
    with np.load(path, allow_pickle=False) as shard:
        assert shard["codes"].shape == (1, 2688)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        design.load((0,), fold)


def test_reject_unregistered_names_and_malformed_observations():
    data = np.zeros((2, 2688))
    valid = np.array([True, False])
    with pytest.raises(ValueError, match="Unregistered"):
        design.source("ACfull")
    with pytest.raises(ValueError, match="Unexpected"):
        _ac_blocks(data, ("ACfull",))
    for row, col, value, reason in ((1, 0, .1, "fallback"), (0, 0, .75, "normalization"),
                                    (0, 384, .75, "normalization"), (0, 1536, -.1, "Negative"),
                                    (0, -1, -.1, "Negative"), (0, 384, np.nan, "fallback")):
        change = data.copy()
        change[row, col] = value
        with pytest.raises(ValueError, match=reason):
            design._check(change, valid)
