"""Synthetic checks of O's local moments, seven CPU programs and private shards."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.T.builder import sources
from policies.candidates.next_o import features as features
from scripts.next_hl import coherence_design as design, fisher_repeat


PAIRS = ((1, 0), (2, 0), (1, 20))


def _dictionary(seed):
    rng = np.random.default_rng(seed)
    return dict(pca_mean=rng.normal(0., .06, 91), pca_whitening=np.eye(91, 16),
                gmm_priors=rng.dirichlet(np.ones(24)), gmm_means=rng.normal(0., .25, (24, 16)),
                gmm_vars=rng.uniform(.15, 1.2, (24, 16)))


def _waves():
    t = np.arange(5000) % 500 - 180
    gain = np.linspace(.45, 1.4, 12)[:, None]
    qrs = np.exp(-.5 * (t / 5.)**2) - .35 * np.exp(-.5 * ((t - 15) / 4.)**2)
    repol = np.exp(-.5 * ((t - 112) / 24.)**2)
    scale = np.repeat([.8, 1.1, .9, 1., .7, 1.2, 1.05, .85, 1.1, .95], 500)
    wave = gain * qrs * scale - .26 * gain[::-1] * repol
    return np.stack((wave, np.roll(wave, 13, axis=1), np.zeros_like(wave))).astype(np.float32)


def _naive(z, q, mu, var):
    """Explicit sample-by-sample indexing, independent of the matrix expansion."""
    a = (np.sqrt(q[:, :, None]) * (z[:, None, :] - mu) / np.sqrt(var)).reshape(-1, 40, 24, 16)
    out = [(a**2).mean(axis=(0, 1))]
    for step, lag in PAIRS:
        other = np.array([[a[(i + step) % len(a), (t + lag) % 40]
                           for t in range(40)] for i in range(len(a))])
        out.extend(((a * other).mean(axis=(0, 1)), ((a - other)**2).mean(axis=(0, 1)) / 2))
    return np.stack(out)


def _power(raw, priors):
    scaled = (raw / np.sqrt(priors[:, None])).ravel()
    code = np.sign(scaled) * np.sqrt(abs(scaled))
    return code / max(np.linalg.norm(code), 1e-12)


def test_windows_match_locked_grid_rounding_boundaries_and_next_start():
    for anchors in (None, np.array([], dtype=int), np.array([89, 91, 289, 4790, 4795])):
        np.testing.assert_array_equal(features._o_windows(anchors), fisher_repeat.windows(anchors))
    starts = np.array([-1, 0, 40, 79, 119, 900, 940])
    anchors = 90 + 5 * starts + np.array([2, -2, 2, -1, 0, 2, 1])
    expected = np.array([0, 79, 119, 900, 940])[:, None] + np.arange(40)
    np.testing.assert_array_equal(features._o_windows(anchors), expected)
    assert features._o_windows(np.array([4793])).shape == (0, 40)


@pytest.mark.parametrize("beats", [4, 5, 8])
def test_energy_decomposition_pairing_marginals_and_minimum(beats):
    rng = np.random.default_rng(beats)
    d = _dictionary(beats)
    z = rng.normal(size=(40 * beats, 16))
    q = rng.dirichlet(np.ones(24), size=len(z))
    args = z, q, d["gmm_means"], d["gmm_vars"]
    raw = features._o_moments(*args, PAIRS)
    assert raw.shape == (7, 24, 16) and raw.dtype == np.float64
    if beats < 5:
        assert not raw.any()
        return
    np.testing.assert_allclose(raw, _naive(*args), rtol=1e-12, atol=1e-14)
    assert np.any(raw[1] < 0) and np.all(raw[2::2] >= 0)
    for i in (1, 3, 5):
        np.testing.assert_allclose(raw[i] + raw[i+1], raw[0], atol=1e-14, rtol=1e-13)
    assert not np.allclose(raw[1], raw[3]) and not np.allclose(raw[1], raw[5])
    for indices in ((1, 2), (3, 4), (5, 6), (1,), (2,), (0,)):
        selected = raw[list(indices)]
        code = features._o_normalize(selected, d["gmm_priors"])
        np.testing.assert_allclose(code, _power(selected, d["gmm_priors"]), atol=1e-15)
        assert np.linalg.norm(code) == pytest.approx(1.)


def test_direct_square_retains_tiny_differences_without_spurious_power():
    rng = np.random.default_rng(1)
    d = _dictionary(14)
    z = np.tile(rng.normal(size=(40, 16)), (6, 1))
    q = np.tile(rng.dirichlet(np.ones(24), size=40), (6, 1))
    args = z, q, d["gmm_means"], d["gmm_vars"]
    raw = features._o_moments(*args, PAIRS)
    assert not raw[2].any() and not raw[4].any() and raw[6].any()
    assert not features._o_normalize(raw[2:3], d["gmm_priors"]).any()
    z[40:80] += 1e-11
    got = features._o_moments(*args, PAIRS)
    ref = _naive(*args)
    assert 0 < got[2].max() < 1e-19
    np.testing.assert_allclose(got[2], ref[2], rtol=1e-13, atol=1e-36)
    np.testing.assert_allclose(features._o_normalize(got[2:3], d["gmm_priors"]),
                               _power(ref[2:3], d["gmm_priors"]), atol=1e-14)


def test_all_sources_match_independent_selected_windows_and_single_scores(monkeypatch):
    monkeypatch.setattr(design.blocks, "t_sources", sources)
    assert design.NAMES == ("O", "Oskip", "Oshift", "Ocommon", "Odiff", "Oenergy", "Ozero")
    assert [design.width(n) for n in design.NAMES] == [768, 768, 768, 384, 384, 384, 0]
    for call in (design.width, design.source):
        with pytest.raises(ValueError, match="Unregistered"):
            call("Oother")
    x, d = _waves(), _dictionary(7)
    x.flags.writeable = False
    old = design.blocks.inference("Irel")
    assert design.source("Ozero") == old
    with threadpool_limits(1), _modules(_compile("inference.py", old)) as mod:
        inf = mod.inference
        base, names = inf.features_batch(x, d), inf.FEATURE_NAMES
        expected = np.zeros((len(x), 7, 24, 16))
        for i, wave in enumerate(x[:2]):
            slots = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
            assert len(slots) >= 5
            desc = inf.sample_descriptors(wave, inf.CENTERS[slots.ravel()])
            z = inf.whiten(desc, d["pca_mean"], d["pca_whitening"])
            q = inf.posterior(z, d["gmm_priors"], d["gmm_means"], d["gmm_vars"])
            expected[i] = _naive(z, q, d["gmm_means"], d["gmm_vars"])
    for name, indices in zip(design.NAMES, ([1, 2], [3, 4], [5, 6], [1], [2], [0], []), strict=True):
        extra = np.stack([_power(row[indices], d["gmm_priors"]) for row in expected])
        matrix = np.column_stack((base[:, :1895], extra, base[:, 1895:]))
        coef = .002 * np.cos(np.arange(matrix.shape[1] * 5).reshape(-1, 5))
        params = dict(d, coef=coef, bias=np.arange(5.) / 10., slope=np.ones(5), offset=np.zeros(5))
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(name))) as mod:
            inf = mod.inference
            assert inf.FEATURE_NAMES[:1895] + inf.FEATURE_NAMES[1895 + design.width(name):] == names
            assert len(set(inf.FEATURE_NAMES)) == matrix.shape[1]
            actual = inf.features_batch(x, d)
            model = inf.Predictor(params)
            single = [model.observe(row) for row in x]
            forward = np.stack([model.predict_proba(row) for row in x])
            reverse = np.stack([model.predict_proba(row) for row in x[::-1]])
        np.testing.assert_array_equal(forward, reverse[::-1])
        np.testing.assert_allclose(actual, matrix, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.stack([a[0] for a in single]), matrix, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.stack([a[1] for a in single]), matrix @ coef + params["bias"], atol=1e-11)
        assert not actual[-1, 1895:1895+design.width(name)].any()


def test_shards_use_local_dictionary_restore_rows_and_reject_drift(tmp_path, monkeypatch):
    obs = design.observe
    fold = np.array([2, 4, 1, 0, 3, 1], dtype=np.uint8)
    ds = {"0": _dictionary(1), "23": _dictionary(2)}
    waves = np.repeat(_waves(), 2, axis=0)
    raw = tmp_path / "fit.npy"
    np.save(raw, waves)
    stamp = obs.digest(raw)
    (tmp_path / "raw.sha256").write_text(stamp, encoding="ascii")
    monkeypatch.setattr(obs, "PRIVATE", tmp_path)
    monkeypatch.setattr(obs, "RAW", raw)
    monkeypatch.setattr(obs, "PARTS", ((0,), (2, 3)))
    monkeypatch.setattr(obs, "index", lambda: (np.zeros((len(fold), 5)), fold))
    monkeypatch.setattr(obs, "raw_data", lambda: waves)
    monkeypatch.setattr(obs, "dictionaries", lambda: ds)
    monkeypatch.setattr(obs, "observation_inputs", lambda: {"raw": stamp})
    monkeypatch.setattr(design, "CACHE", tmp_path / "o")
    monkeypatch.setattr(design.blocks, "t_sources", sources)
    monkeypatch.setattr(design.nested, "verify_inputs", lambda: None)
    monkeypatch.setattr(design, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))
    design.prepare()
    outputs = {held: design.load(held, fold) for held in obs.PARTS}
    assert not np.array_equal(outputs[(0,)]["O"], outputs[(2, 3)]["O"])
    for held, result in outputs.items():
        assert tuple(result) == design.NAMES
        d = ds[obs.token(held)]
        with threadpool_limits(1), _modules(_compile("inference.py", design.source("O"))) as mod:
            inf = mod.inference
            target = inf.features_batch(waves, d)[:, 1895:2663]
            raw_moments = design.encode(inf, waves, {"test": d})["test"]
        np.testing.assert_array_equal(result["O"], target)
        for name, blocks in design.DESIGN.items():
            assert result[name].shape == (len(fold), design.width(name))
            expected = np.stack([_power(row[list(blocks)], d["gmm_priors"]) for row in raw_moments])
            np.testing.assert_allclose(result[name], expected, atol=1e-15)
    with pytest.raises(ValueError, match="assignment"):
        design.load((0,), fold[::-1])
    manifest = design.CACHE / "manifest.json"
    lock = json.loads(manifest.read_bytes())
    lock["training"]["0"] = "changed"
    manifest.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="training rows"):
        design.load((0,), fold)
    path = next((design.CACHE / "23").glob("*.npz"))
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="hash mismatch"):
        design.load((2, 3), fold)
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Waveform cache mismatch"):
        design.load((2, 3), fold)
