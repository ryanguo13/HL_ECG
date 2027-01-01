"""Synthetic P controls, including grid overlap, code units and private shard integrity."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_p import features as p
from scripts.next_hl import fisher_repeat, occupancy_design as design


def _dictionary(seed):
    rng = np.random.default_rng(seed)
    return dict(pca_mean=rng.normal(0., .07, 91), pca_whitening=np.eye(91, 16),
                gmm_priors=rng.dirichlet(np.ones(24)), gmm_means=rng.normal(0., .24, (24, 16)),
                gmm_vars=rng.uniform(.12, 1.3, (24, 16)))


def _waves():
    t = np.arange(5000) % 400 - 140
    qrs = np.exp(-.5 * (t / 4.)**2) - .4 * np.exp(-.5 * ((t - 16) / 5.)**2)
    wave = np.linspace(.45, 1.3, 12)[:, None] * (qrs - .2 * np.exp(-.5 * ((t - 125) / 26.)**2))
    return np.stack((wave, np.roll(wave, 31, axis=1), np.zeros_like(wave))).astype(np.float32)


@pytest.mark.parametrize("starts", [None, [], [0, 40, 80, 120], [0, 40, 80, 120, 160],
                                     [-1, 0, 40, 79, 119, 900, 940], [0, 40, 80, 120, 941]])
def test_grid_rounding_clipping_five_beat_support_and_wrap(starts):
    anchors = None if starts is None else 90 + 5 * np.asarray(starts, dtype=int)
    slots = p._p_slots(anchors)
    old = fisher_repeat.windows(anchors)
    np.testing.assert_array_equal(slots, old.ravel() if len(old) >= 5 else [])
    if len(slots):
        shifted = (slots + 40) % 980
        assert len(np.unique(shifted)) == len(slots)
        if 940 in starts:
            np.testing.assert_array_equal(shifted[-40:], np.arange(40))
            assert len(np.intersect1d(slots, shifted)) == 121


@pytest.mark.parametrize("kind", ["regular", "zero_residual", "unit_residual"])
def test_fast_statistics_and_near_cancellation_fallback(kind):
    d, rng = _dictionary(12), np.random.default_rng(22)
    q = rng.dirichlet(np.ones(24), size=200)
    z = rng.normal(size=(200, 16))
    mu, var = d["gmm_means"], d["gmm_vars"]
    if kind != "regular":
        mu[0] = 3.
        var[0] = 1.
        z = mu[0] + (kind == "unit_residual") + 1e-12 * z
    mass, scatter, energy = p._p_moments(z, q, mu, var)
    squared = np.square((z[:, None] - mu) / np.sqrt(var))
    np.testing.assert_allclose(mass, q.mean(0))
    np.testing.assert_allclose(scatter, (q[..., None] * (squared - 1.)).mean(0), atol=1e-24, rtol=1e-10)
    np.testing.assert_allclose(energy, (q[..., None] * squared).mean(0), atol=1e-30, rtol=1e-10)
    np.testing.assert_allclose(energy, mass[:, None] + scatter, atol=1e-14)


def _explicit(inf, wave, d, original):
    idx = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1]).ravel()
    if len(idx) < 200:
        return {n: np.zeros(design.width(n)) for n in design.NAMES}
    patches = inf.sample_descriptors(wave, inf.CENTERS)
    z = inf.whiten(patches, d["pca_mean"], d["pca_whitening"])
    prior, mu, var = d["gmm_priors"], d["gmm_means"], d["gmm_vars"]
    q = inf.posterior(z, prior, mu, var)
    square = np.square((z[:, None] - mu) / np.sqrt(var))

    def power(block):
        scaled = block / np.sqrt(prior[:, None])
        x = np.copysign(np.sqrt(np.abs(scaled)), scaled).ravel()
        return x / max(np.linalg.norm(x), 1e-12)

    def separate(select):
        weights = q[select, :, None]
        a = power(weights.mean(0))
        b = power((weights * (square[select] - 1.)).mean(0))
        return np.concatenate((a, b)) / np.sqrt(2.)

    local, full = separate(idx), separate(slice(None))
    return dict(P=local, Pwhole=full, Pshift=separate((idx + 40) % 980),
                Pmix=power((q[idx, :, None] * square[idx]).mean(0)),
                Pmass=local[:24], Pscatter=local[24:], PfullS=full[24:], Pecho=original[967:1351],
                Pwide=np.concatenate((np.repeat(local[:24] / 4., 16), local[24:])), Pzero=np.empty(0))


def test_all_ten_cpu_programs_match_explicit_observations_and_single_scores():
    assert design.NAMES == ("P", "Pwhole", "Pshift", "Pmix", "Pmass", "Pscatter",
                            "PfullS", "Pecho", "Pwide", "Pzero")
    assert list(map(design.width, design.NAMES)) == [408, 408, 408, 384, 24, 384, 384, 384, 768, 0]
    for func in (design.width, design.source):
        with pytest.raises(ValueError, match="Unregistered"):
            func("Pother")
    old = design.blocks.inference("Irel")
    assert design.source("Pzero") == old
    x, d = _waves(), _dictionary(7)
    x.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", old)) as mod:
        base, names = mod.inference.features_batch(x, d), mod.inference.FEATURE_NAMES
        expected = [_explicit(mod.inference, row, d, old) for row, old in zip(x, base)]
    for name in design.NAMES:
        extra = np.stack([r[name] for r in expected])
        matrix = np.column_stack((base[:, :1895], extra, base[:, 1895:]))
        coef = .002 * np.cos(np.arange(matrix.shape[1] * 5).reshape(-1, 5))
        params = dict(d, coef=coef, bias=np.arange(5.) / 10., slope=np.ones(5), offset=np.zeros(5))
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(name))) as mod:
            inf = mod.inference
            assert inf.FEATURE_NAMES[:1895] + inf.FEATURE_NAMES[1895 + design.width(name):] == names
            assert len(set(inf.FEATURE_NAMES)) == matrix.shape[1]
            batch = inf.features_batch(x, d)
            model = inf.Predictor(params)
            single = [model.observe(row) for row in x]
            forward = np.stack([model.predict_proba(row) for row in x])
            backward = np.stack([model.predict_proba(row) for row in x[::-1]])
        np.testing.assert_array_equal(forward, backward[::-1])
        np.testing.assert_allclose(batch, matrix, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.stack([a[0] for a in single]), matrix, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(np.stack([a[1] for a in single]), matrix @ coef + params["bias"], atol=1e-11)
        assert not batch[-1, 1895:1895 + design.width(name)].any()
    assert np.linalg.norm(expected[0]["Pmass"]) == pytest.approx(1 / np.sqrt(2))
    assert np.linalg.norm(expected[0]["Pscatter"]) == pytest.approx(1 / np.sqrt(2))
    assert np.linalg.norm(expected[0]["P"] - expected[0]["Pshift"]) > .01


def test_shard_round_trip_echo_local_dictionaries_and_drift(tmp_path, monkeypatch):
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
    monkeypatch.setattr(obs, "OBS", tmp_path / "obs")
    monkeypatch.setattr(obs, "PARTS", ((0,), (2, 3)))
    monkeypatch.setattr(obs, "index", lambda: (np.zeros((len(fold), 5)), fold))
    monkeypatch.setattr(obs, "raw_data", lambda: waves)
    monkeypatch.setattr(obs, "dictionaries", lambda: ds)
    monkeypatch.setattr(obs, "observation_inputs", lambda: {"raw": stamp})
    monkeypatch.setattr(design, "CACHE", tmp_path / "p")
    monkeypatch.setattr(design.nested, "verify_inputs", lambda: None)
    monkeypatch.setattr(design, "ProcessPoolExecutor", lambda n: nullcontext(SimpleNamespace(map=map)))
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("P"))) as mod:
        matrices = {key: mod.inference.features_batch(waves, d) for key, d in ds.items()}
        slots = [p._p_slots(mod.inference._f3_anchors(w.astype(float))[1]) for w in waves]
    for key, ids in obs.chunks(fold):
        obs.save(obs.OBS / (key + ".npz"), **{k: a[ids, 583:1351] for k, a in matrices.items()})
    (obs.OBS / "manifest.json").write_text("{}", encoding="utf-8")
    design.prepare()
    ticks, overlap = design.support(fold)
    np.testing.assert_array_equal(ticks, list(map(len, slots)))
    np.testing.assert_array_equal(overlap, [len(np.intersect1d(i, (i+40) % 980)) for i in slots])
    assert (ticks > 0).sum() == 4
    assert not np.array_equal(matrices["0"][:, 1895:2303], matrices["23"][:, 1895:2303])
    for held in obs.PARTS:
        matrix = matrices[obs.token(held)]
        t = matrix[:, :1895].copy()
        result = design.load(held, fold, t)
        assert tuple(result) == design.NAMES and all(a.dtype == np.float64 for a in result.values())
        for name, fallback in design.load(held, fold).items():
            np.testing.assert_array_equal(result[name], fallback)
            assert not fallback[ticks == 0].any()
        np.testing.assert_array_equal(result["P"], matrix[:, 1895:2303])
        np.testing.assert_array_equal(result["Pecho"][ticks > 0], t[ticks > 0, 967:1351])
        np.testing.assert_allclose(result["P"] @ result["P"].T, result["Pwide"] @ result["Pwide"].T,
                                   atol=1e-14)
        t[1, 967] += .01
        with pytest.raises(ValueError, match="echo"):
            design.load(held, fold, t)
    with pytest.raises(ValueError, match="assignment"):
        design.load((0,), fold[::-1])
    manifest = design.CACHE / "manifest.json"
    lock = json.loads(manifest.read_bytes())
    lock["training"]["0"] = "changed"
    manifest.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="training rows"):
        design.load((0,), fold)
    next((design.CACHE / "23").glob("*.npz")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="shard hash"):
        design.load((2, 3), fold)
    next((design.CACHE / "support").glob("*.npz")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="support hash"):
        design.support(fold)
    raw.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Waveform cache mismatch"):
        design.support(fold)
