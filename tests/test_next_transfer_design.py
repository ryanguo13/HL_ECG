"""Synthetic tests of the registered AG measurements and their deployment layout."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ag.features import _ag_center, _ag_codes, _ag_iso, _ag_rank, _ag_transfer
from scripts.next_hl import transfer_design as design
from test_next_cross_design import _dictionary, _waves


def test_worker_reads_waveform_before_entering_policy_guard(tmp_path, monkeypatch):
    raw = tmp_path / "synthetic.npy"
    np.save(raw, np.zeros((1, 12, 5000)))
    ref = tmp_path / "mock.npz"
    np.savez(ref, Irel=np.zeros((1, 639)))
    monkeypatch.setattr(design, "I_DIR", tmp_path)
    monkeypatch.setattr(design, "CACHE", tmp_path / "out")
    monkeypatch.setattr(design.observe, "raw_data", lambda: np.load(raw, allow_pickle=False))
    key, stamp = design._part(("mock", np.array([0]), design.observe.digest(ref)))
    assert key == "mock" and stamp == design.observe.digest(design.CACHE / ref.name)
    with np.load(design.CACHE / ref.name, allow_pickle=False) as saved:
        assert not saved["valid"].any() and not saved["codes"].any()


def _reference(u, r, arm):
    """For each target vector directly average its signed dot times each reference vector."""
    blocks = []
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    for source, reference in ((u, b), (b, u)):
        result = []
        for x, y in zip(source, reference, strict=True):
            if arm == "AGturn":
                y = np.column_stack((y[:, 6:], y[:, :6]))
            c = (x-x.mean(0))/np.sqrt(len(x))
            z = np.array([np.mean([(v @ a)*a for a in y], axis=0) for v in c])
            if arm == "AGiso":
                z = c * (np.linalg.norm(z)/np.linalg.norm(c)) if np.any(c) else c
            if arm == "AGrank":
                z = z[sorted(range(len(x)), key=lambda j: (x[j]**2).sum())]
            result.append(z)
        median = np.median(result, axis=0).ravel()
        blocks.append(median / np.sqrt(2*(median @ median + 1./144)))
    return np.concatenate(blocks)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_direct_transfer_and_deletions(n):
    rng = np.random.default_rng(514)
    v = rng.normal(size=(n, 16, 12))
    u = v/np.sqrt(np.sum(v*v, axis=2, keepdims=True) + 12*.05**2)
    r = np.tanh(rng.normal(size=(n, 12, 12)))
    actual = _ag_codes(u, r, design.NAMES)
    for name in design.CODES:
        np.testing.assert_allclose(actual[name], _reference(u, r, name), rtol=0, atol=2e-15)
        for block in (actual[name][:192], actual[name][192:]):
            assert 0 < block @ block < .5
    np.testing.assert_array_equal(np.r_[actual["AGq"], actual["AGr"]], actual["AG"])
    assert actual["AGoff"].size == 0


@pytest.mark.parametrize("sizes", [(16, 12), (12, 16)])
def test_sign_invariance_and_per_beat_direction_and_rank_controls(sizes):
    rng = np.random.default_rng(98)
    x, y = (rng.normal(size=(5, n, 12)) for n in sizes)
    x[0] = .3
    y[1] = 0.
    c = _ag_center(x)
    z = _ag_transfer(c, y)
    assert not z[:2].any()
    np.testing.assert_allclose(z.sum(1), 0., atol=5e-15)
    signed = y.copy()
    signed[:, ::2] *= -1
    np.testing.assert_array_equal(z, _ag_transfer(c, signed))
    iso, ranked = _ag_iso(c, z), _ag_rank(x, z)
    for other in (iso, ranked):
        assert not other[:2].any()
        np.testing.assert_allclose((z*z).sum((1, 2)), (other*other).sum((1, 2)), rtol=2e-15)
    assert np.all(iso*c >= 0)
    assert not np.allclose(iso, z)
    assert not np.allclose(ranked, z)


def test_equal_norm_sort_is_stable_and_reference_cancellation_survives():
    x = np.eye(12)[np.arange(16) % 12][None]
    z = np.arange(192).reshape(1, 16, 12)
    np.testing.assert_array_equal(_ag_rank(x, z), z)
    u, r = np.zeros_like(x), np.zeros((1, 12, 12))
    u[0, ::2, 0], u[0, 1::2, 0] = .8, -.8
    r[0, ::2, 0], r[0, 1::2, 0] = .4, -.4
    codes = _ag_codes(u, r, design.CODES)
    assert codes["AG"][:192].any() and codes["AG"][192:].any()
    assert not codes["AGturn"].any()
    np.testing.assert_array_equal(codes["AGrank"], codes["AG"])
    tiny = _ag_codes(u, r*1e-10, ("AG",))["AG"]
    assert 0 < np.linalg.norm(tiny) < 1e-8
    assert not _ag_codes(0*u, r, ("AG",))["AG"].any()


def test_cpu_all_sources_preserve_ac_columns_and_support():
    assert design.NAMES == ("AG", "AGturn", "AGiso", "AGrank", "AGq", "AGr", "AGoff")
    assert [design.width(k) for k in design.NAMES] == [336]*4 + [192, 144, 0]
    assert design.source("AGoff") == design.cross_design.source("AC")
    waves, dictionary = _waves(), _dictionary(44)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AGoff"))) as mod:
        old = mod.inference.features_batch(waves, dictionary)
        names = mod.inference.FEATURE_NAMES
    assert old.shape == (3, 4310)
    for k in design.NAMES[:-1]:
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(k))) as mod:
            inf = mod.inference
            codes, valid = design.encode(inf, waves, old[:, -639:])
            result = inf.features_batch(waves, dictionary)
            assert result.shape == (len(waves), 4310 + design.width(k))
            assert inf.FEATURE_NAMES[:3671] + inf.FEATURE_NAMES[-639:] == names
            np.testing.assert_array_equal(np.column_stack((result[:, :3671], result[:, -639:])), old)
            np.testing.assert_array_equal(valid, [True, True, False])
            group = dict(zip(design.CODES, codes.transpose(1, 0, 2), strict=True))
            group.update(AGq=group["AG"][:, :192], AGr=group["AG"][:, 192:])
            np.testing.assert_array_equal(group[k], result[:, 3671:-639])
            np.testing.assert_array_equal(inf.features(waves[0], dictionary), result[0])
            with pytest.raises(ValueError, match="prefix changed"):
                bad = old[:, -639:].copy()
                bad[0, 0] += .1
                design.encode(inf, waves, bad)
            with pytest.raises(ValueError, match="suffix changed"):
                design.encode(inf, waves, old[:, -288:] + .1)


def test_unsupported_and_bad_layout():
    for code in _ag_codes(np.empty((0, 16, 12)), np.empty((0, 12, 12)), design.NAMES).values():
        assert not code.any()
    with pytest.raises(ValueError):
        _ag_codes(np.empty((0, 16, 12)), np.empty((0, 12)), design.NAMES)
    with pytest.raises(ValueError):
        design.source("unknown")
    data = np.zeros((2, 4, 336))
    valid = np.array([True, False])
    design._check(data, valid)
    altered, oversized = data.copy(), data.copy()
    altered[0, 3, 192:194] = .6
    oversized[0, 0, :2] = .6
    for bad in (data[:, :, :-1], data.astype(np.float32), data + .01, data + np.nan, altered, oversized):
        with pytest.raises(ValueError):
            design._check(bad, valid)


@pytest.mark.parametrize("drift", ["digest", "rows", "training", "support"])
def test_shard_loading_and_corruption(tmp_path, monkeypatch, drift):
    monkeypatch.setattr(design, "CACHE", tmp_path)
    monkeypatch.setattr(design, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(design, "_inputs", lambda: {})
    monkeypatch.setattr(design.p_shards, "_manifest", lambda f: {"sample": 1})
    monkeypatch.setattr(design.cross_design, "_training", lambda f: {"0": "a"})
    monkeypatch.setattr(design.observe, "chunks", lambda f: [("sample", np.arange(3))])
    fold = np.array([0, 0, 0])
    path = tmp_path / "sample.npz"
    values = np.zeros((3, 4, 336))
    values[0, 0, 191:193] = [.1, .2]
    valid = np.array([True, True, False])

    def save(changed):
        rows = np.arange(3)[::-1] if changed == "rows" else np.arange(3)
        observed = valid.astype(np.int64) if changed == "support" else valid
        np.savez(path, rows=rows, valid=observed, codes=values)
        lock = dict(inputs={}, hashes={"sample": "bad" if changed == "digest" else design.observe.digest(path)},
                    training={"0": "b" if changed == "training" else "a"})
        design.MANIFEST.write_text(json.dumps(lock), encoding="utf-8")

    save(None)
    arrays = design.load((0,), fold)
    assert tuple(arrays) == design.NAMES
    assert arrays["AGq"][0, -1] == .1 and arrays["AGr"][0, 0] == .2
    np.testing.assert_array_equal(design.support(fold), valid)
    save(drift)
    with pytest.raises(ValueError):
        design.load((0,), fold)
