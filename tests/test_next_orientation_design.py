"""Synthetic tests of the registered AE measurements and their deployment layout."""

from itertools import combinations
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ae.features import _ae_codes, _ae_measures, _ae_shrink
from scripts.next_hl import orientation_design as design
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


@pytest.mark.parametrize("n", [1, 2, 7])
def test_direct_products_and_deletions(n):
    rng = np.random.default_rng(514)
    q, r = np.tanh(rng.normal(size=(n, 12))), np.tanh(rng.normal(size=(n, 12, 12)))
    a, b = _ae_shrink(q), _ae_shrink(r)
    results = _ae_codes(q, r, design.NAMES)
    for k, x, y in (("AE", a, b), ("AEamp", abs(a), b), ("AEsort", a, np.sort(b, axis=1)),
                    ("AEpool", np.median(a, axis=0)[None], np.median(b, axis=0)[None])):
        blocks = []
        for sign in (1., -1.):
            cols = [x[:, i, None]*y[:, :, j] + sign*x[:, j, None]*y[:, :, i]
                    for i, j in combinations(range(12), 2)]
            blocks.append(np.median(np.stack(cols, axis=2), axis=0).ravel()/np.sqrt(24.))
        np.testing.assert_allclose(results[k], np.concatenate(blocks), rtol=0, atol=2e-16)
    np.testing.assert_array_equal(np.r_[results["AEsym"], results["AEskew"]], results["AE"])
    assert results["AEoff"].size == 0
    assert np.array_equal(results["AE"], results["AEpool"]) == (n == 1)


def test_exchange_parallel_and_energy():
    rng = np.random.default_rng(98)
    a = _ae_shrink(rng.normal(size=(6, 12)))
    b = _ae_shrink(rng.normal(size=(6, 12, 12)))
    s, d = _ae_measures(a, b)
    swap = [1, 0, *range(2, 12)]
    other, rev = _ae_measures(a[:, swap], b[:, :, swap])
    np.testing.assert_array_equal(s[:, :, 0], other[:, :, 0])
    np.testing.assert_array_equal(d[:, :, 0], -rev[:, :, 0])
    assert not _ae_measures(a, np.repeat(a[:, None], 12, axis=1))[1].any()
    outer = a[:, None, :, None] * b[:, :, None, :]
    energy = (outer[:, :, ~np.eye(12, dtype=bool)]**2).sum((1, 2))/12
    for left, right in ((a, b), (abs(a), b), (a, np.sort(b, axis=1))):
        x, y = _ae_measures(left, right)
        np.testing.assert_allclose((x*x + y*y).sum((1, 2)), energy, rtol=0, atol=2e-15)


def test_cpu_all_sources_preserve_ac_columns_and_support():
    assert design.NAMES == ("AE", "AEamp", "AEsort", "AEpool", "AEsym", "AEskew", "AEoff")
    assert [design.width(k) for k in design.NAMES] == [1584]*4 + [792, 792, 0]
    assert design.source("AEoff") == design.cross_design.source("AC")
    waves, dictionary = _waves(), _dictionary(44)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AEoff"))) as mod:
        old = mod.inference.features_batch(waves, dictionary)
        names = mod.inference.FEATURE_NAMES
    assert old.shape == (3, 4310)
    for k in design.NAMES[:-1]:
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(k))) as mod:
            inf = mod.inference
            codes, valid = design.encode(inf, waves, old[:, -288:])
            result = inf.features_batch(waves, dictionary)
            assert result.shape == (len(waves), 4310 + design.width(k))
            assert inf.FEATURE_NAMES[:3671] + inf.FEATURE_NAMES[-639:] == names
            np.testing.assert_array_equal(np.column_stack((result[:, :3671], result[:, -639:])), old)
            np.testing.assert_array_equal(valid, [True, True, False])
            group = dict(zip(design.CODES, codes.transpose(1, 0, 2), strict=True))
            group.update(AEsym=group["AE"][:, :792], AEskew=group["AE"][:, 792:])
            np.testing.assert_array_equal(group[k], result[:, 3671:-639])
            np.testing.assert_array_equal(inf.features(waves[0], dictionary), result[0])
            with pytest.raises(ValueError, match="suffix changed"):
                design.encode(inf, waves, old[:, -288:] + .1)


def test_unsupported_and_bad_layout():
    for code in _ae_codes(np.empty((0, 12)), np.empty((0, 12, 12)), design.NAMES).values():
        assert not code.any()
    with pytest.raises(ValueError):
        _ae_codes(np.empty((0, 12)), np.empty((0, 12)), design.NAMES)
    with pytest.raises(ValueError):
        design.source("unknown")
    data = np.zeros((2, 4, 1584))
    valid = np.array([True, False])
    design._check(data, valid)
    for bad in (data[:, :, :-1], data.astype(np.float32), data + .01, data + np.nan):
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
    values = np.zeros((3, 4, 1584))
    values[0, 0, 791:793] = [.1, .2]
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
    assert arrays["AEsym"][0, -1] == .1 and arrays["AEskew"][0, 0] == .2
    np.testing.assert_array_equal(design.support(fold), valid)
    save(drift)
    with pytest.raises(ValueError):
        design.load((0,), fold)
