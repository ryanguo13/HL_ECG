"""Synthetic tests of the registered AF measurements and their deployment layout."""

from itertools import combinations
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_af.features import _af_codes, _af_measures, _af_order
from scripts.next_hl import alignment_design as design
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
    """Use explicit loops over beats, phases and lead pairs. Recompute ordered vectors directly."""
    d, w = [], []
    for qrs, repol in zip(u, r, strict=True):
        b = repol/np.sqrt(1.+(repol**2).sum(1, keepdims=True))
        if arm == "AFturn":
            b = np.column_stack((b[:, 6:], b[:, :6]))
        if arm == "AFqrank":
            qrs = np.stack(sorted(qrs, key=lambda a: np.sum(a*a)))
        if arm == "AFrrank":
            b = np.stack(sorted(b, key=lambda a: np.sum(a*a)))
        d.append([x @ y / np.sqrt(192.) for x in qrs for y in b])
        m = b.mean(0)
        w.append([(x[i]*m[j]-x[j]*m[i])/4 for x in qrs for i, j in combinations(range(12), 2)])
    blocks = []
    for values in (d, w):
        median = np.median(values, axis=0)
        blocks.append(median / np.sqrt(2*(median @ median + 1./144)))
    return np.concatenate(blocks)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_direct_products_and_deletions(n):
    rng = np.random.default_rng(514)
    v = rng.normal(size=(n, 16, 12))
    u = v/np.sqrt(np.sum(v*v, axis=2, keepdims=True) + 12*.05**2)
    r = np.tanh(rng.normal(size=(n, 12, 12)))
    actual = _af_codes(u, r, design.NAMES)
    for name in design.CODES:
        np.testing.assert_allclose(actual[name], _reference(u, r, name), rtol=0, atol=2e-15)
        for block in (actual[name][:192], actual[name][192:]):
            assert 0 < block @ block < .5
    assert actual["AFrrank"][192:].tobytes() == actual["AF"][192:].tobytes()
    np.testing.assert_array_equal(np.r_[actual["AFdot"], actual["AFwedge"]], actual["AF"])
    assert actual["AFoff"].size == 0


def test_energy_identity_and_permutations_preserve_block_energy():
    rng = np.random.default_rng(98)
    u = rng.normal(size=(5, 16, 12))
    b = rng.normal(size=(5, 12, 12))
    d, w = _af_measures(u, b)
    m = b.mean(1)
    rhs = np.sum(u*u, axis=2)*np.sum(m*m, axis=1)[:, None]
    for z in (b, np.roll(b, 6, axis=2)):
        dot, wedge = _af_measures(u, z)
        lhs = 192*np.mean(dot, axis=2)**2 + 16*np.sum(wedge*wedge, axis=2)
        np.testing.assert_allclose(lhs, rhs, rtol=2e-15)
    for x, y in ((np.take_along_axis(u, _af_order(u)[:, :, None], axis=1), b),
                 (u, np.take_along_axis(b, _af_order(b)[:, :, None], axis=1))):
        for base, ordered in zip((d, w), _af_measures(x, y), strict=True):
            np.testing.assert_allclose((base**2).sum((1, 2)), (ordered**2).sum((1, 2)), rtol=2e-15)


def test_equal_norm_sort_is_stable_and_weak_blocks_stay_small():
    u = np.eye(12)[np.arange(16) % 12][None]
    r = np.eye(12)[None]
    codes = _af_codes(u, r, design.CODES)
    for k in ("AFqrank", "AFrrank"):
        np.testing.assert_array_equal(codes[k], codes["AF"])
    assert not np.array_equal(codes["AFturn"], codes["AF"])
    tiny = _af_codes(u*1e-10, r, ("AF",))["AF"]
    assert 0 < np.linalg.norm(tiny) < 1e-8
    assert not _af_codes(u*0, r, ("AF",))["AF"].any()


def test_cpu_all_sources_preserve_ac_columns_and_support():
    assert design.NAMES == ("AF", "AFturn", "AFqrank", "AFrrank", "AFdot", "AFwedge", "AFoff")
    assert [design.width(k) for k in design.NAMES] == [1248]*4 + [192, 1056, 0]
    assert design.source("AFoff") == design.cross_design.source("AC")
    waves, dictionary = _waves(), _dictionary(44)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AFoff"))) as mod:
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
            group.update(AFdot=group["AF"][:, :192], AFwedge=group["AF"][:, 192:])
            np.testing.assert_array_equal(group[k], result[:, 3671:-639])
            np.testing.assert_array_equal(inf.features(waves[0], dictionary), result[0])
            with pytest.raises(ValueError, match="prefix changed"):
                bad = old[:, -639:].copy()
                bad[0, 0] += .1
                design.encode(inf, waves, bad)
            with pytest.raises(ValueError, match="suffix changed"):
                design.encode(inf, waves, old[:, -288:] + .1)


def test_unsupported_and_bad_layout():
    for code in _af_codes(np.empty((0, 16, 12)), np.empty((0, 12, 12)), design.NAMES).values():
        assert not code.any()
    with pytest.raises(ValueError):
        _af_codes(np.empty((0, 16, 12)), np.empty((0, 12)), design.NAMES)
    with pytest.raises(ValueError):
        design.source("unknown")
    data = np.zeros((2, 4, 1248))
    valid = np.array([True, False])
    design._check(data, valid)
    altered, oversized = data.copy(), data.copy()
    altered[0, 3, 192] = -0.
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
    values = np.zeros((3, 4, 1248))
    values[0, 0, 191:193] = [.1, .2]
    values[:, 3, 192:] = values[:, 0, 192:]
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
    assert arrays["AFdot"][0, -1] == .1 and arrays["AFwedge"][0, 0] == .2
    np.testing.assert_array_equal(design.support(fold), valid)
    save(drift)
    with pytest.raises(ValueError):
        design.load((0,), fold)
