"""Check all AL CPU arms and enforce shard invariants independently of fit data."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import warp_design as design
from test_next_cross_design import _dictionary, _waves


def test_all_cpu_sources_share_original_ac_and_irel():
    assert design.NAMES == ("AL", "ALshift", "ALflip", "ALsame", "ALq", "ALr", "ALoff")
    assert [design.width(k) for k in design.NAMES] == [336]*4+[192, 144, 0]
    assert design.source("ALoff") == design.cross_design.source("AC")
    with pytest.raises(ValueError):
        design.source("ALdiag")
    waves, dictionary = _waves(), _dictionary(44)
    waves[:2] += np.random.default_rng(92).normal(scale=.001, size=waves[:2].shape)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("ALoff"))) as mod:
        old = mod.inference.features_batch(waves, dictionary)
        names = mod.inference.FEATURE_NAMES
    assert old.shape == (3, 4310)
    with threadpool_limits(1), _modules(_compile("inference.py", design.transfer_design.source("AG"))) as mod:
        ag = mod.inference.features_batch(waves, dictionary)[:, 3671:-639]
    for k in design.NAMES[:-1]:
        with threadpool_limits(1), _modules(_compile("inference.py", design.source(k))) as mod:
            inf = mod.inference
            stats = np.empty((len(waves), 3, 2, len(design.STATS)))
            codes, valid = design.encode(inf, waves, old[:, -639:], stats)
            np.testing.assert_array_equal(codes[:, 3].view(np.uint64), ag.view(np.uint64))
            assert np.linalg.norm(codes[:, 0]-codes[:, 3]) > 0.
            out = inf.features_batch(waves, dictionary)
            assert out.shape == (len(waves), 4310+design.width(k))
            assert inf.FEATURE_NAMES[:3671]+inf.FEATURE_NAMES[-639:] == names
            kept = np.column_stack((out[:, :3671], out[:, -639:]))
            np.testing.assert_array_equal(kept.view(np.uint64), old.view(np.uint64))
            np.testing.assert_array_equal(valid, [True, True, False])
            group = dict(zip(design.CODES, codes.transpose(1, 0, 2), strict=True))
            group.update(ALq=group["AL"][:, :192], ALr=group["AL"][:, 192:])
            np.testing.assert_array_equal(group[k], out[:, 3671:-639])
            np.testing.assert_array_equal(inf.features(waves[0], dictionary), out[0])
            with pytest.raises(ValueError, match="prefix changed"):
                bad = old[:, -639:].copy()
                bad[0, 0] += .1
                design.encode(inf, waves, bad)
            with pytest.raises(ValueError, match="suffix changed"):
                design.encode(inf, waves, old[:, -288:] + .1)
            with pytest.raises(ValueError, match="suffix changed"):
                bad = old[:, -288:].copy()
                bad[-1, -1] = -0.
                design.encode(inf, waves, bad)


@pytest.mark.parametrize("drift", ["digest", "order", "stats", "same", "support", "fallback",
                                    "delta", "target", "edge", "length", "direction", "manifest"])
def test_al_shard_digest_layout_and_energies(tmp_path, monkeypatch, drift):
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
        values[0, :, 191:193] = [.1, .2]
        if changed == "same":
            values[2, 3, 0] = .1
        stats = np.zeros((3, 3, 2, len(design.STATS)))
        stats[:2, :, :, 0] = 2
        stats[:2, :, :, 1] = 1
        for i, energy in enumerate((.01, .04)):
            stats[0, :, i, 4:6] = energy
        if changed == "stats":
            stats[0, 1, 0, 9] = 1.
        if changed == "fallback":
            stats[0, :, 0, 1] = 0
        if changed == "target":
            stats[0, :, 0, 4:6] = .001
        if changed == "delta":
            stats[0, :, 0, 6] = .001
        if changed == "edge":
            stats[0, :, 0, 2] = 1
        if changed == "length":
            values[0, 1, 191] *= -1.
        if changed == "direction":
            values[0, :3, 191] = 0.
            values[0, :3, 190] = .1
        rows = np.arange(3)[::-1] if changed == "order" else np.arange(3)
        observed = valid.astype(np.int64) if changed == "support" else valid
        np.savez(path, rows=rows, valid=observed, codes=values, stats=stats)
        lock = dict(inputs={}, hashes={"sample": "bad" if changed == "digest" else design.observe.digest(path)},
                    training={"0": "a"})
        if changed == "manifest":
            lock["hashes"]["other"] = "unknown"
        design.MANIFEST.write_text(json.dumps(lock), encoding="utf-8")

    save(None)
    arrays = design.load((0,), fold)
    assert tuple(arrays) == design.NAMES
    assert arrays["ALq"][0, -1] == .1 and arrays["ALr"][0, 0] == .2
    np.testing.assert_array_equal(design.support(fold), valid)
    assert design.diagnostics(fold)[0, 0, 0, 0] == 2
    save(drift)
    with pytest.raises(ValueError):
        design.load((0,), fold)
