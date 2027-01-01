"""Synthetic checks of AK's waveform contract, directional shrinkage and fallback."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ag.features import _ag_codes
from policies.candidates.next_ak.features import _ak_codes, _ak_pool, _ak_scatter, _ak_shift
from scripts.next_hl import scatter_design as design
from test_next_cross_design import _dictionary, _waves


@pytest.mark.parametrize("beats", [5, 6, 11, 16])
def test_shift_advances_each_phase_and_lead_without_changing_marginals(beats):
    l = np.arange(beats*192).reshape(beats, 192)
    shifted = _ak_shift(l)
    for c in range(192):
        i, j = divmod(c, 12)
        delta = (7+i)*i+(5+3*i+2*j)*j
        np.testing.assert_array_equal(shifted[:, c], np.roll(l[:, c], -delta))
    np.testing.assert_array_equal(np.sort(shifted, axis=0), l)
    np.testing.assert_array_equal(np.sum(shifted**2, axis=0), np.sum(l**2, axis=0))


def test_clipping_whole_rows_and_zero_radius():
    d = np.array([[0., 0.], [1., 0.], [0., 2.], [3., 4.], [-12., 5.]])
    result = _ak_scatter(d)*np.sqrt(5)
    np.testing.assert_allclose(result, [[0., 0.], [1., 0.], [0., 2.], [1.2, 1.6], [-24/13, 10/13]])
    d[1:3] = 0.
    assert not _ak_scatter(d).any()


def test_opposite_joint_deviations_same_center_and_diagonal():
    x = np.array([-2., -1., 0., 1., 2.])
    signals = [np.column_stack((2+x, 1+sign*x)) for sign in (1, -1)]
    left, right = [_ak_pool(w, design.CODES) for w in signals]
    for k in ("AKdiag", "AKsame"):
        np.testing.assert_array_equal(left[k], right[k])
    assert np.linalg.norm(left["AK"]-right["AK"]) > .1
    for w, row in zip(signals, (left, right), strict=True):
        h = np.median(w, axis=0)
        l = _ak_scatter(w-h)
        s = l.T @ l
        direct = np.linalg.solve(np.eye(2)+s/(np.trace(s)+1/144), h)
        np.testing.assert_allclose(row["AK"], direct*np.linalg.norm(row["AKsame"])/np.linalg.norm(direct))
        np.testing.assert_allclose(np.linalg.norm(list(row.values()), axis=1), np.linalg.norm(row["AKsame"]))


@pytest.mark.parametrize("beats", [1, 2, 4, 5, 7, 14])
def test_aksame_ag_identity_and_block_deletions(beats):
    rng = np.random.default_rng(102)
    x = rng.normal(size=(beats, 16, 12))
    u = x/np.sqrt(.03+np.sum(x*x, axis=2, keepdims=True))
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    stat = np.zeros((3, 2, len(design.STATS)))
    data = _ak_codes(u, r, design.NAMES, stat)
    design._check_stats(stat[None], np.ones(1, dtype=bool))
    assert np.array_equal(data["AKsame"], _ag_codes(u, r, ("AG",))["AG"])
    assert np.array_equal(data["AK"], np.r_[data["AKq"], data["AKr"]])
    for k in design.NAMES:
        assert data[k].shape == (design.width(k),)
        np.testing.assert_array_equal(_ak_codes(u, r, (k,))[k], data[k])
    for k in design.CODES[1:]:
        assert (np.linalg.norm(data["AK"]-data[k]) > 1e-8) == (beats >= 5)
    assert not _ak_codes(np.full_like(u, .4), r, ("AKq",))["AKq"].any()
    for code in _ak_codes(u[:0], r[:0], design.NAMES).values():
        assert not code.any()
    with pytest.raises(ValueError):
        _ak_codes(u, r[:, :-1], design.CODES)
    with pytest.raises(ValueError):
        _ak_codes(u, r, ("unknown",))


def test_all_cpu_sources_share_original_ac_and_irel():
    assert design.NAMES == ("AK", "AKshift", "AKdiag", "AKsame", "AKq", "AKr", "AKoff")
    assert [design.width(k) for k in design.NAMES] == [336]*4+[192, 144, 0]
    assert design.source("AKoff") == design.cross_design.source("AC")
    waves, dictionary = _waves(), _dictionary(44)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AKoff"))) as mod:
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
            group.update(AKq=group["AK"][:, :192], AKr=group["AK"][:, 192:])
            np.testing.assert_array_equal(group[k], out[:, 3671:-639])
            np.testing.assert_array_equal(inf.features(waves[0], dictionary), out[0])
            with pytest.raises(ValueError, match="prefix changed"):
                bad = old[:, -639:].copy()
                bad[0, 0] += .1
                design.encode(inf, waves, bad)
            with pytest.raises(ValueError, match="suffix changed"):
                design.encode(inf, waves, old[:, -288:] + .1)


@pytest.mark.parametrize("drift", ["digest", "order", "stats", "same", "support"])
def test_ak_shard_digest_layout_and_energies(tmp_path, monkeypatch, drift):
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
        for i, energy in enumerate((.01, .04)):
            stats[0, :, i, 2:4] = energy/(72*(1-2*energy))
            stats[0, :, i, 4:6] = energy
        if changed == "stats":
            stats[0, 1, 0, 9] = 1.
        rows = np.arange(3)[::-1] if changed == "order" else np.arange(3)
        observed = valid.astype(np.int64) if changed == "support" else valid
        np.savez(path, rows=rows, valid=observed, codes=values, stats=stats)
        lock = dict(inputs={}, hashes={"sample": "bad" if changed == "digest" else design.observe.digest(path)},
                    training={"0": "a"})
        design.MANIFEST.write_text(json.dumps(lock), encoding="utf-8")

    save(None)
    arrays = design.load((0,), fold)
    assert tuple(arrays) == design.NAMES
    assert arrays["AKq"][0, -1] == .1 and arrays["AKr"][0, 0] == .2
    np.testing.assert_array_equal(design.support(fold), valid)
    assert design.diagnostics(fold)[0, 0, 0, 0] == 2
    save(drift)
    with pytest.raises(ValueError):
        design.load((0,), fold)
