"""Check generated AR programs, packed grouped-fit shards and reference guards."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import replicate_design as design
from test_next_cross_design import _dictionary, _waves


@pytest.fixture(scope="module")
def sample():
    waves, dictionary = _waves(), _dictionary(73)
    waves[:2] += np.random.default_rng(74).normal(scale=.001, size=waves[:2].shape)
    waves.flags.writeable = False
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("ARoff"))) as mod:
        old = mod.inference.features_batch(waves, dictionary)
        names = mod.inference.FEATURE_NAMES
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AR"))) as mod:
        stats = np.empty((len(waves), 3, 2, len(design.STATS)))
        packed, valid = design.encode(mod.inference, waves, old[:, -639:], stats)
        suffix, mask = design.encode(mod.inference, waves, old[:, -288:])
    np.testing.assert_array_equal(suffix, packed)
    np.testing.assert_array_equal(mask, valid)
    np.testing.assert_array_equal(valid, [True, True, False])
    assert packed.shape == (3, 4, 336) and np.all(np.linalg.norm(packed[:2], axis=2) > 0.)
    return waves, dictionary, old, names, packed, valid, stats


def _expanded(packed):
    base = packed[:, 3]
    expected = {k: np.column_stack((base, packed[:, i])) for i, k in enumerate(design.CODES[:3])}
    expected.update(ARbase=base, ARq=expected["AR"][:, :528],
                    ARr=np.column_stack((base, packed[:, 0, 192:])), ARoff=base[:, :0])
    return expected


def test_registered_programs_reuse_ac_and_al_sources():
    assert design.NAMES == ("AR", "ARwithin", "ARshift", "ARbase", "ARq", "ARr", "ARoff")
    assert list(map(design.width, design.NAMES)) == [672, 672, 672, 336, 528, 480, 0]
    assert design.source("ARoff") == design.cross_design.source("AC")
    assert design.source("ARbase") == design.warp_design.source("AL")
    with pytest.raises(ValueError, match="Unregistered"):
        design.source("ARsame")


@pytest.mark.parametrize("name", design.NAMES)
def test_cpu_programs_match_packed_codes_old_features_and_irel(sample, name):
    waves, dictionary, old, names, packed, valid, _ = sample
    expected = _expanded(packed)[name]
    with threadpool_limits(1), _modules(_compile("inference.py", design.source(name))) as mod:
        inf = mod.inference
        y = inf.features_batch(waves, dictionary)
        assert y.shape == (3, 4310+design.width(name))
        assert len(set(inf.FEATURE_NAMES)) == y.shape[1]
        assert inf.FEATURE_NAMES[:3671]+inf.FEATURE_NAMES[-639:] == names
        kept = np.column_stack((y[:, :3671], y[:, -639:]))
        np.testing.assert_array_equal(kept.view(np.uint64), old.view(np.uint64))
        np.testing.assert_array_equal(y[:, 3671:-639].view(np.uint64), expected.view(np.uint64))
        np.testing.assert_array_equal(inf.features(waves[0], dictionary), y[0])
        assert not y[~valid, 3671:-639].any()


def test_irel_reference_must_match_byte_for_byte(sample):
    waves, _, old, *_ = sample
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AR"))) as mod:
        ref = old[:, -639:].copy()
        for bad in (ref[:, 1:], ref.astype(np.float32), ref*np.nan):
            with pytest.raises(ValueError, match="reference"):
                design.encode(mod.inference, waves, bad)
        for index, message in ((0, "prefix"), (-1, "suffix")):
            changed = ref.copy()
            changed[0, index] += .01
            with pytest.raises(ValueError, match=message):
                design.encode(mod.inference, waves, changed)
        ref[-1, -1] = -0.
        with pytest.raises(ValueError, match="suffix"):
            design.encode(mod.inference, waves, ref)


@pytest.fixture
def shard(tmp_path, monkeypatch, sample):
    _, _, _, _, packed, valid, stats = sample
    monkeypatch.setattr(design, "CACHE", tmp_path)
    monkeypatch.setattr(design, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(design, "_inputs", lambda: {"reconstruction2": True})
    monkeypatch.setattr(design.p_shards, "_manifest", lambda fold: {"sample": 1})
    monkeypatch.setattr(design.cross_design, "_training", lambda fold: {"0": "a"})
    monkeypatch.setattr(design.observe, "chunks", lambda fold: [("sample", np.arange(3))])
    path = tmp_path / "sample.npz"

    def save(change=None):
        data = dict(rows=np.arange(3), valid=valid.copy(), codes=packed.copy(), stats=stats.copy())
        lock = dict(inputs=design._inputs(), training={"0": "a"})
        if change:
            change(data, lock)
        np.savez(path, **data)
        lock.setdefault("hashes", {"sample": design.observe.digest(path)})
        design.MANIFEST.write_text(json.dumps(lock), encoding="utf-8")

    save()
    return np.zeros(3, dtype=np.uint8), save


def test_shard_expands_all_arms_from_single_al_prefix(shard, sample):
    fold, _ = shard
    _, _, _, _, packed, valid, stats = sample
    for held in ((0,), (1, 3)):
        arms = design.load(held, fold)
        assert tuple(arms) == design.NAMES
        for name, expected in _expanded(packed).items():
            np.testing.assert_array_equal(arms[name].view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(design.support(fold), valid)
    np.testing.assert_array_equal(design.diagnostics(fold), stats)


@pytest.mark.parametrize("drift", [
    "digest", "manifest", "training", "inputs", "order", "support", "no_beats", "nan", "large",
    "within", "shift", "terminal", "prediction2", "reconstruction2", "prediction_norm", "reconstruction_norm", "raw_prediction2", "raw_reconstruction2", "fallback", "beats", "norm", "target", "actual", "delta",
])
def test_shard_drift_rejected_even_with_refreshed_digest(shard, drift):
    fold, save = shard

    def change(data, lock):
        v, s = data["codes"], data["stats"]
        if drift == "digest":
            lock["hashes"] = {"sample": "tampered"}
        elif drift == "manifest":
            lock["other"] = 1
        elif drift == "training":
            lock["training"]["0"] = "b"
        elif drift == "inputs":
            lock["inputs"]["reconstruction2"] = False
        elif drift == "order":
            data["rows"] = data["rows"][::-1]
        elif drift == "support":
            data["valid"] = data["valid"].astype(int)
        elif drift == "no_beats":
            v[-1, 3, -1] = .1
        elif drift == "nan":
            v[0, 3, 0] = np.nan
        elif drift == "large":
            v[0, 3, 0] = 1.
        elif drift == "within":
            v[0, 1, 0] += .05
        elif drift == "shift":
            v[0, 2, [6, 174]] = v[0, 2, [174, 6]]
        elif drift == "terminal":
            v[0, 2, -1] *= -1.
        else:
            field = {"fallback": 1, "beats": 0, "norm": 2, "target": 3, "actual": 4, "delta": 5,
                     "prediction2": 6, "reconstruction2": 7, "prediction_norm": 8,
                     "reconstruction_norm": 9, "raw_prediction2": 10, "raw_reconstruction2": 11}[drift]
            s[0, 0, 1, field] += .01

    save(change)
    with pytest.raises(ValueError, match="AR"):
        design.load((0,), fold)


@pytest.mark.parametrize("drift", [None, "i", "al", "prefix", "order", "support"])
def test_extraction_checks_original_al_prefix_and_irel_before_saving(tmp_path, monkeypatch, sample, drift):
    waves, _, old, _, packed, valid, stats = sample
    monkeypatch.setattr(design, "CACHE", tmp_path / "ar")
    monkeypatch.setattr(design, "I_DIR", tmp_path / "i")
    monkeypatch.setattr(design.warp_design, "CACHE", tmp_path / "al")
    monkeypatch.setattr(design.observe, "raw_data", lambda: waves)
    ref = design.I_DIR / "test.npz"
    al = design.warp_design.CACHE / "test.npz"
    rows = np.arange(len(waves))
    baseline = packed[:, 3:4].copy()
    if drift == "prefix":
        baseline[-1, 0, 0] = -0.
    design.observe.save(ref, Irel=old[:, -639:])
    design.observe.save(al, codes=baseline, valid=~valid if drift == "support" else valid,
                        rows=rows[::-1] if drift == "order" else rows)
    job = ("test", rows, "bad" if drift == "i" else design.observe.digest(ref),
           "bad" if drift == "al" else design.observe.digest(al))
    output = design.CACHE / "test.npz"
    if drift:
        with pytest.raises(ValueError, match="Irel|AL"):
            design._part(job)
        assert not output.exists()
        return
    key, digest = design._part(job)
    assert key == "test" and digest == design.observe.digest(output)
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["stats"], stats)
        np.testing.assert_array_equal(data["codes"], packed)
