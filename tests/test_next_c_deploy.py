"""Synthetic column, inference and fold-local replay checks for C subsets."""

from hashlib import sha256
import json

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules, _pack, _predict
from policies.candidates.T.builder import sources
from policies.candidates.next_c.features import C_FULL_NAMES
from scripts.next_hl import c_deploy as cd


def test_cube_covers_all_column_combinations_in_original_order():
    assert len(C_FULL_NAMES) == len(set(C_FULL_NAMES)) == 93
    assert C_FULL_NAMES[0] == "c.max_lead_median_area_mv_ms"
    assert {k.split(".")[-1] for k in C_FULL_NAMES[1:61]} == {
        "area0_20_mv_ms", "area20_40_mv_ms", "area40_60_mv_ms", "longest_ms", "rate20"}
    assert {k.split(".")[-1] for k in C_FULL_NAMES[61:77]} == {"balance", "drop", "transition_rate"}
    assert {k.split(".")[-1] for k in C_FULL_NAMES[77:]} == {"common_mv_ms", "sync_rate12"}
    assert set(cd.BRANCHES) == {"Ct", "Cp", "Cs", "Ctp", "Cts", "Cps"}
    for name in cd.BRANCHES:
        labels = "t" * 60 + "p" * 16 + "s" * 16
        expected = [0] + [i for i, factor in enumerate(labels, 1) if factor in name]
        assert cd.columns(name) == expected
    for name in ("C", "C0", "Cst", "Cps_joint"):
        with pytest.raises(ValueError):
            cd.columns(name)


def test_generated_subsets_match_full_batch_and_single_record_scores(monkeypatch):
    monkeypatch.setattr(cd.blocks, "t_sources", sources)
    full = cd.blocks.inference("C")
    t = np.arange(5000) * 2 % 1000 - 500
    r = np.linspace(.2, 1.3, 12)[:, None]
    q = np.linspace(.6, .08, 12)[:, None]
    signal = (r * np.exp(-.5 * (t / 10) ** 2) - q * np.exp(-.5 * ((t + 32) / 11) ** 2)
              - q * np.exp(-.5 * ((t - 29) / 8) ** 2))
    x = np.stack((signal, signal * .6, -signal)).astype(np.float32)
    dictionary = dict(pca_mean=np.zeros(91), pca_whitening=np.zeros((91, 16)),
                      gmm_priors=np.full(24, 1 / 24), gmm_means=np.zeros((24, 16)), gmm_vars=np.ones((24, 16)))
    with threadpool_limits(1):
        with _modules(_compile("inference.py", full)) as package:
            reference = package.inference.features_batch(x, dictionary)
            names = package.inference.FEATURE_NAMES
        assert reference.shape == (3, 1895 + 93)
        assert all(reference[:, 1895 + start:1895 + stop].any()
                   for start, stop in ((0, 1), (1, 61), (61, 77), (77, 93)))
        for branch in cd.BRANCHES:
            idx = list(range(1895)) + [1895 + i for i in cd.columns(branch)]
            inference = _compile("inference.py", cd.inference(branch, full))
            with _modules(inference) as package:
                assert package.inference.FEATURE_NAMES == tuple(names[i] for i in idx)
                got = package.inference.features_batch(x, dictionary)
            np.testing.assert_array_equal(got, reference[:, idx])
            coef = np.zeros((len(idx), 5))
            coef[1895:] = np.arange((len(idx) - 1895) * 5).reshape(-1, 5) * 1e-6
            packed = _pack(dict(**dictionary, coef=coef, bias=np.zeros(5), slope=np.ones(5), offset=np.zeros(5)))
            predicted, p95 = _predict(inference, packed, x)
            np.testing.assert_allclose(predicted, expit(reference[:, idx] @ coef), atol=1e-13, rtol=1e-13)
            assert p95 > 0


_FAST = b"""
import numpy as np
from scipy.special import expit

FEATURE_NAMES = ()
FEATURE_NAMES += tuple("C." + str(i) for i in range(93))

def block_C(strip):
    return (np.arange(93) + strip[0, 0],)

class Predictor:
    def __init__(self, params):
        self.params = params
        assert len(FEATURE_NAMES) == len(params["coef"])

    def predict_proba(self, strip):
        p = self.params
        z = block_C(strip)[0][:93]
        return expit((z @ p["coef"] + p["bias"] + p["local"]) * p["slope"] + p["offset"])
"""


def _synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "PUBLIC", tmp_path)
    monkeypatch.setattr(cd.deploy, "OOF", tmp_path / "oof")
    monkeypatch.setattr(cd.blocks, "inference", lambda name: _FAST if name == "C" else b"old-control")
    reference = {name: dict(inference_sha256=sha256(cd.blocks.inference(name.removesuffix("_joint"))).hexdigest(),
                            folds=[dict(outer=i, n=32) for i in cd.FOLDS]) for name in cd.REUSED}
    prior = dict(phase="second", split="fit", cpu_threads=1, rows_per_fold=32, selection="synthetic",
                 atol=2e-10, rtol=2e-10, reverse_order_bitwise_equal=True, threshold_placeholders=[.5] * 5,
                 arms=reference)
    (tmp_path / "deploy_second.json").write_text(json.dumps(prior), encoding="utf-8")
    fold = np.tile(cd.FOLDS, 36)
    signal = np.linspace(-.9, .9, len(fold))
    raw = np.broadcast_to(signal[:, None, None], (len(fold), 12, 5000))
    ds = {str(i): {"local": np.array([i * .1])} for i in cd.FOLDS}
    monkeypatch.setattr(cd.observe, "verify_raw", lambda: None)
    monkeypatch.setattr(cd.observe, "index", lambda: (None, fold))
    monkeypatch.setattr(cd.observe, "raw_data", lambda: raw)
    monkeypatch.setattr(cd.observe, "dictionaries", lambda: ds)
    for base in cd.BRANCHES:
        idx = np.array(cd.columns(base))
        for name in (base, base + "_joint"):
            folder = cd.deploy.OOF / name
            folder.mkdir(parents=True)
            for i in cd.FOLDS:
                coef = np.full((len(idx), 5), .0001)
                offset = np.full(5, .1 if i == 1 and name != base else .0)
                expected = expit((signal[fold == i, None] + idx) @ coef + ds[str(i)]["local"] + offset)
                np.savez(folder / f"{i}.npz", coef=coef, bias=np.zeros(5), slope=np.ones(5),
                         offset=offset, prob=expected)
    return reference


def test_audit_new_subsets_only_and_reuse_matching_arms(tmp_path, monkeypatch):
    reference = _synthetic(tmp_path, monkeypatch)
    result = cd.run()
    assert json.loads((tmp_path / "c_deploy.json").read_bytes()) == result
    assert len(result["arms"]) == 16
    assert {k: result["arms"][k] for k in cd.REUSED} == reference
    for base in cd.BRANCHES:
        for suffix in ("", "_joint"):
            arm = result["arms"][base + suffix]
            assert len(arm["folds"]) == 5
            assert arm["max_absolute_error"] < 1e-13
            for i, row in enumerate(arm["folds"]):
                assert row["reused_from"] == (base if suffix and i != 1 else None)
                assert row["n"] == 32 and row["cpu_p95_ms"] > 0
                assert row["deployment_bytes"] == row["weights_bytes"] + row["inference_bytes"] + 168


def test_cached_joint_mismatch_rejected_even_with_identical_weights(tmp_path, monkeypatch):
    _synthetic(tmp_path, monkeypatch)
    path = cd.deploy.OOF / "Ct_joint/0.npz"
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    arrays["prob"][0, 0] += .001
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="probability mismatch"):
        cd.run()
    assert not (tmp_path / "c_deploy.json").exists()


def test_stale_reference_or_changed_source_refused(tmp_path, monkeypatch):
    _synthetic(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="registered deployment"):
        cd._reference(_FAST + b"\n")
    with pytest.raises(ValueError, match="occurrence"):
        cd.inference("Ct", _FAST.replace(b"[:93]", b"[:92]"))
