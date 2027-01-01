"""Fit deployment audit with synthetic source, artifacts and interleaved folds."""

import json

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_info

from harness.audit_rules import PolicyViolation
from harness.evaluate_policy import _npy, _pack
from scripts.next_hl import deploy


_SOURCE = b"""
from scipy.special import expit

class Predictor:
    def __init__(self, params):
        self.params = params

    def predict_proba(self, row):
        p = self.params
        assert not row.flags.writeable
        value = float(row[0, 0]) + p["marker"][0]
        return expit((value * p["coef"][0] + p["bias"]) * p["slope"] + p["offset"])
"""


def _source(name):
    if name == "X":
        return _SOURCE.replace(b'p["marker"][0]', b'0.')
    return _SOURCE


def _setup(monkeypatch, tmp_path, phase, *, folds=(0, 1), only_a=False):
    # Keep real assets and all project caches out of this test, including
    # source drift checks that normally use the registered T metadata.
    monkeypatch.setattr(deploy, "FOLDS", folds)
    monkeypatch.setattr(deploy, "PUBLIC", tmp_path)
    monkeypatch.setattr(deploy, "OOF", tmp_path / "oof")
    monkeypatch.setattr(deploy.blocks, "inference", _source)
    if only_a:
        monkeypatch.setitem(deploy.PHASES, phase, ("A",))
    n = 41
    fold = np.tile(folds, n)
    wave = np.linspace(-.4, .5, len(fold), dtype=np.float32)
    raw = np.broadcast_to(wave[:, None, None], (len(fold), 12, 5000))
    dictionaries = {str(i): {"marker": np.array([.3 + i])} for i in folds}
    verified = []
    monkeypatch.setattr(deploy.observe, "verify_raw", lambda: verified.append(True))
    monkeypatch.setattr(deploy.observe, "index", lambda: (None, fold))
    monkeypatch.setattr(deploy.observe, "raw_data", lambda: raw)
    monkeypatch.setattr(deploy.observe, "dictionaries", lambda: dictionaries)
    artifacts = {}
    for base in deploy.PHASES[phase]:
        variants = (base, base + "_joint") if base[0] in "ABCD" else (base,)
        for name in variants:
            folder = deploy.OOF / name
            folder.mkdir(parents=True)
            for i in folds:
                # Fold 0 differs only in the calibration offset. Even changes
                # below the probability tolerance must trigger a new prediction.
                delta = 1e-11 if name.endswith("_joint") and i == 0 else 0.
                head = dict(coef=np.arange(1., 6.)[None, :] / 5, bias=np.arange(5) / 10.,
                            slope=np.linspace(.5, 1.5, 5), offset=np.full(5, -.5 + delta))
                d = {} if base == "X" else dictionaries[str(i)]
                values = wave[fold == i, None].astype(float) + (0. if base == "X" else d["marker"][0])
                prob = expit((values * head["coef"] + head["bias"]) * head["slope"] + head["offset"])
                np.savez(folder / f"{i}.npz", **head, prob=prob, scores=prob, inner_auc=np.arange(6))
                artifacts[name, i] = _pack({**d, **head})
    return raw, fold, verified, artifacts


@pytest.mark.parametrize("phase,names", [
    ("first", "T A A0 B B0 E F A_joint A0_joint B_joint B0_joint"),
    ("second", "C C0 D D0 D1 X C_joint C0_joint D_joint D0_joint D1_joint"),
])
def test_harness_sampling_artifact_size_and_exact_reuse(phase, names, monkeypatch, tmp_path):
    raw, fold, verified, artifacts = _setup(monkeypatch, tmp_path, phase, folds=tuple(range(5)))
    seen = []
    predict = deploy._predict

    def traced(source, packed, x):
        assert verified and all(p["num_threads"] == 1 for p in threadpool_info())
        assert x.shape == (32, 12, 5000)
        seen.append(x[:, 0, 0].copy())
        return predict(source, packed, x)

    monkeypatch.setattr(deploy, "_predict", traced)
    result = deploy.run(phase)
    target = tmp_path / f"deploy_{phase}.json"
    assert json.loads(target.read_bytes()) == result
    assert [p for p in tmp_path.iterdir() if p.is_file()] == [target]
    assert result["split"] == "fit" and result["reverse_order_bitwise_equal"]
    assert result["threshold_placeholders"] == [.5] * 5
    assert result["atol"] == result["rtol"] == 2e-10
    assert set(result["arms"]) == set(names.split())
    for i in range(5):
        held = raw[fold == i, 0, 0]
        ref = held[np.linspace(0, len(held) - 1, 32, dtype=int)]
        count = len(names.split()) if i == 0 else len(deploy.PHASES[phase])
        assert sum(np.array_equal(ref, x) for x in seen) == count
    for name, arm in result["arms"].items():
        assert arm["max_absolute_error"] < 1e-14
        assert len(arm["folds"]) == 5
        assert arm["mean_cpu_p95_ms"] == pytest.approx(np.mean([r["cpu_p95_ms"] for r in arm["folds"]]))
        assert arm["max_deployment_bytes"] == max(r["deployment_bytes"] for r in arm["folds"])
        for i, row in enumerate(arm["folds"]):
            assert row["n"] == 32 and row["outer"] == i and row["cpu_p95_ms"] > 0.
            assert row["inference_bytes"] == len(_source(name))
            assert row["weights_bytes"] == len(artifacts[name, i])
            assert row["thresholds_bytes"] == len(_npy(np.full(5, .5)))
            assert row["deployment_bytes"] == sum(row[k + "_bytes"] for k in ("inference", "weights", "thresholds"))
            if name.endswith("_joint") and i != 0:
                base = name.removesuffix("_joint")
                assert row["reused_from"] == base
                assert row["cpu_p95_ms"] == result["arms"][base]["folds"][i]["cpu_p95_ms"]
            else:
                assert row["reused_from"] is None
            assert not {"prob", "coef", "scores", "indices", "y"}.intersection(row)


def _change_joint(field, change):
    path = deploy.OOF / "A_joint/1.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data[field] = change(data[field])
    np.savez(path, **data)


@pytest.mark.parametrize("field,change,error", [
    ("prob", lambda p: p[:-1], "Invalid held-out"),
    ("prob", lambda p: p[::-1], "probability mismatch"),
    ("prob", lambda p: p + 5e-10, "probability mismatch"),
    ("prob", lambda p: np.full_like(p, np.nan), "Invalid held-out"),
    ("slope", lambda p: -p, "Invalid head"),
])
def test_invalid_joint_or_wrong_cache_fails_before_publication(field, change, error, monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, "first", folds=(1,), only_a=True)
    _change_joint(field, change)
    with pytest.raises(ValueError, match=error):
        deploy.run("first")
    assert not (tmp_path / "deploy_first.json").exists()


def test_reuse_still_checks_own_tolerated_probability_difference(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, "first", folds=(1,), only_a=True)
    _change_joint("prob", lambda p: p + 1e-10)
    report = deploy.run("first")["arms"]
    assert report["A_joint"]["max_absolute_error"] == pytest.approx(1e-10, abs=1e-15)
    assert report["A"]["max_absolute_error"] < 1e-14


def test_guard_rejects_order_dependent_source(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, "first", folds=(1,), only_a=True)
    source = _SOURCE.replace(b"self.params = params", b"self.params = params\n        self.count = 0")
    source = source.replace(b"value = float", b"self.count += 1\n        value = self.count * .01 + float")
    monkeypatch.setattr(deploy.blocks, "inference", lambda _: source)
    with pytest.raises(PolicyViolation, match="order-dependent"):
        deploy.run("first")
    assert not (tmp_path / "deploy_first.json").exists()
