"""Only synthetic waveforms, fold grids and disposable numeric packages."""

from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _pack, _unpack
from policies.candidates.T.builder import sources
from policies.seed_v0.training import _calibrate
from scripts.next_hl import constraint_prune
from scripts.next_hl import constraint_refit as r


@pytest.fixture(autouse=True)
def synthetic_only(monkeypatch):
    # Construct the inference sources directly, without opening any run.
    monkeypatch.setattr(r.observe, "t_sources", sources)
    monkeypatch.setattr(r.blocks, "t_sources", sources)


def test_equal_fold_selection_tie_and_single_grid_calibration():
    # Four small folds win on the final cell, the largest fold prefers cell 1.
    paths, targets = [], []
    for i, n in enumerate((4, 6, 8, 10, 40)):
        y = np.tile((np.arange(n) % 2)[:, None], (1, 5))
        s = np.zeros((6, n, 5))
        s[0] = s[4] = y * (1 if i < 4 else -.01)
        s[5] = 2 + s[0]
        s[1] = y * (0 if i < 4 else 1)
        paths.append(s)
        targets.append(y)
    row, slope, offset = r._choose(paths, targets)
    assert row["grid_macro_auroc"] == [.8, .6, .5, .5, .8, .8]
    assert row["best"] == 5 and row["chosen"] == [100., 10.]
    expected = _calibrate(np.vstack([s[5] for s in paths]), np.vstack(targets))
    np.testing.assert_array_equal((slope, offset), expected)
    with pytest.raises(ValueError, match="five"):
        r._choose(paths[:4], targets[:4])
    with pytest.raises(ValueError, match="calibration"):
        r._choose([np.zeros_like(s) for s in paths], targets)


def test_grid_requires_reconstructible_scores_and_exact_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(r.nested, "GRID", tmp_path)
    x = np.arange(12.).reshape(4, 3)
    z = np.zeros((4, 639))
    w, b = np.zeros((6, 642, 5)), np.zeros((6, 5))
    scores = np.zeros((6, 4, 5))
    path = tmp_path / "K/1.npz"
    r.observe.save(path, v1=scores, coef=w, bias=b)
    assert r._grid("K", 1, x, z)[1] == 0.
    scores[0, 0, 0] = .01
    r.observe.save(path, v1=scores, coef=w, bias=b)
    with pytest.raises(ValueError, match="held-out grid"):
        r._grid("K", 1, x, z)
    w[0, -1, 0] = 1e-20
    r.observe.save(path, v1=np.zeros_like(scores), coef=w, bias=b)
    with pytest.raises(ValueError, match="forbidden"):
        r._grid("K", 1, x, z)


def test_rejects_wrong_winner_before_reading_training_inputs(monkeypatch):
    monkeypatch.setattr(constraint_prune, "validated_winner", lambda: "J")
    monkeypatch.setattr(r.constraint, "audited_inputs", lambda _: pytest.fail("Read inputs before qualification"))
    with pytest.raises(ValueError, match="qualified K"):
        r.run()
    with pytest.raises(ValueError, match="Unregistered"):
        r.load("Kall")


def test_synthetic_refit_roundtrip_and_tamper_detection(tmp_path, monkeypatch):
    n = 10
    rng = np.random.default_rng(231)
    raw = rng.normal(0., .2, size=(n, 12, 5000)).astype(np.float32)
    fold = np.repeat(np.arange(5, dtype=np.uint8), 2)
    y = (np.arange(n)[:, None] + np.arange(5)[None, :]) % 2
    np.save(tmp_path / "raw.npy", raw)
    raw = np.load(tmp_path / "raw.npy", allow_pickle=False, mmap_mode="r")
    for obj, field, value in (
        (constraint_prune, "validated_winner", lambda: "K"),
        (r, "N", n), (r.deploy, "SAMPLE", 2), (r, "DIRECTORY", tmp_path / "packed"),
        (r, "REPORT", tmp_path / "constraint_refit.json"), (r.c_cube, "PUBLIC", tmp_path),
        (r.observe, "index", lambda: (y, fold)), (r.observe, "raw_data", lambda: raw),
        (r.observe, "OBS", tmp_path / "obs"), (r.nested, "GRID", tmp_path / "grid"),
        (r, "ProcessPoolExecutor", lambda _: nullcontext(SimpleNamespace(map=map))),
    ):
        monkeypatch.setattr(obj, field, value)
    with threadpool_limits(1):
        additions = r.blocks.extract("I", raw)
        for key, ids in r.observe.chunks(fold):
            with r.observe.package() as mod:
                fixed = r.observe.encode(mod.inference, raw[ids], {})["fixed"]
            r.observe.save(r.observe.OBS / (key + ".npz"), fixed=fixed)
    monkeypatch.setattr(r.constraint, "audited_inputs", lambda prune: additions["Irel"])
    # This synthetic fold-local design makes calibration scores explicit.
    # It must never be reused as the full fit matrix.
    held = np.zeros((n, r.T_WIDTH))
    held[:, :5] = y
    monkeypatch.setattr(r.nested, "t_matrix", lambda groups, fold: held)
    for name, block in r.ARMS.items():
        w = np.zeros((6, r.T_WIDTH + additions[block].shape[1], 5))
        w[:, :5] = np.eye(5)
        for i in r.FOLDS:
            s = np.tile(y[fold == i], (6, 1, 1)).astype(float)
            r.observe.save(r.nested.GRID / name / f"{i}.npz", coef=w, bias=np.zeros((6, 5)), **{f"v{i}": s})
    report = r.run()
    assert report == json.loads(r.REPORT.read_bytes())
    assert report["t_matrix_sha256"] != r._digest(held)
    assert report["n"] == n and report["winner"] == "K" and report["fixed_columns_match"]
    for name, block in r.ARMS.items():
        source, packed = r.load(name)
        row = report["arms"][name]
        assert row["chosen"] == [100., 10.]
        assert row["weights_sha256"] == sha256(packed).hexdigest()
        assert row["inference_sha256"] == sha256(source).hexdigest()
        assert row["deployment_bytes"] == len(packed) + len(source) + row["thresholds_bytes"]
        assert row["width"] == r.T_WIDTH + additions[block].shape[1]
        assert row["max_normal_error"] < 1e-8 and row["max_probability_error"] < 1e-10
        assert row["sample"] == 2 and row["reverse_order_bitwise_equal"]
    r._weights("Kpruned").write_bytes(packed + b"x")
    with pytest.raises(ValueError, match="changed"):
        r.load("Kpruned")
    bad = _unpack(packed)
    bad["coef"] = bad["coef"].copy()
    bad["coef"][-1, 1] = 1e-20
    packed = _pack(bad)
    r._weights("Kpruned").write_bytes(packed)
    report["arms"]["Kpruned"]["weights_sha256"] = sha256(packed).hexdigest()
    r.REPORT.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="parameters"):
        r.load("Kpruned")
