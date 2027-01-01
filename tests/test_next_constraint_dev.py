"""Synthetic evidence only. No real development records or registered models."""

from contextlib import closing, nullcontext
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.next_hl import constraint_dev as dev


def _synthetic():
    rng = np.random.default_rng(31)
    y = rng.integers(0, 2, (96, 5))
    y[~y.any(1), 0] = 1
    p = {name: rng.integers(0, 5, y.shape) / 4 for name in ("T", *dev.ARMS)}
    groups = np.repeat(np.arange(48), [1, 3] * 24)
    return y, p, groups


@pytest.mark.parametrize("unit", ["record", "patient"])
def test_weighted_tied_auroc_matches_literal_shared_resampling(monkeypatch, unit):
    y, p, groups = _synthetic()
    monkeypatch.setattr(dev, "DRAWS", 35)
    labels = groups if unit == "patient" else np.arange(len(y))
    weights = dev._weights(labels)
    draws = dev.metrics.bootstrap_indices(len(np.unique(labels)), 35, 2026)
    expected = {k: [] for k in p}
    for weights_i, draw in zip(weights, draws, strict=True):
        rows = np.concatenate([np.flatnonzero(labels == j) for j in draw])
        np.testing.assert_array_equal(weights_i, np.bincount(rows, minlength=len(y)))
        for k in p:
            expected[k].append(roc_auc_score(y[rows], p[k][rows]))
    for k in p:
        np.testing.assert_allclose(dev._auroc_draws(y, p[k], weights), expected[k], rtol=0, atol=2e-15)
    point = {k: roc_auc_score(y, v) for k, v in p.items()}
    report = dev._bootstrap(y, p, groups, point)
    for a, b in dev.PAIRS:
        r = report[unit][f"{a}_vs_{b}"]
        assert r["n_valid_pairs"] == 35
        assert r["delta"] == point[a] - point[b]
        np.testing.assert_allclose([r["ci95_low"], r["ci95_high"]],
                                   np.percentile(np.subtract(expected[a], expected[b]), [2.5, 97.5]),
                                   rtol=0, atol=2e-15)


def test_undefined_resamples_are_not_dropped(monkeypatch):
    monkeypatch.setattr(dev, "DRAWS", 40)
    y = np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]])
    p = {k: y.astype(float) for k in ("T", *dev.ARMS)}
    result = dev._bootstrap(y, p, np.arange(2), {k: 1. for k in p})
    for unit in ("record", "patient"):
        row = result[unit]["K_vs_T"]
        assert 0 < row["n_valid_pairs"] < 40
        assert row["ci95_low"] is row["ci95_high"] is None
    json.dumps(result, allow_nan=False)


def test_official_filter_precedes_h5_labels_and_excludes_empty_records(monkeypatch):
    y = np.eye(5, dtype=np.int64)[[1, 3, 4]]
    monkeypatch.setattr(dev, "DEV_N", len(y))
    monkeypatch.setattr(dev, "DEV_SHA", dev._check_labels(y, len(y)))
    groups = {"fit": (100, 7), "a": (19, 9), "sealed": (9, 10), "b": (7, 9),
              "empty": (120, 9), "c": (19, 9)}
    checked = []
    h5 = dict.fromkeys(groups)
    h5.update(a=y[0], b=y[1], c=y[2], empty=np.zeros(5))
    monkeypatch.setattr(dev.vault, "_groups", lambda assets, order: groups)
    monkeypatch.setattr(dev.vault, "_codebook", lambda assets: {})

    def label(group, pid, codes):
        assert group is not None
        checked.append(pid)
        return tuple(group)

    monkeypatch.setattr(dev.vault, "_label", label)
    rows, clusters = dev._records(h5, y)
    assert checked == [19, 7, 120, 19]
    assert [r[0] for r in rows] == ["a", "b", "c"]
    assert clusters.tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="labels differ"):
        dev._records(h5, y[::-1])


def test_wrong_winner_stops_before_loading_any_artifact(monkeypatch):
    from scripts.next_hl import constraint_prune, constraint_refit
    monkeypatch.setattr(constraint_prune, "validated_winner", lambda: "J")
    monkeypatch.setattr(constraint_refit, "load", lambda name: pytest.fail("unexpected refit access"))
    with pytest.raises(ValueError, match="qualified"):
        dev._artifacts()


@pytest.fixture
def trial(tmp_path, monkeypatch):
    y, p, groups = _synthetic()
    artifacts = {name: (name.encode(), b"weights") for name in dev.ARMS}
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    monkeypatch.setattr(dev, "OUTPUT", tmp_path / "aggregate.json")
    monkeypatch.setattr(dev, "CACHE", tmp_path / "private")
    monkeypatch.setattr(dev, "DEV_N", len(y))
    monkeypatch.setattr(dev, "DEV_SHA", dev._check_labels(y, len(y)))
    monkeypatch.setattr(dev, "BATCH", 35)
    monkeypatch.setattr(dev, "DRAWS", 32)
    report = tmp_path / "arena/T/metrics.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    t = SimpleNamespace(y=y, p=p["T"], thresholds=dev.metrics.tune_thresholds_f1(y, p["T"]))
    calls = []

    def baseline(root, name):
        assert name == "T" and root == tmp_path
        calls.append("T")
        return t

    def predict(name, weights, x):
        calls.append((name, int(x[0])))
        return p[name][x], 1. + int(x[0]) // dev.BATCH

    monkeypatch.setattr(dev, "_artifacts", lambda: artifacts)
    monkeypatch.setattr(dev, "checked_run", baseline)
    monkeypatch.setattr(dev, "h5py", SimpleNamespace(File=lambda path, mode: nullcontext({})))
    monkeypatch.setattr(dev, "_records", lambda h5, expected: (np.arange(len(y)), groups))
    monkeypatch.setattr(dev.vault, "_check_version", lambda assets: None)
    monkeypatch.setattr(dev.vault, "_batch", lambda h5, rows: (rows, y[rows]))
    monkeypatch.setattr(dev.evaluator, "_compile", lambda name, src: src.decode())
    monkeypatch.setattr(dev.evaluator, "_validate_split", lambda x, labels: None)
    monkeypatch.setattr(dev.evaluator, "_predict", predict)
    return SimpleNamespace(y=y, p=p, groups=groups, t=t, artifacts=artifacts, calls=calls, predict=predict)


def test_recovery_skips_committed_batches_and_never_reopens_finished_run(trial, monkeypatch, capsys):
    with pytest.raises(ValueError, match="No interrupted"):
        dev.run("resume")

    def interrupted(name, w, x):
        if name == "Kpruned":
            raise RuntimeError("interrupt")
        return trial.predict(name, w, x)

    monkeypatch.setattr(dev.evaluator, "_predict", interrupted)
    with pytest.raises(RuntimeError, match="interrupt"):
        dev.run("run")
    assert not dev.OUTPUT.exists() and trial.calls == ["T", ("K", 0)]
    monkeypatch.setattr(dev.evaluator, "_predict", trial.predict)
    with pytest.raises(ValueError, match="unfinished claim"):
        dev.run("run")
    original = trial.artifacts["K"]
    trial.artifacts["K"] = (b"changed", b"weights")
    with pytest.raises(ValueError, match="unfinished claim"):
        dev.run("resume")
    trial.artifacts["K"] = original
    dev.run("resume")
    assert capsys.readouterr().out == "Completed 3/3 batches for both registered arms\n"
    assert trial.calls == ["T", *((k, i) for i in (0, 35, 70) for k in dev.ARMS)]
    data = json.loads(dev.OUTPUT.read_bytes())
    assert data["n"] == 96 and data["patients"] == 48
    assert set(data["models"]) == set(trial.p)
    assert data["strong_dev_evidence"] is False
    for name in dev.ARMS:
        model = data["models"][name]
        assert model["mean_batch_p95_ms"] == 2. and "cpu_p95_ms" not in model
        expected = dev.metrics.tune_thresholds_f1(trial.y, trial.p[name])
        assert list(model["metrics"]["at_val_tuned"]["thresholds"].values()) == expected.tolist()
    for a, b in dev.PAIRS:
        for mode in ("fixed_05", "tuned"):
            changes = data["comparisons"][f"{a}_vs_{b}"][mode]
            pred = {name: p > (.5 if mode == "fixed_05" else dev.metrics.tune_thresholds_f1(trial.y, p))
                    for name, p in trial.p.items()}
            old, new = pred[b] != trial.y, pred[a] != trial.y
            for key, expected in (("wins", old & ~new), ("losses", ~old & new), ("both_wrong", old & new)):
                assert changes["total"][key] == expected.sum()
                assert [v[key] for v in changes["per_class"].values()] == expected.sum(0).tolist()
    with pytest.raises(FileExistsError):
        dev.run("resume")
    monkeypatch.setattr(dev, "OUTPUT", dev.OUTPUT.with_name("second.json"))
    with pytest.raises(FileExistsError):
        dev.run("run")
    assert not dev.OUTPUT.exists()


def test_interrupted_publication_uses_committed_summary_without_rescoring(trial, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(dev, "_publish", lambda content: (_ for _ in ()).throw(OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            dev.run("run")
    monkeypatch.setattr(dev, "_collect", lambda *a: pytest.fail("reopened records"))
    monkeypatch.setattr(dev, "_report", lambda *a: pytest.fail("rescored"))
    dev.run("resume")
    assert dev.OUTPUT.exists()


def test_exclusive_checkpoint_lock_and_corruption_detection(tmp_path, monkeypatch):
    path = tmp_path / "db"
    monkeypatch.setattr(dev, "OUTPUT", tmp_path / "absent")
    with closing(sqlite3.connect(path, timeout=0)) as a, closing(sqlite3.connect(path, timeout=0)) as b:
        dev._claim(a, "run", {"binding": "x"})
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            dev._claim(b, "resume", {"binding": "x"})
        a.execute("UPDATE checkpoints SET data=? WHERE name='claim'", (b"broken",))
        a.commit()
        with pytest.raises(ValueError, match="Damaged"):
            dev._get(a, "claim")


def test_registered_gate_uses_full_model_and_strict_record_bound(trial, monkeypatch):
    times = {k: np.ones(3) for k in dev.ARMS}
    trial.p["K"] = trial.y.astype(float)
    trial.p["Kpruned"] = trial.y.astype(float)
    for record_low in (0., 1e-9):
        fake = {"record": {"K_vs_T": {"ci95_low": record_low}}, "patient": {"K_vs_T": {"ci95_low": -.1}}}
        monkeypatch.setattr(dev, "_bootstrap", lambda *a: fake)
        report = dev._report(trial.y, trial.p, trial.t.thresholds, trial.groups, times)
        assert report["strong_dev_evidence"] == (record_low > 0)
    trial.p["K"] = 1. - trial.y
    report = dev._report(trial.y, trial.p, trial.t.thresholds, trial.groups, times)
    assert not report["strong_dev_evidence"]
