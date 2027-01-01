from hashlib import sha256
import json
import os
import sys

import numpy as np
import pytest

from harness.metrics import SUPERCLASS_NAMES, evaluate_multilabel_predictions, tune_thresholds_f1
from scripts import family_summary as family
from scripts.compare_runs import write_pair
from scripts.record_run import register


@pytest.fixture(scope="module")
def runs():
    y = np.array([
        [0, 1, 0, 1, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 1],
    ], dtype=np.uint8)
    seed = np.where(y, .9, .1)
    seed[0, 1], seed[1, 1], seed[2, 2] = .04, .95, .95
    seed[1, 2], seed[3, 0], seed[2, 4] = .5, .04, .04
    # Both repair MI on row 0. They repair different labels on the same row 2.
    a, b = seed.copy(), seed.copy()
    a[0, 1], a[2, 2], a[3, 3] = .9, .1, .95
    b[0, 1], b[2, 4], b[4, 4] = .9, .9, .95
    result = {}
    for name, p in (("seed_v0", seed), ("F2", a), ("F3", b)):
        t = tune_thresholds_f1(y, p)
        report = {
            "n": len(y), "classes": list(SUPERCLASS_NAMES), "split": "dev",
            "label_order_sha256": {"fit": family.FIT_SHA, "dev": sha256(y.tobytes()).hexdigest()},
            "dev_probability_sha256": sha256(p.astype("<f8").tobytes()).hexdigest(),
            "metrics": evaluate_multilabel_predictions(y, p, t),
            "fit_loo": {"macro_auroc": .7}, "weights_sha256": sha256(name.encode()).hexdigest(),
            "deployment_bytes": 1024, "cpu_p95_ms": 1.1,
        }
        result[name] = family.Run(report, y, p, t)
    return result


@pytest.fixture
def registered(tmp_path, runs, monkeypatch):
    monkeypatch.setattr(family, "DEV_N", len(runs["seed_v0"].y))
    monkeypatch.setattr(family, "DEV_SHA", sha256(runs["seed_v0"].y.tobytes()).hexdigest())
    for name, run in runs.items():
        directory = tmp_path / "results" / "cache" / name
        directory.mkdir(parents=True)
        np.savez(directory / "dev.npz", y=run.y, p=run.p)
        np.save(directory / "thresholds.npy", run.thresholds)
        register(tmp_path / "arena", name, "", "synthetic", run.report)
    return tmp_path


def test_cli_matches_original_ledgers_and_skips_existing_files(registered, runs, monkeypatch):
    arena = registered / "arena"
    folder = arena / "comparisons"
    write_pair(arena, "seed_v0", "F2", runs["seed_v0"], runs["F2"])
    old = folder / "seed_v0_to_F2.json"
    os.utime(old, (1000, 1000))
    original = old.stat().st_mtime_ns
    monkeypatch.setattr(family, "ROOT", registered)
    monkeypatch.setattr(sys, "argv", ["family_summary.py", *runs])
    family.main()
    assert old.stat().st_mtime_ns == original
    assert {p.name for p in folder.iterdir()} == {
        "seed_v0_to_F2.json", "seed_v0_to_F3.json", "F2_to_F3.json",
    }
    expected = write_pair(registered / "expected", "F2", "F3", runs["F2"], runs["F3"])
    assert json.loads((folder / "F2_to_F3.json").read_text(encoding="utf-8")) == expected
    output = arena / "family_summary.md"
    text = output.read_text(encoding="utf-8")
    assert "30 个记录与标签" in text
    assert "调阈值 5 个，固定 0.5 时 6 个" in text
    assert "2 / 2 / 2（+0） | 2 / 2 / 3（+0） | 1 / 1 / 1 | 1 / 1 / 1" in text
    assert "| F2 | CD + NORM | 12 | 0 / 1 / 1（-1）" in text
    assert "| F3 | HYP | 6 | 1 / 1 / 0（+0）" in text
    assert "| seed_v0 | 调阈值 | 1/2 | 1/2 | 1/1 | 0/1 |" in text
    assert "| seed_v0 | 0.5 | 1/2 | 1/2 | 1/1 | 1/1 |" in text
    assert "| F2 | 调阈值 | 1/2 | 0/2 | 0/1 | 0/1 |" in text
    assert "python -B -m scripts.family_summary seed_v0 F2 F3" in text
    paths = [output, *folder.iterdir()]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    family.main()
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_conflicting_last_pair_prevents_all_writes(registered, runs):
    arena = registered / "arena"
    (arena / "comparisons").mkdir()
    last = arena / "comparisons" / "F2_to_F3.json"
    last.write_bytes(b"{}")
    output = arena / "family_summary.md"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="Conflicting comparison"):
        family.summarize(registered, list(runs))
    assert list(last.parent.iterdir()) == [last]
    assert last.read_bytes() == b"{}"
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("key", [
    "split", "classes", "n", "fit_digest", "dev_digest", "p_digest", "metrics",
    "order", "p_range", "p_shape", "p_nan", "t_shape", "t_inf", "t_changed",
])
def test_rejects_tampering_before_writing(registered, runs, key):
    arena = registered / "arena"
    cache = registered / "results" / "cache" / "F3"
    path = arena / "F3" / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    _, y, p, t = runs["F3"]
    if key in ("split", "classes", "n"):
        report[key] = {"split": "fit", "classes": list(reversed(SUPERCLASS_NAMES)), "n": 5}[key]
    elif key in ("fit_digest", "dev_digest"):
        report["label_order_sha256"][key[:3]] = "0" * 64
    elif key == "p_digest":
        report["dev_probability_sha256"] = "0" * 64
    elif key == "metrics":
        report["metrics"]["threshold_free"]["macro_auroc"] = .123
    elif key == "order":
        np.savez(cache / "dev.npz", y=y[::-1], p=p)
    elif key.startswith("p_"):
        changed = p.copy()
        if key == "p_shape":
            changed = changed.T
        else:
            changed[0, 0] = np.nan if key == "p_nan" else 1.1
        report["dev_probability_sha256"] = sha256(changed.astype("<f8").tobytes()).hexdigest()
        np.savez(cache / "dev.npz", y=y, p=changed)
    else:
        changed = t.copy()
        if key == "t_shape":
            changed = changed[None, :]
        else:
            changed[0] = np.inf if key == "t_inf" else .2
        np.save(cache / "thresholds.npy", changed)
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        family.summarize(registered, list(runs))
    assert not (arena / "family_summary.md").exists()
    assert not (arena / "comparisons").exists()


@pytest.mark.parametrize("names", [
    ["seed_v0"], ["F2", "F3"], ["seed_v0", "../F2"], ["seed_v0", "F2", "f2"],
])
def test_invalid_names_fail_before_reading(tmp_path, names):
    with pytest.raises(ValueError, match="seed_v0"):
        family.summarize(tmp_path, names)
