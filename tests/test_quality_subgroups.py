"""Exercise the complete CLI on miniature, synthetic dev caches only."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from harness.metrics import SUPERCLASS_NAMES, evaluate_multilabel_predictions, tune_thresholds_f1
from scripts import family_summary as family
from scripts import quality_subgroups as groups


@pytest.fixture
def fixture_runs(tmp_path, monkeypatch):
    y = np.array([
        [0, 0, 1, 1, 0], [0, 1, 1, 0, 0], [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 1, 0, 0, 0],
    ], dtype=np.uint8)
    t = np.arange(5000) / 500
    a, b = .3 * np.cos(4 * np.pi * t), .25 * np.sin(6 * np.pi * t)
    strip = np.stack([a, b, b - a, -(a + b) / 2, a - b / 2, b - a / 2,
                      *[.2 * np.sin(20 * np.pi * t)] * 6])
    x = np.repeat(strip[None], len(y), axis=0).astype(np.float32)
    x[0, 6] = 0  # flat
    x[4, 0] += x[4, 6]  # soft attenuation from the limb-lead identities
    x.flags.writeable = False
    calls = []

    class SyntheticVault:
        def load(self, split):
            assert split == "dev"
            calls.append(split)
            return x, y

    monkeypatch.setattr(groups, "DataVault", SyntheticVault)
    monkeypatch.setattr(groups, "ROOT", tmp_path)
    monkeypatch.setattr(groups, "PROBE", 0)
    monkeypatch.setattr(family, "DEV_N", len(y))
    monkeypatch.setattr(family, "DEV_SHA", sha256(y.tobytes()).hexdigest())
    for name, positives in (("seed_v0", [.04, .9]), ("F4", [.99, .6])):
        p = np.where(y, .9, .1)
        p[:, 2] = [*positives, .3, .4, .5, .8]
        if name == "F4":
            p[2, 0] = .5  # strict threshold gives a loss at 0.5
        thresholds = tune_thresholds_f1(y, p)
        cache = tmp_path / "results" / "cache" / name
        cache.mkdir(parents=True)
        np.savez(cache / "dev.npz", y=y, p=p)
        np.save(cache / "thresholds.npy", thresholds)
        report = {
            "n": len(y), "classes": list(SUPERCLASS_NAMES), "split": "dev",
            "label_order_sha256": {"fit": family.FIT_SHA, "dev": family.DEV_SHA},
            "inference_sha256": sha256(Path(groups.seed.__file__).read_bytes()).hexdigest(),
            "dev_probability_sha256": sha256(p.astype("<f8").tobytes()).hexdigest(),
            "metrics": evaluate_multilabel_predictions(y, p, thresholds),
        }
        folder = tmp_path / "arena" / name
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return tmp_path, x, y, calls


def test_cli_quality_counts_thresholds_and_direction_reversal(fixture_runs, monkeypatch):
    root, x, y, calls = fixture_runs
    monkeypatch.setattr(sys, "argv", ["quality_subgroups.py", "F4"])
    groups.main()
    assert calls == ["dev"]
    path = root / "arena" / "F4" / "quality_groups.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["n"] == len(y) == 6
    down, full = (report["groups"][k] for k in ("downweighted", "full_weight"))
    assert (down["n"], full["n"]) == (2, 4)
    assert 0 < groups.seed.quality(x[4])["weight"][0] < 1
    assert down["classes"]["STTC"]["fixed_05"] == {
        "wins": 1, "losses": 0, "both_wrong": 0, "both_correct": 1,
    }
    assert full["classes"]["STTC"]["fixed_05"]["both_wrong"] == 1
    assert full["classes"]["NORM"]["fixed_05"]["losses"] == 1
    assert full["classes"]["NORM"]["tuned"]["losses"] == 0
    for group in (down, full):
        assert list(group["classes"]) == list(SUPERCLASS_NAMES)
        for counts in group["classes"].values():
            assert counts["positive"] + counts["negative"] == group["n"]
            for mode in ("fixed_05", "tuned"):
                assert sum(counts[mode].values()) == group["n"]
    sensitivity = report["sttc_auroc"]
    assert sensitivity["direction_changed"] is True
    assert sensitivity["all"]["delta"] == .375
    assert sensitivity["without_probe"]["delta"] == -.25
    assert sensitivity["all"]["positive_negative_pairs"] == 8
    assert sensitivity["without_probe"]["positive_negative_pairs"] == 4
    assert sensitivity["without_probe"]["n"] == 5
    assert "[" not in path.read_text(encoding="utf-8")  # no row arrays
    assert groups.summarize(root, "F4") == path
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        groups.summarize(root, "F4")
    assert path.read_text(encoding="utf-8") == "{}"


def test_degenerate_subgroups_are_explicit_and_json_safe(fixture_runs):
    root, _, y, _ = fixture_runs
    a, b = family._load(root, "seed_v0"), family._load(root, "F4")
    empty = groups._group(a, b, np.zeros(len(y), dtype=bool))
    assert empty["n"] == sum(empty["classes"]["CD"]["tuned"].values()) == 0
    one_class = groups._sttc(a, b, y[:, 2] == 0)
    assert one_class["positive_negative_pairs"] == 0
    assert one_class["baseline"] is one_class["challenger"] is one_class["delta"] is None
    json.dumps(one_class, allow_nan=False)


@pytest.mark.parametrize("problem", ["vault", "order", "probabilities", "thresholds", "quality"])
def test_refuse_mismatches_before_output(fixture_runs, problem):
    root, _, y, calls = fixture_runs
    folder = root / "results" / "cache" / "F4"
    if problem == "vault":
        y[:] = y[::-1]
    elif problem in {"order", "probabilities"}:
        with np.load(folder / "dev.npz", allow_pickle=False) as data:
            p = data["p"]
        if problem == "probabilities":
            p[0, 0] = .7
        np.savez(folder / "dev.npz", y=y[::-1] if problem == "order" else y, p=p)
    elif problem == "thresholds":
        np.save(folder / "thresholds.npy", np.ones(5))
    else:
        path = root / "arena" / "seed_v0" / "metrics.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["inference_sha256"] = "0" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        groups.summarize(root, "F4")
    assert calls == (["dev"] if problem == "vault" else [])
    assert not (root / "arena" / "F4" / "quality_groups.json").exists()
