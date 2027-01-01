"""The analysis command must never need a live vault, seal or reference file."""

from hashlib import sha256
import json

import numpy as np
import pytest

from harness import metrics, seal
from scripts import frozen_run, phase5_analysis as analysis
from scripts.family_summary import Run
from scripts.reference_pairs import HYBRID, OPT12, OPT24, OPT36


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    selected, cache = root / "policies/selected", root / "results/cache/T"
    monkeypatch.setattr(analysis, "ROOT", root)
    monkeypatch.setattr(analysis, "_MYCAD", root / "synthetic_mycad")
    monkeypatch.setattr(seal, "SELECTED", selected)
    monkeypatch.setattr(frozen_run, "ROOT", root)
    (selected / "choice").mkdir(parents=True)
    cache.mkdir(parents=True)
    result = frozen_run._synthetic()
    y, p = result.targets[:2146], result.probabilities[:2146]
    result.thresholds[:] = metrics.tune_thresholds_f1(y, p)
    (cache / "inference.py").write_bytes(b"x")
    (cache / "weights.npz").write_bytes(b"y")
    np.save(cache / "thresholds.npy", result.thresholds, allow_pickle=False)
    (selected / "freeze.md").write_bytes(b"Synthetic")
    for file in cache.iterdir():
        (selected / "choice" / file.name).write_bytes(file.read_bytes())
    (selected / "seal.sha256").write_bytes("".join(
        f"{sha256((selected / name).read_bytes()).hexdigest()}  {name}\n" for name in seal.PAYLOAD
    ).encode("ascii"))
    digest = seal.require_seal()
    seal.claim_test_once(digest)
    result.summary.update(
        seal_digest=digest,
        metrics=metrics.evaluate_multilabel_predictions(result.targets, result.probabilities,
                                                         result.thresholds),
        private_rows=[1234],  # Unrecognized fields must never reach stdout.
    )
    path = frozen_run._destination()
    path.parent.mkdir()
    frozen_run._capture(path, digest, lambda: result)
    dev = Run(dict(result.summary), y, p, result.thresholds.copy())

    def registered(location, name):
        assert location == root and name == "T"
        return dev

    monkeypatch.setattr(analysis, "checked_run", registered)
    return dev, result


def _summary():
    models = {}
    for key, mode in ((OPT12, "12"), (OPT24, "24"), (OPT36, "36"), (HYBRID, "36+12+24_hybrid")):
        models[key] = {
            "key": key, "lead_mode": mode, "mask_mode": "beat_aligned", "split_mode": "ptbxl_strat_fold",
            "enc_in": 36 if key == HYBRID else int(mode),
            "family": "opt_hybrid_fusion" if key == HYBRID else "opt",
        }
    return {
        "splits": {"ptbxl_strat_fold": {"train": 17072, "val": 2146, "test": 2155}},
        "class_names": list(metrics.SUPERCLASS_NAMES), "models": models,
    }


def test_cli_verifies_only_official_members_and_releases_aggregates(workspace, monkeypatch, capsys):
    dev, result = workspace
    base = analysis._MYCAD
    source = {}
    for name in analysis._REVIEWED:
        (base / name).parent.mkdir(parents=True)
        (base / name).write_bytes(name.encode())
        source[name] = sha256(name.encode()).hexdigest()
    monkeypatch.setattr(analysis, "_REVIEWED", source)
    summary = _summary()
    archive = {"fold10__y_val_true": dev.y.astype(np.int8),
               "fold10__y_test_true": result.targets.astype(np.int8)}
    pv, pt = dev.p.astype(np.float32), result.probabilities.astype(np.float32)
    thresholds = metrics.tune_thresholds_f1(dev.y, pv)
    scores = metrics.evaluate_multilabel_predictions(result.targets, pt, thresholds)
    for key, model in summary["models"].items():
        model["test"] = scores
        archive[key + "__y_val_prob"] = pv
        archive[key + "__y_test_prob"] = pt
        archive[key + "__val_tuned_thr"] = thresholds.astype(np.float32)
    summary["models"][HYBRID]["fusion_weights_per_class"] = {
        c: {"w_36": 1., "w_12": 0., "w_24": 0.} for c in metrics.SUPERCLASS_NAMES
    }
    (base / analysis._ARCHIVE).parent.mkdir(parents=True)
    (base / analysis._SUMMARY).parent.mkdir(parents=True)
    np.savez(base / analysis._ARCHIVE, **archive)
    (base / analysis._SUMMARY).write_text(json.dumps(summary), encoding="utf-8")
    original = metrics.bootstrap_indices

    def tiny_draws(n, count, seed):
        assert (n, count, seed) == (2155, 1000, 2026)
        return original(n, 2, seed)

    monkeypatch.setattr(metrics, "bootstrap_indices", tiny_draws)
    analysis.main([])
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["historical_points_verified"] == dict.fromkeys(summary["models"], 28)
    assert report["track_b3"]["weights"] == {"hl": .5, OPT12: .5}
    assert report["frozen_summary"]["metrics"] == result.summary["metrics"]
    assert "private_rows" not in output and "y_test_prob" not in output
    assert report["sha256"] == {
        "seal.sha256": result.summary["seal_digest"], **source,
        **{k: sha256((base / k).read_bytes()).hexdigest() for k in (analysis._ARCHIVE, analysis._SUMMARY)},
    }
    scores["at_val_tuned"]["per_class"]["HYP"]["f1"] = -1
    with pytest.raises(ValueError, match="f1_vt_HYP"):
        analysis._check_points(summary["models"], report["track_a"]["references"])


@pytest.mark.parametrize("fault", ["claim", "seal", "archive", "cache", "hash", "threshold"])
def test_unverified_t_blocks_all_reference_reads(workspace, monkeypatch, fault):
    dev, result = workspace
    if fault == "claim":
        monkeypatch.setattr(frozen_run, "load_result", lambda *, expected_digest:
                            pytest.fail("Mismatched claim must block the reader"))
        (seal.SELECTED / "fold10.claim").write_bytes(seal.require_seal().encode("ascii"))
    elif fault == "seal":
        (seal.SELECTED / "freeze.md").write_bytes(b"changed")
    elif fault == "archive":
        other = analysis.ROOT / "another.npz"
        result.summary["seal_digest"] = "e" * 64
        frozen_run._capture(other, "e" * 64, lambda: result)
        monkeypatch.setattr(frozen_run, "_destination", lambda: other)
    elif fault == "cache":
        (analysis.ROOT / "results/cache/T/thresholds.npy").write_bytes(b"changed")
    elif fault == "hash":
        dev.report["weights_sha256"] = "f" * 64
    else:
        dev.thresholds[0] += .001
    read = analysis._read

    def local_only(path):
        assert analysis._MYCAD not in path.parents
        return read(path)

    monkeypatch.setattr(analysis, "_read", local_only)
    with pytest.raises((PermissionError, ValueError)):
        analysis.analyze()


@pytest.mark.parametrize("fault", ["counts", "class_order", "mode", "mask"])
def test_wrong_split_or_modality_rejected(fault):
    summary = _summary()
    if fault == "counts":
        summary["splits"]["ptbxl_strat_fold"]["test"] -= 1
    elif fault == "class_order":
        summary["class_names"].reverse()
    elif fault == "mode":
        summary["models"][OPT12]["split_mode"] = "stratified_seed42"
    else:
        summary["models"][OPT24]["mask_mode"] = "legacy"
    with pytest.raises(ValueError):
        analysis._check_summary(summary)
