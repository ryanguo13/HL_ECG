"""Synthetic registrations and small local caches for the Track A frontier."""

from hashlib import sha256
import json

import numpy as np
import pytest

from harness.metrics import SUPERCLASS_NAMES, evaluate_multilabel_predictions, tune_thresholds_f1
from scripts import pareto, record_run


def _point(size, score):
    return {"deployment_bytes": size, "metrics": {"threshold_free": {"macro_auroc": score}}}


def test_frontier_uses_strict_limits_exact_scores_and_ties():
    reports = {
        "Micro": _point(15999, .7), "Boundary": _point(16000, .8),
        "B": _point(1999999, .80000000001), "A": _point(1999999, .80000000001),
        "EqualScore": _point(16001, .8), "SameSize": _point(16000, .71),
        "Large": _point(2000000, .9), "Full": _point(63999999, .95),
    }
    frontier, tiers = pareto.select(reports, "Full")
    assert frontier == ["Micro", "Boundary", "A", "B", "Large", "Full"]
    assert tiers == {"Micro": "Micro", "Compact": "A", "Full": "Full"}
    # A compact-sized champion cannot also be the Compact tier.
    _, tiers = pareto.select({k: reports[k] for k in ("Micro", "Boundary", "A")}, "A")
    assert tiers["Compact"] == "Boundary"


@pytest.mark.parametrize(("sizes", "full", "message"), [
    ((16000, 17000, 18000), "C", "Micro"),
    ((10000, 2000000, 64000000), "C", "Full"),
    ((10000, 2000000, 3000000), "C", "distinct"),
    ((10000, 9000, 20000), "A", "Full"),
    ((10000, 17000, 20000), "missing", "Full"),
    ((10000, 17000, 20000), "A", "Compact"),
])
def test_invalid_tiers_are_rejected(sizes, full, message):
    reports = {n: _point(size, score) for n, size, score in zip("ABC", sizes, (.7, .8, .9))}
    with pytest.raises(ValueError, match=message):
        pareto.select(reports, full)


def _register(root, name, size, signal):
    cache = root / "results/cache"
    run = cache / name
    source = root / "policies/seed_v0" if name == "seed_v0" else cache / "sources" / name
    source.mkdir(parents=True)
    run.mkdir(parents=True)
    rng = np.random.default_rng(84)
    y = np.tile(np.eye(5, dtype=np.uint8), (4, 1))
    p = (rng.random(y.shape) + signal * y) / (1 + signal)
    thresholds = tune_thresholds_f1(y, p)
    np.savez(run / "dev.npz", y=y, p=p)
    np.savez(run / "fit_diagnostics.npz", fit_y=y, loo_scores=p)
    np.save(run / "thresholds.npy", thresholds)
    np.savez(run / "weights.npz", coef=np.zeros((2, 5)))
    weights = (run / "weights.npz").read_bytes()
    inference = b"#" * (size - len(weights) - (run / "thresholds.npy").stat().st_size)
    (run / "inference.py").write_bytes(inference)
    (source / "inference.py").write_bytes(inference)
    (source / "training.py").write_bytes(b"# fit")
    summary = {
        "split": "dev", "n": pareto.DEV_N, "classes": list(SUPERCLASS_NAMES),
        "metrics": evaluate_multilabel_predictions(y, p, thresholds),
        "training_sha256": sha256(b"# fit").hexdigest(),
        "inference_sha256": sha256(inference).hexdigest(),
        "weights_sha256": sha256(weights).hexdigest(),
        "cpu_p95_ms": 91.25, "deployment_bytes": size,
        **{key: (run / file).stat().st_size for key, file in pareto.FILES.items()},
    }
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    report = record_run.verify(run, source)
    report["cpu_p95_ms"] = 1.212345
    record_run.register(root / "arena", name, "", "synthetic", report)
    return report


@pytest.fixture
def arena(tmp_path, monkeypatch):
    # Substitute only the two official label-order checks. Run the actual
    # verifier against small synthetic arrays, files, hashes and registrations.
    monkeypatch.setattr(record_run, "_check_labels",
                        lambda y, n: {2146: pareto.DEV_SHA, 17072: pareto.FIT_SHA}[n])
    _register(tmp_path, "seed_univariate", 15000, 0)
    _register(tmp_path, "seed_v0", 17000, .25)
    report = _register(tmp_path, "T_pruned", 23000, 1)
    record_run.register(tmp_path / "arena", "T_block", "T_pruned", "synthetic", report)
    (tmp_path / "arena/T_block/metrics.json").unlink()
    return tmp_path / "arena"


def test_report_replays_all_three_tiers_with_registered_latency(arena):
    output = pareto.summarize("T_pruned", root=arena.parent)
    assert output == arena / "pareto.md"
    body = output.read_text(encoding="utf-8")
    assert body.count("1.212345") == 3 and "91.25" not in body
    assert "T_block" not in body and "23,000" in body
    assert "python -B -m scripts.build_seed_control" in body
    assert "results/cache/sources/seed_univariate --save seed_univariate" in body
    assert "policies/seed_v0 --save seed_v0" in body
    assert "python -B -m scripts.build_round T --prune" in body
    assert "python -B -m scripts.pareto T_pruned" in body
    assert list(pareto._commands("F3_pruned"))[0] == "python -B -m scripts.build_candidate F3 --prune"


def test_dominated_lineage_is_checked_without_loading_its_cache(arena):
    original = json.loads((arena / "seed_v0/metrics.json").read_text(encoding="utf-8"))
    record_run.register(arena, "Dominated", "seed_v0", "synthetic", original)
    path = arena / "Dominated/metrics.json"
    original["metrics"]["threshold_free"]["macro_auroc"] -= 1e-12
    path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="Dominated: lineage"):
        pareto.summarize("T_pruned", root=arena.parent)
    assert not (arena / "pareto.md").exists()


@pytest.mark.parametrize("change", ["file_sizes", "thresholds", "hash", "missing"])
def test_cache_or_registration_mismatch_does_not_replace_report(arena, change):
    output = arena / "pareto.md"
    output.write_text("untouched", encoding="utf-8")
    run = arena.parent / "results/cache/seed_univariate"
    if change == "thresholds":
        np.save(run / "thresholds.npy", np.zeros(5))
    elif change == "missing":
        (run / "weights.npz").unlink()
    elif change == "hash":
        (run / "inference.py").write_bytes(b"changed")
    else:
        for path in (run / "summary.json", arena / "seed_univariate/metrics.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            data["weights_bytes"] += 1
            data["inference_bytes"] -= 1
            path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        pareto.summarize("T_pruned", root=arena.parent)
    assert output.read_text(encoding="utf-8") == "untouched"
