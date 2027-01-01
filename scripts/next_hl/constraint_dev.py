"""Single registered Fold 9 comparison. Use 'run' once, 'resume' only after interruption."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from harness import data_vault as vault, evaluate_policy as evaluator, metrics
from scripts.family_summary import DEV_N, DEV_SHA
from scripts.record_run import _check_labels
from scripts.tournament import checked_run
from .split import PRIVATE, PUBLIC, ROOT

CACHE = PRIVATE / "constraint_dev"
OUTPUT = PUBLIC / "constraint_dev.json"
ARMS = ("K", "Kpruned")
PAIRS = (("K", "T"), ("Kpruned", "T"), ("Kpruned", "K"))
BATCH = 64
DRAWS = 1000
SEED = 2026


def _artifacts():
    from . import constraint_prune, constraint_refit
    if constraint_prune.validated_winner() != "K":
        raise ValueError("Expected the qualified full K and its registered pruning")
    return {name: constraint_refit.load(name) for name in ARMS}


def _registration(artifacts):
    if tuple(artifacts) != ARMS:
        raise ValueError("Only K and Kpruned can enter this comparison")
    arms = {name: dict(inference_sha256=sha256(src).hexdigest(), weights_sha256=sha256(w).hexdigest())
            for name, (src, w) in artifacts.items()}
    return dict(arms=arms, labels_sha256=DEV_SHA, batch=BATCH, seed=SEED, draws=DRAWS,
                t_report_sha256=sha256((ROOT / "arena/T/metrics.json").read_bytes()).hexdigest())


def _put(db, key, data):
    # Insert only. A committed checkpoint cannot be replaced on recovery.
    db.execute("INSERT INTO checkpoints VALUES (?,?,?)", (key, sha256(data).digest(), data))
    db.commit()


def _get(db, key):
    row = db.execute("SELECT digest, data FROM checkpoints WHERE name=?", (key,)).fetchone()
    if row is None:
        return None
    if sha256(row[1]).digest() != row[0]:
        raise ValueError("Damaged private checkpoint")
    return row[1]


def _claim(db, mode, registration):
    # Exclusive mode retains the OS lock across commits, releasing it on a crash.
    db.execute("PRAGMA locking_mode=EXCLUSIVE")
    db.execute("BEGIN EXCLUSIVE")
    db.execute("CREATE TABLE IF NOT EXISTS checkpoints (name TEXT PRIMARY KEY, digest BLOB, data BLOB)")
    existing = _get(db, "claim")
    if OUTPUT.exists() or _get(db, "complete") is not None:
        raise FileExistsError("The registered comparison is complete")
    encoded = json.dumps(registration, sort_keys=True).encode()
    if mode == "run" and existing is None:
        _put(db, "claim", encoded)
    elif mode == "resume" and existing == encoded:
        db.commit()
    else:
        raise ValueError("Expected a fresh run or a matching unfinished claim")


def _records(h5, expected):
    """Project the official split before opening any label or waveform group."""
    order = tuple(h5.keys())
    groups = vault._groups(vault._ASSETS, order)
    codes = vault._codebook(vault._ASSETS)
    records, patients = [], []
    for key in order:
        pid, fold = groups[key]
        if fold != 9:
            continue
        target = vault._label(h5[key], pid, codes)
        if any(target):
            records.append((key, target))
            patients.append(pid)
    y = np.asarray([v for _, v in records], dtype=np.int64)
    if _check_labels(y, DEV_N) != DEV_SHA or not np.array_equal(y, expected):
        raise ValueError("Fold 9 and registered T labels differ")
    # The private cache needs only contiguous cluster indices, never patient IDs.
    return tuple(records), np.unique(patients, return_inverse=True)[1]


def _collect(db, artifacts):
    cached = _get(db, "baseline")
    if cached is None:
        t = checked_run(ROOT, "T")
        cached = evaluator._pack(dict(y=t.y, p=t.p, thresholds=t.thresholds))
        _put(db, "baseline", cached)
    base = evaluator._unpack(cached)
    y = base["y"]
    if _check_labels(y, DEV_N) != DEV_SHA:
        raise ValueError("Invalid registered T labels")
    probabilities = {"T": base["p"], **{k: np.empty((DEV_N, 5)) for k in ARMS}}
    n_batches = (DEV_N + BATCH - 1) // BATCH
    times = {k: np.full(n_batches, np.nan) for k in ARMS}
    pending = {}
    for start in range(0, DEV_N, BATCH):
        for name in ARMS:
            data = _get(db, f"{name}-{start}")
            if data is None:
                pending.setdefault(start, []).append(name)
            else:
                saved = evaluator._unpack(data)
                block = saved["p"]
                if block.shape != probabilities[name][start:start+BATCH].shape:
                    raise ValueError("Invalid prediction checkpoint shape")
                probabilities[name][start:start+BATCH] = block
                times[name][start // BATCH] = saved["cpu_p95_ms"].item()
    groups = _get(db, "clusters")
    if pending:
        compiled = {k: evaluator._compile("inference.py", src) for k, (src, _) in artifacts.items()}
        vault._check_version(vault._ASSETS)
        with h5py.File(vault._ASSETS.h5, "r") as h5:
            records, clusters = _records(h5, y)
            if groups is None:
                groups = evaluator._pack(dict(indices=clusters))
                _put(db, "clusters", groups)
            elif not np.array_equal(evaluator._unpack(groups)["indices"], clusters):
                raise ValueError("Changed Fold 9 groups")
            for start, names in pending.items():
                part = slice(start, start + BATCH)
                x, labels = vault._batch(h5, records[part])
                if not np.array_equal(y[part], labels):
                    raise ValueError("Unaligned waveform batch")
                evaluator._validate_split(x, labels)
                for name in names:
                    p, p95 = evaluator._predict(compiled[name], artifacts[name][1], x)
                    probabilities[name][part] = p
                    times[name][start // BATCH] = p95
                    _put(db, f"{name}-{start}", evaluator._pack(dict(p=p, cpu_p95_ms=np.array(p95))))
                done = start // BATCH + 1
                if done % 8 == 0 or done == n_batches:
                    print(f"Completed {done}/{n_batches} batches for both registered arms", flush=True)
    return y, probabilities, base["thresholds"], evaluator._unpack(groups)["indices"], times


def _changes(y, before, after):
    old, new = before != y, after != y
    fields = dict(wins=old & ~new, losses=~old & new, both_wrong=old & new,
                  lost_positives=~old & new & (y == 1), added_false_positives=~old & new & (y == 0))
    rows = {c: {k: int(v[:, j].sum()) for k, v in fields.items()}
            for j, c in enumerate(metrics.SUPERCLASS_NAMES)}
    return dict(total={k: int(v.sum()) for k, v in fields.items()}, per_class=rows)


def _weights(clusters):
    """Resample units with replacement, assigning all rows in a unit its draw count."""
    clusters = np.asarray(clusters)
    units = np.unique(clusters)
    if (clusters.ndim != 1 or clusters.dtype.kind not in "iu" or not len(clusters)
            or not np.array_equal(units, np.arange(len(units)))):
        raise ValueError("Expected dense group indices")
    n = len(units)
    draws = metrics.bootstrap_indices(n, DRAWS, SEED)
    counts = np.stack([np.bincount(row, minlength=n) for row in draws])
    return counts[:, clusters]


def _auroc_draws(y, p, weights):
    """Weighted Mann-Whitney counts. Equal scores get exactly half credit."""
    auc = np.full((len(weights), y.shape[1]), np.nan)
    for j in range(y.shape[1]):
        order = np.argsort(p[:, j], kind="stable")
        start = np.r_[0, np.flatnonzero(np.diff(p[order, j])) + 1]
        col = y[order, j]
        w = weights[:, order]
        pos = np.add.reduceat(w * col, start, axis=1)
        neg = np.add.reduceat(w * (1 - col), start, axis=1)
        denom = 2 * pos.sum(1) * neg.sum(1)
        twice = (pos * (2 * np.cumsum(neg, axis=1) - neg)).sum(1)
        np.divide(twice, denom, out=auc[:, j], where=denom > 0)
    return auc.mean(1)


def _bootstrap(y, probabilities, clusters, points):
    result = dict(seed=SEED, draws=DRAWS, metric="macro_auroc", interval="percentile 95%")
    for unit, indices in (("record", np.arange(len(y))), ("patient", clusters)):
        weights = _weights(indices)
        samples = {name: _auroc_draws(y, p, weights) for name, p in probabilities.items()}
        result[unit] = {}
        for a, b in PAIRS:
            valid = int(np.isfinite(samples[a] - samples[b]).sum())
            if valid != DRAWS:
                # Keep undefined draws, as in the harness. Never condition the CI on validity.
                row = dict(delta=points[a]-points[b], ci95_low=None, ci95_high=None)
            else:
                row = metrics.summarize_paired_diff(points[a], points[b], samples[a], samples[b])
            result[unit][f"{a}_vs_{b}"] = dict(n_valid_pairs=valid, **row)
    return result


def _report(y, probabilities, t_thresholds, clusters, times):
    if (tuple(probabilities) != ("T", *ARMS) or clusters.shape != (len(y),)
            or _check_labels(y, DEV_N) != DEV_SHA):
        raise ValueError("Unregistered arms or unaligned development data")
    models, thresholds, points = {}, {}, {}
    for name, p in probabilities.items():
        if (p.shape != y.shape or p.dtype.kind != "f" or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))):
            raise ValueError("Invalid dev probabilities")
        thresholds[name] = metrics.tune_thresholds_f1(y, p)
        if name == "T" and not np.array_equal(thresholds[name], t_thresholds):
            raise ValueError("Changed T thresholds")
        scores = metrics.evaluate_multilabel_predictions(y, p, thresholds[name])
        models[name] = dict(metrics=scores, probabilities_sha256=sha256(p.astype("<f8").tobytes()).hexdigest())
        if name in ARMS:
            duration = times[name]
            if (duration.shape != ((len(y) + BATCH - 1) // BATCH,) or not np.isfinite(duration).all()
                    or np.any(duration <= 0)):
                raise ValueError("Invalid batch timing")
            models[name]["mean_batch_p95_ms"] = float(duration.mean())
        points[name] = scores["threshold_free"]["macro_auroc"]
    comparisons = {}
    for a, b in PAIRS:
        pa, pb = probabilities[a], probabilities[b]
        comparisons[f"{a}_vs_{b}"] = dict(
            fixed_05=_changes(y, pb > .5, pa > .5),
            tuned=_changes(y, pb > thresholds[b], pa > thresholds[a]))
    bootstrap = _bootstrap(y, probabilities, clusters, points)
    low = bootstrap["record"]["K_vs_T"]["ci95_low"]
    return dict(split="dev", official_fold=9, n=len(y), patients=len(np.unique(clusters)),
                timing="Single CPU thread. Unweighted mean of within-batch P95 latencies, including the final partial batch.",
                classes=list(metrics.SUPERCLASS_NAMES), models=models, comparisons=comparisons,
                bootstrap=bootstrap, strong_dev_evidence=points["K"] >= .930 and low is not None and low > 0)


def _publish(content):
    temp = CACHE / "pending.json"
    temp.write_bytes(content)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    temp.replace(OUTPUT)


def run(mode):
    if mode not in ("run", "resume"):
        raise ValueError("Expected run or resume")
    if OUTPUT.exists():
        raise FileExistsError("The registered comparison is complete")
    artifacts = _artifacts()
    registration = _registration(artifacts)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "checkpoints.sqlite3"
    if mode == "resume" and not path.exists():
        raise ValueError("No interrupted comparison to resume")
    with closing(sqlite3.connect(path, timeout=0)) as db, threadpool_limits(1):
        _claim(db, mode, registration)
        content = _get(db, "summary")
        if content is None:
            result = _report(*_collect(db, artifacts))
            result["registration"] = registration
            content = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
            _put(db, "summary", content)
        _publish(content)
        _put(db, "complete", sha256(content).digest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "resume"))
    run(parser.parse_args().mode)
    print("Published", OUTPUT)
