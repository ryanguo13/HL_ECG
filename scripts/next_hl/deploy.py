"""Audit outer-fold fit-only deployments against cached held-out probabilities."""

import argparse
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _npy, _numeric_arrays, _pack, _predict
from . import blocks, observe
from .nested import FIRST, OOF, SECOND
from .split import FOLDS, PUBLIC


PHASES = {"first": FIRST, "second": SECOND["C"] + SECOND["D"],
          "order": blocks.VARIANTS["G"], "trajectory": blocks.VARIANTS["H"],
          "repolarization": blocks.VARIANTS["I"]}
SAMPLE = 32
TOL = 2e-10
HEAD = ("coef", "bias", "slope", "offset")


def _load(name, outer, dictionary, n, selected):
    """Pack only inference arrays, excluding grid diagnostics and validation data."""
    with np.load(OOF / name / f"{outer}.npz", allow_pickle=False) as data:
        head = {key: data[key] for key in HEAD}
        prob = data["prob"]
    if (prob.shape != (n, 5) or prob.dtype.kind != "f" or not np.isfinite(prob).all()
            or np.any((prob < 0.) | (prob > 1.))):
        raise ValueError(f"Invalid held-out probabilities for {name} fold {outer}")
    if (head.keys() & dictionary.keys() or np.any(head["slope"] <= 0.)
            or any(head[k].shape != (5,) for k in HEAD[1:])
            or head["coef"].ndim != 2 or head["coef"].shape[1] != 5):
        raise ValueError(f"Invalid head for {name} fold {outer}")
    return _pack(_numeric_arrays({**dictionary, **head})), prob[selected]


def _audit(phase, *, sources=None, joint=False):
    names = PHASES[phase] if sources is None else tuple(sources)
    observe.verify_raw()
    _, fold = observe.index()
    dictionaries = observe.dictionaries()
    raw = observe.raw_data()
    if sources is None:
        sources = {name: blocks.inference(name) for name in names}
    compiled = {name: _compile("inference.py", source) for name, source in sources.items()}
    thresholds = _npy(np.full(5, .5, dtype="<f8"))
    arms = {}
    for outer in FOLDS:
        held = np.flatnonzero(fold == outer)
        if len(held) < SAMPLE:
            raise ValueError("Not enough distinct held-out rows for deployment audit")
        selected = np.linspace(0, len(held) - 1, SAMPLE, dtype=int)
        x = raw[held[selected]]
        x.flags.writeable = False
        for branch in names:
            source = sources[branch]
            dictionary = {} if branch == "X" else dictionaries[str(outer)]
            variants = (branch, branch + "_joint") if joint or branch in blocks.WIDTH else (branch,)
            primary = None
            for name in variants:
                packed, expected = _load(name, outer, dictionary, len(held), selected)
                size = len(source) + len(packed) + len(thresholds)
                if size >= 64 * 1024 ** 2:
                    raise ValueError(f"Deployment exceeds Full budget for {name} fold {outer}")
                # Only reuse the same branch and fold, including its dictionary
                # and calibrator. Check the joint arm's own cached probabilities.
                reuse = primary is not None and packed == primary[0]
                if reuse:
                    actual, p95 = primary[1:]
                else:
                    actual, p95 = _predict(compiled[branch], packed, x)
                if name == branch:
                    primary = (packed, actual, p95)
                if not np.allclose(actual, expected, rtol=TOL, atol=TOL):
                    raise ValueError(f"Single-record probability mismatch for {name} fold {outer}")
                arm = arms.setdefault(name, {"inference_sha256": sha256(source).hexdigest(), "folds": []})
                arm["folds"].append(dict(
                    outer=outer, n=SAMPLE, cpu_p95_ms=p95, reused_from=branch if reuse else None,
                    max_absolute_error=float(np.abs(actual - expected).max()),
                    weights_sha256=sha256(packed).hexdigest(), inference_bytes=len(source),
                    weights_bytes=len(packed), thresholds_bytes=len(thresholds), deployment_bytes=size,
                ))
    for arm in arms.values():
        rows = arm["folds"]
        arm["mean_cpu_p95_ms"] = float(np.mean([r["cpu_p95_ms"] for r in rows]))
        arm["max_deployment_bytes"] = max(r["deployment_bytes"] for r in rows)
        arm["max_absolute_error"] = max(r["max_absolute_error"] for r in rows)
    return dict(phase=phase, split="fit", cpu_threads=1, rows_per_fold=SAMPLE,
                selection="Equally spaced held-out rows in fold order including both endpoints",
                reverse_order_bitwise_equal=True, atol=TOL, rtol=TOL,
                threshold_placeholders=[.5] * 5, arms=arms)


def run(phase):
    """Publish aggregates only after all branches and folds pass the harness."""
    with threadpool_limits(1):
        report = _audit(phase)
    target = PUBLIC / f"deploy_{phase}.json"
    target.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tuple(PHASES))
    run(parser.parse_args().phase)
