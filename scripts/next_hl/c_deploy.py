"""Fit-only CPU deployment checks for the six intermediate C subsets."""

from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _npy, _predict
from scripts.build_candidate import _once
from . import blocks, deploy, observe
from .c_cube import NEW as BRANCHES, split_c
from .split import FOLDS, PUBLIC


REUSED = ("C", "C_joint", "C0", "C0_joint")


def columns(branch):
    if branch not in BRANCHES:
        raise ValueError("Expected a preregistered intermediate C subset")
    # Apply the training selector to column numbers to preserve ordering.
    ids = np.arange(93)[None, :]
    return split_c(ids, ids[:, :1])[branch][0].tolist()


def inference(branch, full=None):
    """Select the same original column indices for features and their names."""
    idx = columns(branch)
    source = (blocks.inference("C") if full is None else full).decode("utf-8")
    source = _once(source, "block_C(strip)[0][:93]", "block_C(strip)[0][_C_SUBSET]")
    source = _once(source, 'FEATURE_NAMES += tuple("C." + str(i) for i in range(93))',
                   f"_C_SUBSET = np.array({idx}, dtype=int)\n"
                   'FEATURE_NAMES += tuple("C." + str(i) for i in _C_SUBSET)')
    return source.encode("utf-8")


def _reference(full):
    saved = json.loads((PUBLIC / "deploy_second.json").read_bytes())
    protocol = dict(split="fit", cpu_threads=1, rows_per_fold=deploy.SAMPLE,
                    reverse_order_bitwise_equal=True, atol=deploy.TOL, rtol=deploy.TOL,
                    threshold_placeholders=[.5] * 5)
    if saved["phase"] != "second" or any(saved[k] != v for k, v in protocol.items()):
        raise ValueError("Incompatible C deployment protocol")
    sources = {"C": full, "C0": blocks.inference("C0")}
    arms = {name: saved["arms"][name] for name in REUSED}
    for name, arm in arms.items():
        source = sources[name.removesuffix("_joint")]
        if (arm["inference_sha256"] != sha256(source).hexdigest()
                or [r["outer"] for r in arm["folds"]] != list(FOLDS)
                or any(r["n"] != deploy.SAMPLE for r in arm["folds"])):
            raise ValueError(f"Inconsistent registered deployment for {name}")
    return dict(phase="c", **protocol, selection=saved["selection"], arms=arms,
                reused_from_second=list(REUSED))


def _audit():
    full = blocks.inference("C")
    report = _reference(full)
    arms = report["arms"]
    sources = {branch: inference(branch, full) for branch in BRANCHES}
    compiled = {k: _compile("inference.py", src) for k, src in sources.items()}
    threshold_bytes = len(_npy(np.full(5, .5, dtype="<f8")))
    observe.verify_raw()
    _, fold = observe.index()
    raw, ds = observe.raw_data(), observe.dictionaries()
    for outer in FOLDS:
        held = np.flatnonzero(fold == outer)
        if len(held) < deploy.SAMPLE:
            raise ValueError("Too few held-out records for the C audit")
        selected = np.linspace(0, len(held) - 1, deploy.SAMPLE, dtype=int)
        x = raw[held[selected]]
        x.flags.writeable = False
        for branch, source in sources.items():
            primary = None
            for name in (branch, branch + "_joint"):
                packed, expected = deploy._load(name, outer, ds[str(outer)], len(held), selected)
                size = len(source) + len(packed) + threshold_bytes
                if size >= 64 * 1024 ** 2:
                    raise ValueError(f"Deployment exceeds Full budget for {name} fold {outer}")
                reuse = primary is not None and primary[0] == packed
                if reuse:
                    actual, p95 = primary[1:]
                else:
                    actual, p95 = _predict(compiled[branch], packed, x)
                if name == branch:
                    primary = packed, actual, p95
                if not np.allclose(actual, expected, atol=deploy.TOL, rtol=deploy.TOL):
                    raise ValueError(f"Single-record probability mismatch for {name} fold {outer}")
                arm = arms.setdefault(name, dict(inference_sha256=sha256(source).hexdigest(), folds=[]))
                arm["folds"].append(dict(
                    outer=outer, n=deploy.SAMPLE, cpu_p95_ms=p95, reused_from=branch if reuse else None,
                    max_absolute_error=float(np.abs(actual - expected).max()),
                    weights_sha256=sha256(packed).hexdigest(), inference_bytes=len(source),
                    weights_bytes=len(packed), thresholds_bytes=threshold_bytes, deployment_bytes=size,
                ))
    for name, arm in arms.items():
        if name not in REUSED:
            rows = arm["folds"]
            arm["mean_cpu_p95_ms"] = float(np.mean([r["cpu_p95_ms"] for r in rows]))
            arm["max_deployment_bytes"] = max(r["deployment_bytes"] for r in rows)
            arm["max_absolute_error"] = max(r["max_absolute_error"] for r in rows)
    return report


def run():
    with threadpool_limits(1):
        result = _audit()
    target = PUBLIC / "c_deploy.json"
    target.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    run()
