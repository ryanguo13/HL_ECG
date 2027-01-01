"""Fit-only nested group validation with fold-local dictionaries and calibration."""

from itertools import product
import json
from time import perf_counter

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source, runtime_guard
from policies.candidates.next_e import heads, solver
from .blocks import load_blocks
from .observe import (OBS, PARTS, assemble, chunks, dictionaries, digest, index, observation_inputs,
                      package, save, token, training_indices)
from .split import FOLDS, PRIVATE, ROOT

LAMBDA = (1., 10., 100.)
MULT = (1., 10.)
GRID = PRIVATE / "grid"
OOF = PRIVATE / "oof"
FIRST = ("T", "A", "A0", "B", "B0", "E", "F")
SECOND = {"C": ("C", "C0"), "D": ("D", "D0", "D1", "X")}


def audit_heads():
    for name in ("heads", "solver"):
        audit_source((ROOT / f"policies/candidates/next_e/{name}.py").read_bytes(), "training.py")


def options(name):
    return list(product(LAMBDA, (1.,) if name in {"T", "E", "F", "X"} else MULT))


def t_matrix(held, fold):
    fixed = np.empty((len(fold), 1127))
    code = np.empty((len(fold), 768))
    for key, ids in chunks(fold):
        with np.load(OBS / (key + ".npz"), allow_pickle=False) as data:
            fixed[ids], code[ids] = data["fixed"], data[token(held)]
    return assemble(fixed, code)


def verify_inputs():
    dictionaries()
    lock = json.loads((OBS / "manifest.json").read_bytes())
    if lock["inputs"] != observation_inputs():
        raise ValueError("Dictionary/observation mismatch")
    for key, _ in chunks(index()[1]):
        if lock["hashes"][key] != digest(OBS / (key + ".npz")):
            raise ValueError("Observation hash mismatch")


def models(x, y, additions, pairwise):
    """Called with training slices only. Shared factorization, independent heads."""
    with runtime_guard():
        result = heads.paths(x, y, additions, LAMBDA, MULT)
        if pairwise:
            mean, prior = x.mean(0), y.mean(0)
            for name, weights in solver.solve(x - mean, y, LAMBDA).items():
                result[name] = [(w, prior - mean @ w) for w in weights]
    return result


def run_partition(held, y, fold, blocks, names):
    train = training_indices(fold, held)
    x = t_matrix(held, fold)
    extra = {k: blocks[k][train] for k in names if k in blocks and k != "X"}
    fitted = models(x[train], y[train], extra, "E" in names)
    if "X" in names:
        fitted["X"] = models(blocks["X"][train], y[train], {}, False)["T"]
    for name in names:
        path = fitted[name]
        if len(path) != len(options(name)):
            raise ValueError("Grid length mismatch")
        arrays = {}
        if len(held) == 1:
            arrays = dict(coef=np.stack([w for w, b in path]), bias=np.stack([b for w, b in path]))
        for i in held:
            mask = fold == i
            matrix = x[mask]
            if name == "X":
                matrix = blocks["X"][mask]
            elif name in extra:
                matrix = np.column_stack((matrix, blocks[name][mask]))
            scores = np.stack([matrix @ w + b for w, b in path])
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite scores")
            arrays[f"v{i}"] = scores
        save(GRID / name / (token(held) + ".npz"), **arrays)


def auc_path(scores, y):
    """Vectorized Mann–Whitney AUROC, with average ranks for ties."""
    n1 = y.sum(0)
    n0 = len(y) - n1
    if not np.all(n1 * n0):
        raise ValueError("Missing class in inner validation")
    rank = rankdata(scores, axis=1)
    auc = ((rank * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return auc.mean(1)


def choose(name, outer, fold, y, fixed=False):
    """Only inner validation outcomes enter the choice and calibration."""
    grid = options(name)
    losses, targets, paths = [], [], []
    for inner in FOLDS:
        if inner == outer:
            continue
        key = token(tuple(sorted((inner, outer))))
        with np.load(GRID / name / (key + ".npz"), allow_pickle=False) as f:
            scores = f[f"v{inner}"]
        truth = y[fold == inner]
        losses.append(auc_path(scores, truth))
        targets.append(truth)
        paths.append(scores)
    means = np.mean(losses, axis=0)
    eligible = [i for i, (_, m) in enumerate(grid) if not fixed or m == 1]
    best = max(eligible, key=lambda i: (means[i], *grid[i]))
    with package() as mod:
        slope, offset = mod.training._calibrate(np.vstack([a[best] for a in paths]), np.vstack(targets))
    return best, slope, offset, means


def finalize(name, outer, fold, y, fixed=False):
    best, slope, offset, means = choose(name, outer, fold, y, fixed)
    with np.load(GRID / name / f"{outer}.npz", allow_pickle=False) as f:
        scores = f[f"v{outer}"][best]
        coef, bias = f["coef"][best], f["bias"][best]
    prob = expit(scores * slope + offset)
    dest = name + ("_joint" if fixed else "")
    if not np.isfinite(prob).all() or (slope <= 0).any():
        raise ValueError("Invalid calibration")
    save(OOF / dest / f"{outer}.npz", coef=coef, bias=bias, slope=slope, offset=offset,
         scores=scores, prob=prob, best=np.array(best), inner_auc=means)


def run(names):
    audit_heads()
    verify_inputs()
    y, fold = index()
    letters = sorted({k[0] for k in names if k[0] in "ABCDX"})
    blocks = load_blocks(letters)
    for prune, parent, n in (("A1", "A", 88), ("C1", "C", 77)):
        if prune in names:
            blocks[prune] = blocks[parent][:, :n]
    start = perf_counter()
    for held in PARTS:
        run_partition(held, y, fold, blocks, names)
        print(token(held), f"{perf_counter() - start:.1f}s", flush=True)
    for name in names:
        for outer in FOLDS:
            finalize(name, outer, fold, y)
            if name in blocks and name != "X":
                finalize(name, outer, fold, y, fixed=True)
    print(f"Completed {names} in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="+", choices=("first", "C", "D", "A1", "C1"))
    phases = parser.parse_args().phase
    planned = {"first": FIRST, **SECOND, "A1": ("A1",), "C1": ("C1",)}
    with threadpool_limits(4):
        run(tuple(k for phase in phases for k in planned[phase]))
