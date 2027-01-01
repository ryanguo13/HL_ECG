"""Gen-6 output constraints. Every partition refits one matrix per arm and grid point."""

import argparse
import json
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source, runtime_guard
from harness.metrics import SUPERCLASS_NAMES
from . import blocks, deploy, masked_ridge, nested, observe, repolarization
from .c_cube import locked_rows, publish
from .decide import assess, decide, prediction
from .metrics import _groups
from .split import FOLDS, PUBLIC, ROOT

SH = ("STTC", "HYP")
MC = ("MI", "CD")
# Allowed repolarization outputs, then outputs with a 10x penalty on T only.
DESIGN = {
    "J": (SH, ()), "Jswap": (MC, ()), "Jall": (SUPERCLASS_NAMES, ()), "Jnone": ((), ()),
    "K": (SH, SH), "Kswap": (MC, SH), "Kall": (SUPERCLASS_NAMES, SH), "Knone": ((), SH),
    "Kmis": (SH, MC),
}
NAMES = tuple(DESIGN)
OUTPUTS = NAMES + tuple(k + "_joint" for k in NAMES)
CANDIDATES = ("J", "K")
REFS = ("T", "C", "Hloop", "Irel")
GROUPS = ("MI_only", "STTC_MI", "HYP_CD", "HYP_no_STTC")
GRID = nested.options("J")


def specification(name):
    if name.startswith("L"):
        from .spatial_design import width
        mask, base = specification("K")
        return mask[:width(name)], base
    prune = name.endswith("pruned")
    key = name.removesuffix("pruned")
    if key not in DESIGN or (prune and key not in CANDIDATES):
        raise ValueError("Unregistered constraint")
    allowed, stronger = DESIGN[key]
    mask = np.ones((495 if prune else 639, 5), dtype=bool)
    mask[351:] = [c in allowed for c in SUPERCLASS_NAMES]
    return mask, np.array([10. if c in stronger else 1. for c in SUPERCLASS_NAMES])


def references():
    locked_rows()
    repolarization._published()
    rows = json.loads((PUBLIC / "grouped_repolarization.json").read_bytes())["folds"]
    return {k: rows[k] for k in REFS}


def audited_inputs(prune):
    audit_source((ROOT / "scripts/next_hl/masked_ridge.py").read_bytes(), "training.py")
    nested.verify_inputs()
    observe.verify_raw()
    references()
    return repolarization.additions()["Iwave" if prune else "Irel"]


def solve(x, y, z, names, grid=GRID):
    spec = {name: specification(name) for name in names}
    with runtime_guard():
        return masked_ridge.paths(x, y, z, {k: s[0] for k, s in spec.items()}, grid,
                                  base_relative={k: s[1] for k, s in spec.items()})


def partition(held, y, fold, z, names):
    ids = observe.training_indices(fold, held)
    x = nested.t_matrix(held, fold)
    fitted = solve(x[ids], y[ids], z[ids], names)
    matrices = {i: np.column_stack((x[fold == i], z[fold == i])) for i in held}
    for name, path in fitted.items():
        w, b = (np.stack(a) for a in zip(*path, strict=True))
        if len(path) != len(GRID) or np.any(w[:, x.shape[1]:][:, ~specification(name)[0]]):
            raise ValueError("Incomplete grid or nonzero constrained coefficient")
        arrays = dict(coef=w, bias=b) if len(held) == 1 else {}
        for i, matrix in matrices.items():
            scores = matrix @ np.hstack(w)
            scores = scores.reshape(len(matrix), len(GRID), 5).transpose(1, 0, 2) + b[:, None, :]
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite grid")
            arrays[f"v{i}"] = scores
        observe.save(nested.GRID / name / (observe.token(held) + ".npz"), **arrays)


def fit(names=NAMES, prune=False):
    z = audited_inputs(prune)
    y, fold = observe.index()
    start = perf_counter()
    for held in observe.PARTS:
        partition(held, y, fold, z, names)
        print("Solved", observe.token(held), f"{perf_counter()-start:.1f}s", flush=True)
    for name in names:
        for i in FOLDS:
            for fixed in (False, True):
                nested.finalize(name, i, fold, y, fixed)
    if not prune:
        verify_controls()


def verify_controls():
    """All-open and all-closed must reproduce old grids, even on inner folds."""
    for name, old in (("Jall", "Irel"), ("Jnone", "Hloop")):
        for held in observe.PARTS:
            key = observe.token(held) + ".npz"
            with (np.load(nested.GRID / name / key, allow_pickle=False) as a,
                  np.load(nested.GRID / old / key, allow_pickle=False) as b):
                for i in held:
                    np.testing.assert_allclose(a[f"v{i}"], b[f"v{i}"], rtol=0, atol=2e-10)
        for i in FOLDS:
            for suffix in ("", "_joint"):
                a, b = (prediction(k + suffix, i) for k in (name, old))
                if a[2]["chosen"] != b[2]["chosen"]:
                    raise ValueError("Different control selection")
                for s, t in zip(a[:2], b[:2], strict=True):
                    np.testing.assert_allclose(s, t, rtol=0, atol=2e-10)


def gate(summary, name):
    if name not in CANDIDATES:
        raise ValueError("Control cannot advance")
    candidate = summary[name]
    checks = decide("C", {"C": candidate, "T": summary["T"]})["checks"]

    def better(group, ref):
        a, b = (summary[k]["groups"][group]["rate"] for k in (name, ref))
        return a is not None and b is not None and a < b

    def gain(cls, ref):
        return candidate["by_class"][cls] - summary[ref]["by_class"][cls]

    checks.update(sttc_gain=gain("STTC", "T") > 0, sttc_mi_vs_T=better("STTC_MI", "T"))
    if name == "J":
        controls = ("Jswap", "Jall", "Jnone")
        checks.update(mi_vs_Jall=gain("MI", "Jall") > 0, mi_only_vs_Jall=better("MI_only", "Jall"),
                      sttc_vs_Jnone=gain("STTC", "Jnone") > 0, sttc_mi_vs_Jnone=better("STTC_MI", "Jnone"))
    else:
        controls = ("J", "Kmis", "Kswap", "Knone")
        checks.update(sh_vs_J=sum(gain(c, "J") for c in SH) > 0, sttc_mi_vs_Knone=better("STTC_MI", "Knone"))
    checks.update({"macro_vs_" + ref: candidate["auroc"] > summary[ref]["auroc"] for ref in controls})
    return dict(checks=checks, pass_fit=all(checks.values()))


def fixed_grid(names=NAMES, *, invariant_reference=None):
    """A single registered grid cell, with no selection and no calibration."""
    from sklearn.metrics import roc_auc_score
    y, fold = observe.index()
    rows = {k: [] for k in names}
    deviations = {}
    for i in FOLDS:
        truth = y[fold == i].astype(bool)
        if invariant_reference:
            with np.load(nested.GRID / invariant_reference / f"{i}.npz", allow_pickle=False) as f:
                ref = f[f"v{i}"][GRID.index((10., 10.))]
        for name in names:
            with np.load(nested.GRID / name / f"{i}.npz", allow_pickle=False) as f:
                s = f[f"v{i}"][GRID.index((10., 10.))]
            if invariant_reference:
                err = float(np.abs((s - ref)[:, [0, 1, 3]]).max())
                if not err < 2e-10:
                    raise ValueError("Closed outputs changed in " + name)
                deviations[name] = max(err, deviations.get(name, 0.))
            auc = roc_auc_score(truth, s, average=None)
            row = dict(macro=float(auc.mean()), **dict(zip(SUPERCLASS_NAMES, auc.tolist(), strict=True)))
            for group in GROUPS:
                cls, mask = _groups(truth)[group]
                j = SUPERCLASS_NAMES.index(cls)
                row[group] = float(1 - roc_auc_score(truth[mask, j], s[mask, j]))
            rows[name].append(row)
    result = dict(grid=[10, 10], folds=rows,
                  mean={k: {col: float(np.mean([r[col] for r in rr])) for col in rr[0]} for k, rr in rows.items()})
    if invariant_reference:
        result["closed_max_error"] = deviations
    return result


def score():
    refs = references()
    verify_controls()
    data = assess(REFS + OUTPUTS)
    for k in REFS:
        if json.loads(json.dumps(data["folds"][k])) != refs[k]:
            raise ValueError("Changed reference " + k)
    data["decisions"] = {k: gate(data["summary"], k) for k in CANDIDATES}
    data["matched_grid"] = fixed_grid()
    publish("grouped_constraint", data)
    for name, s in data["summary"].items():
        print(name, f"{s['auroc']:.8f}", f"{s['delta']:+.8f}", s["positive_folds"],
              *(f"{s['by_class'][k]:+.7f}" for k in ("MI", "STTC", "HYP")),
              *(f"{s['groups'][k]['rate']:.7f}" for k in GROUPS[:2]))
    print(data["decisions"])


def published():
    refs = references()
    data = json.loads((PUBLIC / "grouped_constraint.json").read_bytes())
    rows = data["folds"]
    if set(rows) != set(REFS + OUTPUTS) or any(rows[k] != refs[k] for k in REFS):
        raise ValueError("Changed references or missing models")
    repolarization._check_predictions(rows, OUTPUTS)
    if data["decisions"] != {k: gate(data["summary"], k) for k in CANDIDATES}:
        raise ValueError("Changed qualification")
    return data


def replay(rows, z):
    """Check every published outer head, including the equality constraints."""
    repolarization._check_predictions(rows, tuple(rows))
    y, fold = observe.index()
    errors = dict(ridge=0., mean=0., scores=0., probability=0.)
    for i in FOLDS:
        t = nested.t_matrix((i,), fold)
        valid = fold == i
        x, truth = t[~valid], y[~valid]
        last = None
        for branch, records in rows.items():
            name = branch.removesuffix("_joint")
            design = z[name] if isinstance(z, dict) else z
            if design is not last:
                a = design[~valid]
                validation = np.column_stack((t[valid], design[valid]))
                last = design
            mask, base = specification(name)
            best, slope, offset, auc = nested.choose(name, i, fold, y, name != branch)
            with np.load(nested.OOF / branch / f"{i}.npz", allow_pickle=False) as f:
                if int(f["best"]) != best or list(GRID[best]) != records[i]["chosen"]:
                    raise ValueError("Changed selection")
                for field, expected in (("inner_auc", auc), ("slope", slope), ("offset", offset)):
                    np.testing.assert_array_equal(f[field], expected)
                w, b = f["coef"], f["bias"]
                err = masked_ridge.check_solution(x, truth, a, mask, GRID[best], w, b, base_relative=base)
                err_mean = x.mean(0) @ w[:x.shape[1]] + a.mean(0) @ w[x.shape[1]:] + b - truth.mean(0)
                s = validation @ w + b
                for k, v in dict(ridge=err, mean=err_mean, scores=s-f["scores"],
                                 probability=expit(s*slope+offset)-f["prob"]).items():
                    value = float(np.max(np.abs(v)))
                    if not np.isfinite(value) or value > (1e-7 if k == "ridge" else 2e-10):
                        raise ValueError(f"Replay failed for {branch}, {k}: {value}")
                    errors[k] = max(errors[k], value)
        print("Verified", i, errors, flush=True)
    return dict(arms=len(rows), held_out_records=len(y), outer_heads=len(FOLDS)*len(rows),
                prediction_hashes_match=True, selection_and_calibration_match=True,
                exact_zeros=True, max_abs_error=errors)


def verify():
    rows = published()["folds"]
    verify_controls()
    publish("constraint_replay", replay({k: rows[k] for k in OUTPUTS}, audited_inputs(False)))


def deployment(names=NAMES, prune=False):
    source = blocks.inference("Iwave" if prune else "Irel")
    return deploy._audit("constraint_pruned" if prune else "constraint",
                         sources={k: source for k in names}, joint=True)


def pairs():
    from .constraint_pairs import analyze
    published()
    publish("constraint_pairs", analyze())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy", "pairs"))
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        if stage == "deploy":
            published()
            publish("deploy_constraint", deployment())
        else:
            {"fit": fit, "score": score, "replay": verify, "pairs": pairs}[stage]()


if __name__ == "__main__":
    main()
