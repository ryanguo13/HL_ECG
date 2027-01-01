"""Independent replay of all outer linear systems, probabilities and choices."""

from hashlib import sha256
import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .blocks import load_blocks
from .nested import OOF, choose, index, options, t_matrix, verify_inputs
from .split import FOLDS, PUBLIC


def pair_residual(x, y, w, penalty, equal):
    """Check the sum over pair strata using per-record scalar projections.

    This evaluator forms neither a Gram matrix nor a pair-difference design.
    """
    n = len(x)
    result = 2 * penalty / n * w
    for j in range(5):
        others = [k for k in range(1, 5) if k != j]
        companion = np.any(y[:, others], axis=1)
        pos = y[:, j] == 1
        f = x @ w[:, j]
        err = np.zeros(n)
        positive = [pos & (companion == flag) for flag in (False, True)]
        negative = [~pos & (companion == flag) for flag in (False, True)]
        strata = [(a, b) for a in positive for b in negative if a.any() and b.any()]
        for a, b in strata:
            na, nb = a.sum(), b.sum()
            mass = 1 / len(strata) if equal else na * nb / (pos.sum() * (~pos).sum())
            err[a] += mass / na * (f[a] - f[b].mean() - 1)
            err[b] += mass / nb * (f[b] - f[a].mean() + 1)
        result[:, j] += x.T @ err
    return float(np.abs(result).max())


def ridge_residual(x, extra, y, w, lam, mult):
    """Check both blocks of the original normal equations, independently of Schur elimination."""
    z = x - x.mean(0)
    pred = z @ w[:x.shape[1]]
    if extra is not None:
        added = extra - extra.mean(0)
        active = np.ptp(extra, axis=0) > 0
        coef = w[x.shape[1]:]
        if np.any(coef[~active] != 0):
            raise ValueError("Nonzero constant coefficient")
        pred += added @ coef
    residual = pred - (y - y.mean(0))
    error = np.abs(z.T @ residual + lam * w[:x.shape[1]]).max()
    if extra is not None and active.any():
        scale = .1 / extra[:, active].std(0)
        term = (added[:, active] * scale).T @ residual + lam * mult * coef[active] / scale[:, None]
        error = max(error, np.abs(term).max())
    return float(error)


def run():
    extra = load_blocks("ABCDX")
    arms = {}
    for phase in ("first", "second"):
        arms.update(json.loads((PUBLIC / f"grouped_{phase}.json").read_bytes())["folds"])
    return replay(arms, extra)


def replay(arms, extra):
    """Check a registered set of outer predictions against its own design blocks."""
    verify_inputs()
    y, fold = index()
    errors = dict(ridge=0., pair=0., mean=0., scores=0., probability=0.)
    for i in FOLDS:
        t = t_matrix((i,), fold)
        train, valid = fold != i, fold == i
        fit, target = t[train], y[train]
        for branch, rows in arms.items():
            name = branch.removesuffix("_joint")
            fixed = branch != name
            row = rows[i]
            with np.load(OOF / branch / f"{i}.npz", allow_pickle=False) as data:
                w, b, s, p = (data[k] for k in ("coef", "bias", "scores", "prob"))
                for a, k in ((s, "scores_sha256"), (p, "probabilities_sha256")):
                    if sha256(a.astype("<f8").tobytes()).hexdigest() != row[k]:
                        raise ValueError("Published prediction digest mismatch")
                best, slope, offset, auc = choose(name, i, fold, y, fixed)
                np.testing.assert_array_equal(row["inner_macro_auroc"], auc)
                np.testing.assert_array_equal(slope, data["slope"])
                np.testing.assert_array_equal(offset, data["offset"])
                lam, mult = options(name)[best]
                if [lam, mult] != row["chosen"] or int(data["best"]) != best:
                    raise ValueError("Wrong selected hyperparameters")
            x, xv = (extra["X"][train], extra["X"][valid]) if name == "X" else (fit, t[valid])
            block = extra[name][train] if name in extra and name != "X" else None
            mean, pred = x.mean(0) @ w[:x.shape[1]] + b, xv @ w[:x.shape[1]] + b
            if block is not None:
                mean += block.mean(0) @ w[x.shape[1]:]
                pred += extra[name][valid] @ w[x.shape[1]:]
            errors["mean"] = max(errors["mean"], float(np.max(np.abs(mean - target.mean(0)))))
            errors["scores"] = max(errors["scores"], float(np.max(np.abs(s - pred))))
            errors["probability"] = max(errors["probability"], float(np.max(np.abs(p - expit(pred*slope+offset)))))
            if name in ("E", "F"):
                errors["pair"] = max(errors["pair"], pair_residual(x, target, w, lam, name == "E"))
            else:
                errors["ridge"] = max(errors["ridge"], ridge_residual(x, block, target, w, lam, mult))
        print(i, errors, flush=True)
    if (max(errors.values()) > 1e-7 or max(errors[k] for k in ("mean", "scores", "probability")) > 2e-10):
        raise ValueError("Outer replay failed")
    return dict(arms=len(arms), held_out_records=len(y), outer_heads=len(FOLDS) * len(arms),
                prediction_hashes_match=True, selection_and_calibration_match=True, max_abs_error=errors)


if __name__ == "__main__":
    with threadpool_limits(3):
        summary = run()
    (PUBLIC / "replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8", newline="\n")
