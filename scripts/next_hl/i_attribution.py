"""Explain the existing Hloop -> Irel raw-score changes on held-out fit pairs.

Only the two published scores determine losses. The three additive terms are
descriptive measurements on those same flips, never new prediction arms.
"""

from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from . import nested, observe, repolarization, verify
from .c_cube import publish
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC
from .trajectory_pairs import _sum_counts

MODELS = ("Hloop", "Irel")
GROUPS = ("MI_only", "STTC_MI", "HYP_CD", "HYP_no_STTC")
COMPONENTS = ("old", "r", "qr")
WIDTH = {"Hloop": 351, "Irel": 639}
ATOL = 2e-10


def _selected(name, outer, row, n):
    """Check saved selection against its published row and the *same* outer grid slot."""
    choices = nested.options(name)
    with np.load(nested.OOF / name / f"{outer}.npz", allow_pickle=False) as saved:
        j = saved["best"]
        if (j.shape != () or j.dtype.kind not in "iu" or not 0 <= int(j) < len(choices)
                or row["fold"] != outer or row["chosen"] != list(choices[int(j)])):
            raise ValueError("Changed outer selection")
        w, b, raw = (saved[key] for key in ("coef", "bias", "scores"))
    if (w.shape != (1895 + WIDTH[name], 5) or b.shape != (5,) or raw.shape != (n, 5)
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (w, b, raw))
            or sha256(raw.astype("<f8").tobytes()).hexdigest() != row["scores_sha256"]):
        raise ValueError("Invalid weight or raw score")
    with np.load(nested.GRID / name / f"{outer}.npz", allow_pickle=False) as grid:
        for key, actual in (("coef", w), ("bias", b), (f"v{outer}", raw)):
            if not np.array_equal(actual, grid[key][int(j)]):
                raise ValueError(f"Outer {key} differs from the selected grid entry")
    return w, b, raw


def _decompose(valid, mean, prior, heads):
    """Folded scales are already in the coefficients. Center using training rows only."""
    old, new = (head[0] for head in heads)
    end = len(old)
    if len(new) != end + 288 or valid.shape[1] != len(new):
        raise ValueError("Expected the Hloop prefix followed by r and qr")
    centered = valid - mean
    errors = {}
    for name, (w, b, raw) in zip(MODELS, heads, strict=True):
        errors[name + "_mean"] = float(np.max(np.abs(mean[:len(w)] @ w + b - prior)))
        replay = centered[:, :len(w)] @ w + prior
        errors[name + "_raw"] = float(np.max(np.abs(replay - raw)))
    delta = np.stack((centered[:, :end] @ (new[:end] - old),
                      centered[:, end:end + 144] @ new[end:end + 144],
                      centered[:, end + 144:] @ new[end + 144:]), axis=-1)
    raw = np.stack([head[2] for head in heads])
    errors["decomposition"] = float(np.max(np.abs(delta.sum(-1) - (raw[1] - raw[0]))))
    if not all(np.isfinite(v) and v <= ATOL for v in errors.values()):
        raise ValueError("Training mean, score or decomposition mismatch")
    return raw, delta, errors


def _replay(i, rows, y, fold, extra):
    t = nested.t_matrix((i,), fold)
    held = fold == i
    train_t, train_z, target = t[~held], extra[~held], y[~held]
    heads, residuals = [], {}
    for name in MODELS:
        row = rows[name][i]
        head = _selected(name, i, row, int(held.sum()))
        err = verify.ridge_residual(train_t, train_z[:, :WIDTH[name]], target, head[0], *row["chosen"])
        if not np.isfinite(err) or err > 1e-7:
            raise ValueError("Selected weights fail the outer normal equations")
        residuals[name + "_ridge"] = err
        heads.append(head)
    mean = np.concatenate((train_t.mean(0), train_z.mean(0)))
    valid = np.column_stack((t[held], extra[held]))
    raw, delta, errors = _decompose(valid, mean, target.mean(0), heads)
    return raw, delta, errors | residuals


def _fold(truth, raw, delta):
    """Accumulate sufficient sums, including half-weight transitions involving a tie."""
    if (truth.dtype != bool or raw.shape != (2, len(truth)) or delta.shape != (len(truth), 3)
            or not np.isfinite(raw).all() or not np.isfinite(delta).all()
            or not np.allclose(delta.sum(1), raw[1] - raw[0], rtol=0, atol=ATOL)):
        raise ValueError("Unaligned pair inputs or inconsistent components")
    values = np.column_stack((delta, raw[1] - raw[0]))
    pos, neg = values[truth], values[~truth]
    row = dict(positive=len(pos), negative=len(neg), pairs=len(pos) * len(neg),
               hloop_loss=0., irel_loss=0.)
    directions = (("fixed", 1), ("introduced", -1))
    for key, _ in directions:
        row[key] = dict(mass=0., positive=np.zeros(4), negative=np.zeros(4), aligned=np.zeros(3))
    for start, (old, new) in _loss_blocks(truth, raw):
        row["hloop_loss"] += int(old.sum()) / 2
        row["irel_loss"] += int(new.sum()) / 2
        for key, sign in directions:
            diff = sign * (old - new)
            a, b = np.nonzero(diff > 0)
            weights = diff[a, b, None] / 2
            p, n = pos[start + a], neg[b]
            cell = row[key]
            cell["mass"] += float(weights.sum())
            cell["positive"] += (weights * p).sum(0)
            cell["negative"] += (weights * n).sum(0)
            cell["aligned"] += (weights * (sign * (p[:, :3] - n[:, :3]) > 0)).sum(0)
    return row


def _finish(row):
    result = dict(row)
    result["net_fixed"] = row["fixed"]["mass"] - row["introduced"]["mass"]
    if result["net_fixed"] != row["hloop_loss"] - row["irel_loss"]:
        raise ValueError("Inconsistent pair loss accounting")
    for key in ("fixed", "introduced"):
        cell = row[key]
        mass = cell["mass"]

        def means(values, names=(*COMPONENTS, "total")):
            return {k: float(v / mass) if mass else None for k, v in zip(names, values, strict=True)}

        result[key] = dict(mass=mass, mean_positive_change=means(cell["positive"]),
                           mean_negative_change=means(cell["negative"]),
                           mean_margin_change=means(cell["positive"] - cell["negative"]),
                           aligned_fraction=means(cell["aligned"], COMPONENTS))
    return result


def _group_rows(labels, raw, delta, rows, i, pairs):
    groups = _groups(labels)
    for key in GROUPS:
        target, mask = groups[key]
        c = SUPERCLASS_NAMES.index(target)
        row = _fold(labels[mask, c], raw[:, mask, c], delta[mask, c])
        for name in MODELS:
            lock = rows[name][i]["groups"][key]
            if (any(row[k] != lock[k] for k in ("positive", "negative", "pairs"))
                    or row[name.lower() + "_loss"] != lock["loss"]):
                raise ValueError(f"Changed group or raw loss for {name}, {key}, fold {i}")
        if key in ("MI_only", "STTC_MI"):
            lock = pairs[key]["folds"][i]
            if (lock["outer"] != i or any(row[k]["mass"] != lock["arms"]["Irel"][k + "_vs_hloop"]
                                          for k in ("fixed", "introduced"))):
                raise ValueError(f"Changed Irel flips for {key}, fold {i}")
        yield key, row


def analyze():
    nested.verify_inputs()
    observe.verify_raw()
    rows = repolarization._published()  # Also locks Hloop and the earlier references.
    rows["Hloop"] = json.loads((PUBLIC / "grouped_trajectory.json").read_bytes())["folds"]["Hloop"]
    pairs = json.loads((PUBLIC / "repolarization_pairs.json").read_bytes())["groups"]
    y, fold = observe.index()
    extra = repolarization.additions()["Irel"]  # Checks both Hloop and Iwave prefixes.
    groups = {key: [] for key in GROUPS}
    checks = []
    for i in FOLDS:
        raw, delta, errors = _replay(i, rows, y, fold, extra)
        chosen = {name: rows[name][i]["chosen"] for name in MODELS}
        checks.append(dict(outer=i, chosen=chosen, same_choice=chosen["Hloop"] == chosen["Irel"],
                           max_abs_error=errors))
        labels = y[fold == i].astype(bool)
        for key, row in _group_rows(labels, raw, delta, rows, i, pairs):
            groups[key].append(row)
    return {
        "models": list(MODELS), "held_out_fit_records": len(y), "checks": checks,
        "definitions": {
            "scope": "Descriptive Hloop to Irel audit. Only published raw scores determine flips. "
                     "No fit, grid search, calibration, or counterfactual ranking.",
            "components": "Outer training means center all columns. The label prior cancels. "
                          "old uses the coefficient difference on 1895 T and 351 Hloop columns. "
                          "r and qr use Irel coefficients on the following two 144-column blocks.",
            "pairs": "Positive below negative costs 1, tie 0.5. Fixed and introduced are positive "
                     "parts of Hloop minus Irel loss and the reverse per pair. Net fixed is their "
                     "difference. Totals pool within-fold pairs only. Groups may overlap.",
            "means": "Weight each changed pair by its absolute loss change. Report Irel minus Hloop "
                     "on each side, and positive minus negative for the margin. Total is measured "
                     "from the recorded scores. Empty directions give null.",
            "aligned_fraction": "Share of change mass with strictly positive component margin change "
                                "on fixes or strictly negative on introductions. Zero is unaligned.",
            "limits": "Chosen values are [lambda, extra multiplier]. When they differ, old includes "
                      "both penalty changes and joint refitting. Even at equal settings correlated "
                      "columns can redistribute weights. Flip-conditioned averages are not causal "
                      "effects, independent pair samples, or a score for a new policy.",
        },
        "groups": {key: dict(folds=[dict(outer=i, **_finish(row))
                                    for i, row in zip(FOLDS, values, strict=True)],
                             total=_finish(_sum_counts(values))) for key, values in groups.items()},
    }


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("i_attribution", analyze())
