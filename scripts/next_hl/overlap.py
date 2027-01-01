"""Fold-local error overlap. Run with python -B -m scripts.next_hl.overlap A B E C D X."""

import argparse
import json
import re

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from .metrics import _groups
from .nested import OOF
from .observe import index
from .split import FOLDS, PUBLIC


def _load(root, name, outer, shape):
    with np.load(root / name / f"{outer}.npz", allow_pickle=False) as data:
        scores, prob = data["scores"], data["prob"]
    if (any(a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all()
            for a in (scores, prob)) or np.any((prob < 0) | (prob > 1))):
        raise ValueError(f"Invalid out-of-fold predictions for {name}, fold {outer}")
    return scores, prob


def _loss_blocks(truth, scores):
    """Yield a (model, positive block, negative) array of twice the pair loss."""
    positive, negative = scores[:, truth], scores[:, ~truth]
    for start in range(0, positive.shape[1], 64):
        p = positive[:, start:start + 64, None]
        n = negative[:, None, :]
        cost = (p < n).astype(np.int8)
        cost += p <= n
        yield start, cost


def _concentration(t, shared):
    """At the last included T loss, give every tied positive the same weight."""
    k = (len(t) + 99) // 100
    if not k:
        return 0, 0.0
    boundary = np.partition(t, -k)[-k]
    above, equal = t > boundary, t == boundary
    fraction = (k - int(above.sum())) / int(equal.sum())
    return k, float(shared[above].sum() + fraction * shared[equal].sum()) / 2


def _common(truth, scores, prob):
    """The first model is T, followed by the specified new directions only."""
    positive = int(truth.sum())
    negative = len(truth) - positive
    t = np.zeros(positive, dtype=np.int64)
    shared = np.zeros_like(t)
    t_ties = shared_half = 0
    for start, cost in _loss_blocks(truth, scores):
        common = cost.min(axis=0)
        t[start:start + len(common)] = cost[0].sum(axis=1)
        shared[start:start + len(common)] = common.sum(axis=1)
        t_ties += int((cost[0] == 1).sum())
        shared_half += int((common == 1).sum())
    top_n, top_mass = _concentration(t, shared) if negative else (0, 0.0)
    wrong = (prob > 0.5) != truth
    common_wrong = wrong.all(axis=0)
    return {
        "positive": positive, "negative": negative, "pairs": positive * negative,
        "t_inversions": (int(t.sum()) - t_ties) // 2, "t_ties": t_ties,
        "t_loss": int(t.sum()) / 2,
        "shared_inversions": (int(shared.sum()) - shared_half) // 2,
        "shared_half_pairs": shared_half, "shared_loss": int(shared.sum()) / 2,
        "t_fp": int((wrong[0] & ~truth).sum()), "t_fn": int((wrong[0] & truth).sum()),
        "shared_fp": int((common_wrong & ~truth).sum()), "shared_fn": int((common_wrong & truth).sum()),
        "top1_n": top_n, "top1_shared_loss": top_mass,
    }


def _dx(truth, scores):
    """Split repairs and costs into common mass and each arm's remaining mass."""
    positive = int(truth.sum())
    negative = len(truth) - positive
    row = {"positive": positive, "negative": negative, "pairs": positive * negative, "t_loss": 0.0}
    for kind in ("fixed", "introduced"):
        for name in ("D", "X", "both", "D_only", "X_only"):
            row[f"{name}_{kind}"] = 0.0
    for _, (t, d, x) in _loss_blocks(truth, scores):
        row["t_loss"] += int(t.sum()) / 2
        for kind, sign in (("fixed", 1), ("introduced", -1)):
            dm = np.maximum(sign * (t - d), 0)
            xm = np.maximum(sign * (t - x), 0)
            both = int(np.minimum(dm, xm).sum()) / 2
            row["both_" + kind] += both
            for name, mass in (("D", dm), ("X", xm)):
                value = int(mass.sum()) / 2
                row[f"{name}_{kind}"] += value
                row[f"{name}_only_{kind}"] += value - both
    return row


def _fold(y, models, outputs):
    raw, prob = (np.stack(a) for a in zip(*outputs, strict=True))
    keep = [j for j, name in enumerate(models) if name != "X"]
    classes = {name: _common(y[:, c], raw[keep, :, c], prob[keep, :, c])
               for c, name in enumerate(SUPERCLASS_NAMES)}
    cd_dx = {}
    if "D" in models and "X" in models:
        c = SUPERCLASS_NAMES.index("CD")
        scores = raw[[models.index(name) for name in ("T", "D", "X")], :, c]
        _, mask = _groups(y)["CD_other"]
        cd_dx = {"all": _dx(y[:, c], scores), "CD_other": _dx(y[mask, c], scores[:, mask])}
    return {"n": len(y), "classes": classes, "cd_dx": cd_dx}


def _ratio(a, b):
    return a / b if b else None


def _add_rates(summary):
    for row in summary["classes"].values():
        row["t_rate"] = _ratio(row["t_loss"], row["pairs"])
        for key in ("loss", "inversions", "fp", "fn"):
            row[f"shared_{key}_fraction"] = _ratio(row["shared_" + key], row["t_" + key])
        row["top1_shared_fraction"] = _ratio(row["top1_shared_loss"], row["shared_loss"])
    for row in summary["cd_dx"].values():
        for name in ("D", "X"):
            row[name + "_loss"] = row["t_loss"] - row[name + "_fixed"] + row[name + "_introduced"]
            row[name + "_only_fixed_fraction"] = _ratio(row[name + "_only_fixed"], row[name + "_fixed"])


def summarize(y, fold, arms, root):
    """Read only scores and probabilities, and sum within-fold counts before ratios."""
    if (not arms or len(set(arms)) != len(arms) or set(arms) <= {"X"} or "T" in arms
            or any(not re.fullmatch(r"[A-Z][0-9]?(?:_joint)?", name) for name in arms)):
        raise ValueError("Supply distinct new arms, optionally X. T is implicit")
    y, fold = np.asarray(y), np.asarray(fold)
    if (y.shape != (len(fold), len(SUPERCLASS_NAMES)) or not np.isin(y, (0, 1)).all()
            or not y.any(axis=1).all() or fold.shape != (len(y),)
            or fold.dtype.kind not in "iu" or set(fold) != set(FOLDS)):
        raise ValueError("Expected aligned labels and five complete folds")
    models = ["T", *arms]
    folds = []
    for i in FOLDS:
        truth = y[fold == i].astype(bool, copy=False)
        outputs = [_load(root, name, i, truth.shape) for name in models]
        folds.append({"outer": i, **_fold(truth, models, outputs)})
    result = {
        "n": len(y), "models": models, "new_arms": [name for name in arms if name != "X"],
        "definitions": {
            "pairs": "Sum of within-fold positive times negative counts. No cross-fold pairs.",
            "loss": "Raw positive below negative costs 1, exact tie 0.5. t_rate = t_loss / pairs.",
            "shared": "Minimum pair loss across T and all new arms, excluding X. Strict inversions "
                      "require every score to invert. A half pair has an inversion or tie on each arm "
                      "and at least one tie. Shared FP and FN require every arm to err at prob > 0.5.",
            "fractions": "Each shared count or mass divided by the corresponding T count or mass. "
                         "Zero denominators give null.",
            "top1": "Per class and fold, ceil(1% of positives) by T loss per negative. Split cutoff "
                    "ties proportionally. Fraction = their shared loss / all shared loss.",
            "cd_dx": "T, D and X only. CD_other uses CD with another abnormal label against CD "
                     "negatives, both excluding NORM. Fixed and introduced are the positive and "
                     "negative parts of T loss minus arm loss per pair. Both is the minimum of the "
                     "two masses per pair. Only is the remainder, as a fraction of that arm's fixes.",
        },
        "folds": folds,
    }
    for section in ("classes", "cd_dx"):
        result[section] = {
            group: {key: sum(f[section][group][key] for f in folds) for key in row}
            for group, row in folds[0][section].items()
        }
    for summary in [result, *folds]:
        _add_rates(summary)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args(argv)
    target = PUBLIC / "overlap_grouped.json"
    if target.exists():
        raise FileExistsError(target)
    result = summarize(*index(), args.arms, OOF)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    print(target)


if __name__ == "__main__":
    main()
