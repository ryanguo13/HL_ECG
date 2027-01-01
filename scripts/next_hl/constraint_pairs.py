"""Within-fold raw ranking changes and paired p > 0.5 decisions for J and K."""

import numpy as np

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint
from .decide import prediction
from .metrics import _decisions, _groups
from .observe import index
from .overlap import _loss_blocks
from .split import FOLDS
from .trajectory_pairs import DIGESTS, _sum_counts

REFERENCES = ("T", "Hloop", "Irel")


def _decide(truth, old, new):
    row = _decisions(truth, old, new)
    return {key: row[key] for key in ("wins", "losses", "both_wrong")}


def _fold(truth, raw, prob, models, refs):
    """Accumulate half-loss integers. Do all repair intersections before summing."""
    if tuple(models[:len(refs)]) != refs or (refs[:3] != REFERENCES and refs != ("T", "K")):
        raise ValueError("Unexpected reference order")
    positive, negative = int(truth.sum()), int((~truth).sum())
    fields = ("fixed", "introduced", "retained_over_T", "retained_over_Hloop")
    count = np.zeros((len(refs), len(fields), len(models)), dtype=np.int64)
    loss = np.zeros(len(models), dtype=np.int64)
    for _, cost in _loss_blocks(truth, raw):
        loss += cost.sum(axis=(1, 2), dtype=np.int64)
        vs_t = np.maximum(cost[0] - cost, 0)
        vs_h = np.maximum(cost[1] - cost, 0)
        for r in range(len(refs)):
            delta = cost[r] - cost
            count[r, 0] += np.maximum(delta, 0).sum(axis=(1, 2), dtype=np.int64)
            count[r, 1] += np.maximum(-delta, 0).sum(axis=(1, 2), dtype=np.int64)
            if r > 0:
                count[r, 2] += np.minimum(vs_t[r], vs_t).sum(axis=(1, 2), dtype=np.int64)
            if r > 1:
                count[r, 3] += np.minimum(vs_h[r], vs_h).sum(axis=(1, 2), dtype=np.int64)
    arms = {}
    for i, name in enumerate(models):
        vs = {}
        for r, ref in enumerate(refs):
            size = min(2 + r, len(fields))
            values = dict(zip(fields[:size], (count[r, :size, i] / 2).tolist(), strict=True))
            vs[ref] = dict(**values, **_decide(truth, prob[r], prob[i]))
        arms[name] = dict(loss=float(loss[i] / 2), vs=vs,
                          fn=int((truth & (prob[i] <= .5)).sum()),
                          fp=int((~truth & (prob[i] > .5)).sum()))
    return dict(positive=positive, negative=negative, pairs=positive * negative, arms=arms)


def _finish(row):
    arms = row["arms"]
    for arm in arms.values():
        for ref, d in arm["vs"].items():
            base = arms[ref]
            if arm["loss"] != base["loss"] - d["fixed"] + d["introduced"]:
                raise ValueError("Pair accounting mismatch")
            if (base["fn"] + base["fp"] != d["wins"] + d["both_wrong"]
                    or arm["fn"] + arm["fp"] != d["losses"] + d["both_wrong"]):
                raise ValueError("Decision accounting mismatch")
            # Minimum correct mass on the same pair, including half of a tie.
            d["kept_correct"] = row["pairs"] - base["loss"] - d["introduced"]
            for ancestor in ("T", "Hloop"):
                field = "retained_over_" + ancestor
                if field in d:
                    denom = base["vs"][ancestor]["fixed"]
                    if d[field] > min(denom, arm["vs"][ancestor]["fixed"]):
                        raise ValueError("Impossible retained repairs")
                    d[field + "_fraction"] = d[field] / denom if denom else None


def _summary(rows):
    total = _sum_counts(rows)
    for outer, row in zip(FOLDS, rows, strict=True):
        row["outer"] = outer
        _finish(row)
    _finish(total)
    # Pooled pair counts and equal-fold ranking rates answer different questions.
    rates = {name: (float(np.mean([r["arms"][name]["loss"] / r["pairs"] for r in rows]))
                    if all(r["pairs"] for r in rows) else None) for name in total["arms"]}
    return dict(folds=rows, total=total, mean_rate=rates)


def _load(models, outer, shape, folds):
    scores, probs = [], []
    for k in models:
        raw, prob, saved = prediction(k, outer)
        rows = folds[k]
        if (len(rows) != len(FOLDS) or rows[outer]["fold"] != outer
                or any(rows[outer][h] != saved[h] for h in DIGESTS)
                or any(a.shape != shape or not np.isfinite(a).all() for a in (raw, prob))
                or ((prob < 0) | (prob > 1)).any()):
            raise ValueError(f"Changed predictions for {k}, fold {outer}")
        scores.append(raw)
        probs.append(prob)
    return np.stack(scores), np.stack(probs)


def _audit(folds, refs, candidates):
    models = refs + candidates
    y, fold = index()
    groups = {k: [] for k in constraint.GROUPS}
    decisions = []
    for outer in FOLDS:
        labels = y[fold == outer].astype(bool)
        raw, prob = _load(models, outer, labels.shape, folds)
        masks = _groups(labels)
        for key, rows in groups.items():
            target, mask = masks[key]
            c = CLASSES.index(target)
            row = _fold(labels[mask, c], raw[:, mask, c], prob[:, mask, c], models, refs)
            for name, arm in row["arms"].items():
                lock = folds[name][outer]["groups"][key]
                if (any(row[f] != lock[f] for f in ("positive", "negative", "pairs"))
                        or any(arm[f] != lock[f] for f in ("loss", "fn", "fp"))):
                    raise ValueError(f"Registered counts differ for {name}, {key}, fold {outer}")
            rows.append(row)
        decisions.append({name: {
            ref: {cls: _decide(labels[:, c], prob[r, :, c], prob[i, :, c])
                  for c, cls in enumerate(CLASSES)}
            for r, ref in enumerate(refs)} for i, name in enumerate(models)})
    return dict(models=list(models), references=list(refs),
                groups={k: _summary(rows) for k, rows in groups.items()},
                class_decisions=_sum_counts(decisions),
                definitions=dict(
                    loss="Fit only. Positive below negative costs 1, tie 0.5, using raw scores. "
                         "Pairs never cross folds. Total sums within-fold counts. mean_rate averages "
                         "the five loss rates equally, null if any fold lacks pairs. Groups can overlap.",
                    vs="Relative to each named reference, fixed and introduced sum positive parts of "
                       "reference minus arm loss and vice versa. kept_correct sums minimum correct "
                       "mass (one minus loss) on the same pair.",
                    retained="retained_over_X sums the per-pair minimum of reference and arm repairs "
                             "against X. Divide by all reference repairs against X for the fraction. "
                             "Zero denominator gives null.",
                    decisions="Strict calibrated p > 0.5. Wins correct reference errors, losses add "
                              "errors, both_wrong counts shared errors. class_decisions pools each "
                              "whole class over all held-out records."))


def analyze():
    """Use all nine registered main arms. Joint-penalty controls are checked upstream."""
    folds = constraint.published()["folds"]
    return _audit(folds, REFERENCES, constraint.NAMES)


def compare_pruned(winner, pruned, folds):
    """Accept an assess()-style folds mapping. Compare directly with the selected full arm."""
    if winner not in constraint.CANDIDATES or pruned != winner + "pruned":
        raise ValueError("Expected a registered candidate and its qr deletion")
    locked = constraint.published()["folds"]
    refs = REFERENCES + (winner,)
    for k in refs:
        if any(a["fold"] != b["fold"] or any(a[h] != b[h] for h in DIGESTS)
               for a, b in zip(folds[k], locked[k], strict=True)):
            raise ValueError(f"Changed pruning reference {k}")
    return _audit(folds, refs, (pruned,))
