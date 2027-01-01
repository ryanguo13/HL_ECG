"""Fold-local M ranking repairs, threshold changes and private regression indices."""

import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, constraint_pairs as pairs
from .metrics import _decisions, _groups
from .morphology_basis import NAMES
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = ("T", "K", *NAMES)
GROUPS = (*CLASSES, "HYP_no_STTC", "HYP_CD")
FOLLOW = ("M", "Mpruned")
COHORTS = {"new_fn": 43, "recovered_fn": 11}
T, K, M, PRUNED = (MODELS.index(k) for k in ("T", "K", *FOLLOW))
HYP = CLASSES.index("HYP")


def _partition(repair):
    """Split repair mass from T into disjoint layers, even on half ties."""
    k, m, p = repair[[K, M, PRUNED]]
    common = np.minimum(k, m)
    kept = np.minimum(common, p)
    return dict(shared=(common, kept),
                K_only=(k - common, np.minimum(k, p) - kept),
                M_only=(m - common, np.minimum(m, p) - kept))


def _fold(truth, raw, prob):
    """Compute per-pair intersections before aggregation. All costs are doubled."""
    n = len(MODELS)
    loss = np.zeros(n, dtype=np.int64)
    changes = np.zeros((3, n, 3), dtype=np.int64)
    retention = np.zeros((3, 2), dtype=np.int64)
    for _, cost in _loss_blocks(truth, raw):
        loss += cost.sum(axis=(1, 2))
        repaired = np.maximum(cost[T] - cost, 0)
        for i, ref in enumerate((T, K, M)):
            delta = cost[ref] - cost
            changes[i, :, 0] += np.maximum(delta, 0).sum(axis=(1, 2))
            changes[i, :, 1] += np.maximum(-delta, 0).sum(axis=(1, 2))
            changes[i, :, 2] += np.minimum(repaired[ref], repaired).sum(axis=(1, 2))
        for i, layer in enumerate(_partition(repaired).values()):
            retention[i] += [x.sum() for x in layer]

    arms = {}
    for j, name in enumerate(MODELS):
        vs = {}
        for i, ref in enumerate((T, K, M)):
            if ref == j or (ref == K and j == T) or (ref == M and j != PRUNED):
                continue
            fixed, introduced, kept = (changes[i, j] / 2).tolist()
            row = dict(fixed=fixed, introduced=introduced,
                       **pairs._decide(truth, prob[ref], prob[j]))
            if ref != T:
                row["retained_over_T"] = kept
            vs[MODELS[ref]] = row
        arms[name] = dict(loss=float(loss[j] / 2), vs=vs,
                          fn=int((truth & (prob[j] <= .5)).sum()),
                          fp=int((~truth & (prob[j] > .5)).sum()))
    layers = {key: dict(repaired=mass, kept_by_pruned=kept, lost_by_pruned=mass-kept)
              for key, (mass, kept) in zip(("shared", "K_only", "M_only"),
                                           (retention / 2).tolist(), strict=True)}
    pos, neg = int(truth.sum()), int((~truth).sum())
    wrong = (prob > .5) != truth
    return dict(positive=pos, negative=neg, pairs=pos * neg, arms=arms, repairs_from_T=layers,
                both_regressed_from_K=int((~wrong[K] & wrong[M] & wrong[PRUNED]).sum()))


def _summary(rows):
    # Reuse the published J/K accounting checks and only then compute fractions.
    result = pairs._summary(rows)
    for row in (*rows, result["total"]):
        layers = row["repairs_from_T"]
        shared = layers["shared"]
        arms = row["arms"]
        if shared["repaired"] != arms["M"]["vs"]["K"]["retained_over_T"]:
            raise ValueError("Inconsistent common repairs")
        for ref in ("K", "M"):
            unique = layers[ref + "_only"]
            if (unique["repaired"] + shared["repaired"] != arms[ref]["vs"]["T"]["fixed"]
                    or unique["kept_by_pruned"] + shared["kept_by_pruned"]
                    != arms["Mpruned"]["vs"][ref]["retained_over_T"]):
                raise ValueError("Inconsistent pruning retention")
        for layer in layers.values():
            n, kept = layer["repaired"], layer["kept_by_pruned"]
            if not 0 <= kept <= n:
                raise ValueError("Impossible exclusive repair mass")
            layer["kept_fraction"] = kept / n if n else None
    return result


def _track(ids, labels, prob, j_prob, lock):
    mask = labels[:, HYP] & _groups(labels)["HYP_no_STTC"][1]
    j_ok = j_prob[:, HYP] > .5
    k_ok, m_ok, p_ok = prob[[K, M, PRUNED], :, HYP] > .5
    groups = dict(new_fn=mask & j_ok & ~k_ok, recovered_fn=mask & ~j_ok & k_ok)
    result, private = {}, {}
    for key, rows in groups.items():
        n = int(rows.sum())
        if n != lock["losses" if key == "new_fn" else "wins"]:
            raise ValueError("J to K cohort drift")
        result[key] = dict(n=n, both_missed=int((rows & ~m_ok & ~p_ok).sum()),
                           both_detected=int((rows & m_ok & p_ok).sum()))
        private[key] = dict(fit_index=ids[rows].tolist())
        for name, detected in zip(FOLLOW, (m_ok, p_ok), strict=True):
            missed = ids[rows & ~detected].tolist()
            result[key][name] = dict(tp=n - len(missed), fn=len(missed))
            private[key][name + "_fn"] = missed
    return result, private


def _decide(ids, labels, prob):
    """Track row positions, never patient identifiers, for each changed label."""
    result, private = {}, {}
    for new, old in ((M, K), (PRUNED, K), (PRUNED, M)):
        a, b = MODELS[new], MODELS[old]
        decisions = result.setdefault(a, {})[b] = {}
        ledger = private.setdefault(a, {})[b] = {}
        for c, name in enumerate(CLASSES):
            truth, before, after = labels[:, c], prob[old, :, c], prob[new, :, c]
            decisions[name] = _decisions(truth, before, after)
            regression = ((before > .5) == truth) & ((after > .5) != truth)
            ledger[name] = dict(fn=ids[regression & truth].tolist(),
                                fp=ids[regression & ~truth].tolist())
            if int(regression.sum()) != decisions[name]["losses"]:
                raise ValueError("Regression index mismatch")
    return result, private


def _relief(arms):
    old = arms["K"]
    return {k: arms[k]["fn"] < old["fn"] and
            arms[k]["fn"] + arms[k]["fp"] <= old["fn"] + old["fp"] for k in FOLLOW}


def _save(private):
    path = PRIVATE / "morphology_cases.json"
    text = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing private M regressions changed")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")


def audit(folds):
    """Accept assess()['folds']. Only the aggregate return value may be published."""
    locked = constraint.published()["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != locked[k]
                                        for k in ("T", "K")):
        raise ValueError("Missing M arms or changed T/K references")
    records = {**folds, "J": locked["J"]}
    history = _read("k_cases")["folds"]
    y, fold = index()
    groups = {k: [] for k in GROUPS}
    decisions, tracked, private = [], [], []
    for outer in FOLDS:
        ids = np.flatnonzero(fold == outer)
        labels = y[ids].astype(bool)
        scores, probs = pairs._load((*MODELS, "J"), outer, labels.shape, records)
        raw, prob = scores[:-1], probs[:-1]
        if history[outer]["outer"] != outer:
            raise ValueError("Changed J to K fold order")
        lock = history[outer]["comparisons"]["J"]["HYP_no_STTC"]["counts"]["positive"]
        cohorts, positions = _track(ids, labels, prob, probs[-1], lock)
        changes, regressions = _decide(ids, labels, prob)
        decisions.append(changes)
        tracked.append(cohorts)
        private.append(dict(outer=outer, tracked=positions, regressions=regressions))
        masks = _groups(labels)
        for key, rows in groups.items():
            field = "classes" if key in CLASSES else "groups"
            target, mask = (key, np.ones(len(ids), bool)) if field == "classes" else masks[key]
            c = CLASSES.index(target)
            row = _fold(labels[mask, c], raw[:, mask, c], prob[:, mask, c])
            for name, arm in row["arms"].items():
                ref = folds[name][outer][field][key]
                if (any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                        or any(arm[k] != ref[k] for k in ("loss", "fn", "fp"))):
                    raise ValueError(f"Registered counts differ for {name}, {key}, fold {outer}")
            rows.append(row)

    total = _sum_counts(tracked)
    if {k: v["n"] for k, v in total.items()} != COHORTS:
        raise ValueError("Unexpected number of J to K transitions")
    groups = {k: _summary(rows) for k, rows in groups.items()}
    relief = _relief(groups["HYP_no_STTC"]["total"]["arms"])
    _save(private)
    return dict(models=list(MODELS), groups=groups, class_decisions=_sum_counts(decisions),
                tracked=dict(folds=tracked, total=total), threshold_relief=relief,
                definitions=dict(
                    groups="Fit only. Within each held-out fold, count positive below negative as one "
                           "raw ranking error, ties as half. Totals pool counts, mean_rate averages "
                           "fold rates equally. HYP subsets overlap. Null denotes no support.",
                    vs="New arm vs named reference. fixed and introduced are the two positive parts "
                       "of the change in same-pair ranking loss. retained_over_T is the sum of "
                       "pairwise minima of both repairs over T, divided by reference repairs for its fraction.",
                    repairs_from_T="Shared is the pairwise minimum of K and M repairs over T. Each "
                                   "exclusive layer is the remainder. Pruning retains shared mass first "
                                   "on each pair, then exclusive mass. No cross-pair or cross-fold matching.",
                    decisions="Strict p > 0.5. Wins correct old errors, losses regress old correct labels. "
                              "both_regressed_from_K counts K-correct decisions lost by M and Mpruned.",
                    tracked="HYP positives without STTC lost or recovered by J to K. Counts are in "
                            "outer-fold order, followed by totals. Individual indices remain private.",
                    threshold_relief="HYP without STTC only. Fewer FN than K and no increase in FN + FP."))
