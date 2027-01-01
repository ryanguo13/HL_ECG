"""Fit-only N pair accounting and private threshold changes for both deletions."""

import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, constraint_pairs as pairs
from .metrics import _decisions, _groups
from .morphology_cases import COHORTS, HYP
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts
from .voltage_design import NAMES

MODELS = ("T", "K", *NAMES)
GROUPS = ("HYP_no_STTC", "HYP_CD", "HYP")
DELETIONS = ("NS", "NC")
FOLLOW = ("N", *DELETIONS)
COMPARISONS = tuple((name, "K") for name in FOLLOW) + tuple((name, "N") for name in DELETIONS)


def _fold(truth, raw, prob):
    """Keep the standard T/K ledger and add both direct N-to-deletion comparisons."""
    row = pairs._fold(truth, raw, prob, MODELS, ("T", "K"))
    arms = row["arms"]
    arms["T"]["vs"].clear()
    del arms["K"]["vs"]["K"]
    # All intersections must use the same pair, including half-loss ties.
    indices = [MODELS.index(k) for k in ("T", *FOLLOW)]
    counts = np.zeros((len(DELETIONS), 3), dtype=np.int64)
    for _, cost in _loss_blocks(truth, raw[indices]):
        t, n = cost[:2]
        cuts = cost[2:]
        delta = n - cuts
        shared = np.minimum(np.maximum(t - n, 0), np.maximum(t - cuts, 0))
        for k, mass in enumerate((np.maximum(delta, 0), np.maximum(-delta, 0), shared)):
            counts[:, k] += mass.sum(axis=(1, 2))
    for name, (fixed, introduced, retained) in zip(DELETIONS, (counts / 2).tolist(), strict=True):
        decisions = pairs._decide(truth, prob[indices[1]], prob[MODELS.index(name)])
        arms[name]["vs"]["N"] = dict(fixed=fixed, introduced=introduced,
                                      retained_over_T=retained, **decisions)
    return row


def _track(ids, labels, prob, j_prob, lock):
    eligible = labels[:, HYP] & _groups(labels)["HYP_no_STTC"][1]
    j, k = j_prob[:, HYP] > .5, prob[MODELS.index("K"), :, HYP] > .5
    result, private = {}, {}
    for key, mask, count in (("new_fn", eligible & j & ~k, lock["losses"]),
                             ("recovered_fn", eligible & ~j & k, lock["wins"])):
        n = int(mask.sum())
        if n != count:
            raise ValueError("Changed J to K cohort")
        result[key] = dict(n=n)
        private[key] = dict(fit_index=ids[mask].tolist())
        for name in FOLLOW:
            missed = ids[mask & (prob[MODELS.index(name), :, HYP] <= .5)].tolist()
            result[key][name] = dict(tp=n - len(missed), fn=len(missed))
            private[key][name + "_fn"] = missed
    return result, private


def _changes(ids, labels, prob):
    """Keep fold-local fit positions for every new and repaired FP/FN, never in the report."""
    counts, regressions, repairs = {}, {}, {}
    for new, old in COMPARISONS:
        before, after = prob[[MODELS.index(old), MODELS.index(new)]]
        decisions = counts.setdefault(new, {})[old] = {}
        lost = regressions.setdefault(new, {})[old] = {}
        won = repairs.setdefault(new, {})[old] = {}
        for c, cls in enumerate(CLASSES):
            y, a, b = labels[:, c], before[:, c], after[:, c]
            decisions[cls] = _decisions(y, a, b)
            wrong_a, wrong_b = (a > .5) != y, (b > .5) != y
            for ledger, key, mask in ((lost, "losses", ~wrong_a & wrong_b), (won, "wins", wrong_a & ~wrong_b)):
                ledger[cls] = dict(fn=ids[mask & y].tolist(), fp=ids[mask & ~y].tolist())
                if int(mask.sum()) != decisions[cls][key]:
                    raise ValueError("Decision ledger mismatch")
    return counts, regressions, repairs


def _save(private):
    path = PRIVATE / "voltage_cases.json"
    text = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing private N regressions changed")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")


def audit(folds):
    """Accept assess()['folds'] for T, K and the six N arms. Return aggregates only."""
    locked = constraint.published()["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != locked[k]
                                        for k in ("T", "K")):
        raise ValueError("Missing N arms or changed T/K references")
    records = {**folds, "J": locked["J"]}
    history = _read("k_cases")["folds"]
    y, fold = index()
    groups = {key: [] for key in GROUPS}
    decisions, tracked, private = [], [], []
    for i in FOLDS:
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        scores, probs = pairs._load((*MODELS, "J"), i, labels.shape, records)
        if history[i]["outer"] != i:
            raise ValueError("Changed J to K fold order")
        lock = history[i]["comparisons"]["J"]["HYP_no_STTC"]["counts"]["positive"]
        cohorts, positions = _track(ids, labels, probs[:-1], probs[-1], lock)
        changes, losses, wins = _changes(ids, labels, probs[:-1])
        tracked.append(cohorts)
        decisions.append(changes)
        private.append(dict(outer=i, tracked=positions, regressions=losses, repairs=wins))
        masks = _groups(labels)
        for key, rows in groups.items():
            field = "classes" if key == "HYP" else "groups"
            mask = np.ones(len(ids), bool) if key == "HYP" else masks[key][1]
            row = _fold(labels[mask, HYP], scores[:-1, mask, HYP], probs[:-1, mask, HYP])
            for name, arm in row["arms"].items():
                ref = folds[name][i][field][key]
                if (any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                        or any(arm[k] != ref[k] for k in ("loss", "fn", "fp"))):
                    raise ValueError(f"Registered counts differ for {name}, {key}, fold {i}")
            rows.append(row)

    total = _sum_counts(tracked)
    if {k: v["n"] for k, v in total.items()} != COHORTS:
        raise ValueError("Unexpected number of J to K transitions")
    groups = {k: pairs._summary(rows) for k, rows in groups.items()}
    arms = groups["HYP_no_STTC"]["total"]["arms"]
    baseline = arms["K"]
    relief = {k: arms[k]["fn"] < baseline["fn"] and
              arms[k]["fn"] + arms[k]["fp"] <= baseline["fn"] + baseline["fp"] for k in FOLLOW}
    _save(private)
    return dict(models=list(MODELS), groups=groups, class_decisions=_sum_counts(decisions),
                tracked=dict(folds=tracked, total=total), threshold_relief=relief,
                definitions=dict(
                    groups="Within held-out fit folds only. A raw positive below a negative costs 1, "
                           "ties cost 0.5. Pool counts and average rates equally over folds. Groups "
                           "overlap. Null denotes an unsupported rate or fraction.",
                    vs="Each arm against the named reference. Fixed and introduced are the positive "
                       "parts of reference loss minus arm loss and its reverse. Retention over T "
                       "sums pairwise minima of both improvements over T. Divide by reference "
                       "repairs over T for its fraction. NS and NC also compare directly with N.",
                    decisions="Strict calibrated probability > 0.5. Wins repair prior errors, losses "
                              "add errors. Only aggregate counts are public.",
                    tracked="HYP positives without STTC newly missed or recovered by J to K. For each "
                            "cohort report N, NS and NC decisions in outer-fold order and overall.",
                    threshold_relief="Fewer HYP misses without STTC than K and no increase in FN + FP."))
