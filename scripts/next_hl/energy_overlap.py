"""Same-pair changes from K and same-record HYP recoveries, grouped fit only."""

from itertools import combinations
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import coherence, constraint
from .c_cube import publish
from .constraint_pairs import _load
from .metrics import _groups
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

ARMS = ("O", "Oshift", "Oenergy", "Ocommon")
MODELS = ("K", *ARMS)
GROUPS = (*CLASSES, *constraint.GROUPS)
MASKS = tuple(f"{i:04b}" for i in range(16))
COHORTS = {"new_fn": 43, "recovered_fn": 11}


def _histogram(bits):
    """Index bins by binary strings in model order, first arm most significant."""
    code = np.zeros(bits.shape[1:], np.uint8)
    for bit in bits:
        code <<= 1
        code |= bit
    return np.bincount(code.ravel(), minlength=2 ** len(bits))


def _fold(truth, raw):
    """Partition the two half-loss layers separately. Bin 0000 denotes no change."""
    n = int(truth.sum())
    if not 0 < n < len(truth):
        raise ValueError("Missing positive or negative in an outer fold")
    counts = np.zeros(32, np.int64)
    ties = np.zeros(len(MODELS), np.int64)
    for _, cost in _loss_blocks(truth, raw):
        ties += (cost == 1).sum(axis=(1, 2))
        # Weight 1/2 on each of {loss >= 1/2} and {loss == 1}. This preserves
        # the per-pair minimum of repair masses (also when several arms tie).
        counts += _histogram(cost > 0) + _histogram(cost > 1)
    # K wrong: complement the other four error bits to obtain repair bits.
    return dict(positive=n, negative=len(truth) - n, pairs=n * (len(truth) - n),
                ties=dict(zip(MODELS, ties.tolist(), strict=True)),
                fixed=dict(zip(MASKS, (counts[16:][::-1] / 2).tolist(), strict=True)),
                introduced=dict(zip(MASKS, (counts[:16] / 2).tolist(), strict=True)))


def _mass(hist, *names):
    if "K" in names:
        return 0.
    cols = [ARMS.index(k) for k in names]
    return sum(n for mask, n in hist.items() if all(mask[i] == "1" for i in cols))


def _counts(row):
    fixed, added = row["fixed"], row["introduced"]
    base = sum(fixed.values())
    arms = {}
    for name in MODELS:
        f, a = _mass(fixed, name), _mass(added, name)
        arms[name] = dict(loss=base - f + a, fixed=f, introduced=a, net=f - a)
        if name in ARMS:
            only = MASKS[8 >> ARMS.index(name)]
            arms[name].update(unique_fixed=fixed[only], unique_introduced=added[only])
    direct = {}
    for left, right in combinations(MODELS, 2):
        shared_f, shared_a = _mass(fixed, left, right), _mass(added, left, right)
        # Switching left -> right repairs a K error newly fixed on the right,
        # or undoes an introduced error confined to the left of this comparison.
        f = arms[right]["fixed"] - shared_f + arms[left]["introduced"] - shared_a
        a = arms[left]["fixed"] - shared_f + arms[right]["introduced"] - shared_a
        direct[left + "_to_" + right] = dict(
            fixed=f, introduced=a, net=f - a, shared_loss=arms[left]["loss"] - f,
            both_fixed_over_K=shared_f, both_introduced_over_K=shared_a)
    return dict(arms=arms, direct=direct, all_fixed=fixed["1111"], all_introduced=added["1111"],
                none_fixed=fixed["0000"], none_introduced=added["0000"])


def _summary(rows):
    total = _sum_counts(rows)
    counts = [_counts(r) for r in rows]

    def mean_rate(fn):
        return float(np.mean([fn(c) / r["pairs"] for r, c in zip(rows, counts, strict=True)]))

    gain = {k: mean_rate(lambda c: c["arms"][k]["net"]) for k in ARMS}
    shared = {}
    for k in _counts(total)["direct"]:
        if k.startswith("K_to_"):
            continue
        shared[k] = mean_rate(lambda c: c["direct"][k]["both_fixed_over_K"]
                              - c["direct"][k]["both_introduced_over_K"])
    shared["all"] = mean_rate(lambda c: c["all_fixed"] - c["all_introduced"])
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=total, **_counts(total), mean_auroc_gain=gain, mean_shared_gain=shared)


def _track(ids, labels, prob, old):
    """Check the original local positions, releasing only counts by TP pattern."""
    c = CLASSES.index("HYP")
    eligible = labels[:, c] & _groups(labels)["HYP_no_STTC"][1]
    k, *arms, j = prob[:, :, c] > .5
    result = {}
    for key, change in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        mask = eligible & change
        registered = old[key]
        if registered["fit_index"] != ids[mask].tolist() or any(
                registered[name + "_fn"] != ids[mask & ~tp].tolist()
                for name, tp in zip(ARMS, arms, strict=True)):
            raise ValueError("HYP record identities differ from original local ledger")
        result[key] = dict(zip(MASKS, _histogram(np.stack(arms)[:, mask]).tolist(), strict=True))
    return result


def _tracked(rows):
    result = dict(folds=rows, total=_sum_counts(rows), intersections={})
    for key, hist in result["total"].items():
        if sum(hist.values()) != COHORTS[key]:
            raise ValueError("J/K cohort size changed")
        result["intersections"][key] = {
            a + "_and_" + b: dict(
                both_tp=_mass(hist, a, b), both_fn=sum(hist.values()) - _mass(hist, a)
                - _mass(hist, b) + _mass(hist, a, b))
            for a, b in combinations(ARMS, 2)}
    return result


def _check_fold(g, i, r, folds, pairs, cases):
    section = "classes" if g in CLASSES else "groups"
    if (r["pairs"] != r["positive"] * r["negative"] or r["pairs"] <= 0
            or set(r["ties"]) != set(MODELS)
            or any(set(r[d]) != set(MASKS) or any(n < 0 or n * 2 % 1 for n in r[d].values())
                   for d in ("fixed", "introduced"))
            or sum(r["fixed"].values()) + sum(r["introduced"].values()) != r["pairs"]):
        raise ValueError("Invalid same-pair partition")
    counts = _counts(r)
    for k, a in counts["arms"].items():
        ref = folds[k][i][section][g]
        if (folds[k][i]["fold"] != i or a["loss"] != ref["loss"] or r["ties"][k] != ref["ties"]
                or any(r[f] != ref[f] for f in ("positive", "negative", "pairs"))):
            raise ValueError("Published raw loss or support differs")
        if g in constraint.GROUPS and k != "K":
            vs = pairs["groups"][g]["folds"][i]["arms"][k]["vs"]["K"]
            if any(vs[d] != a[d] for d in ("fixed", "introduced")):
                raise ValueError("Published change from K differs")
    if g in cases["groups"]:
        original = cases["groups"][g]["folds"][i]["arms"]
        for left, right in combinations(MODELS, 2):
            before, after = original[left]["vs"], original[right]["vs"]
            direct = counts["direct"][left + "_to_" + right]
            if left in after:
                vs = after[left]
                expected = vs["fixed"], vs["introduced"]
            elif right in before:
                vs = before[right]
                expected = vs["introduced"], vs["fixed"]
            else:
                continue
            if ((direct["fixed"], direct["introduced"]) != expected
                    or vs.get("retained_over_K", 0) != direct["both_fixed_over_K"]):
                raise ValueError("Published direct MI comparison differs")


def check_public(report):
    """Reconstruct all summaries from the disjoint bins, without private records."""
    folds = _read("grouped_coherence")["folds"]
    pairs, cases = _read("coherence_pairs"), _read("coherence_cases")
    if report["order"] != list(ARMS) or set(report["groups"]) != set(GROUPS):
        raise ValueError("Changed arm order or missing group")
    for g, panel in report["groups"].items():
        rows = []
        for i, row in zip(FOLDS, panel["folds"], strict=True):
            _check_fold(g, i, row, folds, pairs, cases)
            rows.append({k: v for k, v in row.items() if k != "outer"})
        if panel != _summary(rows):
            raise ValueError("Overlap summary does not match folds")
    tracked = report["tracked"]
    for row, old in zip(tracked["folds"], cases["tracked"]["folds"], strict=True):
        for key in COHORTS:
            h = row[key]
            if (set(h) != set(MASKS) or any(not isinstance(v, int) or v < 0 for v in h.values())
                    or sum(h.values()) != old[key]["n"]
                    or any(_mass(h, k) != old[key][k]["tp"] for k in ARMS)):
                raise ValueError("Published HYP recoveries differ")
    if tracked != _tracked(tracked["folds"]):
        raise ValueError("HYP overlap totals changed")


def analyze():
    folds = {**constraint.published()["folds"], **coherence.locked()}
    private = json.loads((PRIVATE / "coherence_cases.json").read_bytes())
    y, fold = index()
    groups, tracked = {g: [] for g in GROUPS}, []
    for i, old in zip(FOLDS, private, strict=True):
        if old["outer"] != i:
            raise ValueError("Wrong local cohort fold")
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        raw, prob = _load((*MODELS, "J"), i, labels.shape, folds)
        masks = _groups(labels)
        for g in GROUPS:
            target, mask = (g, slice(None)) if g in CLASSES else masks[g]
            c = CLASSES.index(target)
            groups[g].append(_fold(labels[mask, c], raw[:-1, mask, c]))
        tracked.append(_track(ids, labels, prob, old["tracked"]))
    report = dict(
        order=list(ARMS), groups={g: _summary(rows) for g, rows in groups.items()},
        tracked=_tracked(tracked),
        definitions=dict(
            masks="Bits in order, 1 if that arm changed K's ranking in the stated direction. "
                  "Each within-fold raw pair contributes two half units, split at loss >0 and >0.5. "
                  "Fixed 0000 is wrong in all five, introduced 0000 correct in all five.",
            counts="Pool fold counts. Unique excludes all three other arms. Direct runs left to right. "
                   "Both_fixed and both_introduced intersect changes over K on the same pair.",
            gain="Mean over folds of (fixed - introduced) / pairs vs K. Shared gains use intersections "
                 "of the named arms, including any further arms that agree.",
            tracked="HYP positives without STTC newly missed or recovered from J to K. "
                    "Here a bit is 1 for calibrated p > 0.5. Folds in order 0 to 4."))
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("energy_overlap", analyze())
    print("Verified five outer folds, nine groups and both HYP cohorts.")
