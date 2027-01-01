"""AB grouped-fit joint errors, deletion controls and fixed J-to-K HYP cohorts."""

import json

import numpy as np

from . import constraint, enrichment_cases as codec
from .constraint_pairs import _load
from .enrichment_cases import BITS, CLASSES, _dense, _hist, _partition, _sparse
from .morphology_cases import COHORTS, HYP
from .observe import index
from .order_ledger import _read
from .split import FOLDS, PRIVATE
from .subspace_cases import HYP_NEG, _check_subset
from .trajectory_pairs import _sum_counts

MODELS = ("T", "K", "P", "AB", "ABalt", "ABabs", "ABmean", "ABpool", "ABq", "ABs", "ABoff")
BASES = MODELS[:4]
REFS = MODELS[:3]
OTHER_REST = "MI_other_rest"
GROUPS = (*codec.GROUPS, HYP_NEG, OTHER_REST)
# The V codec only uses positional error bits. Both ledgers reserve the first
# four slots for T, K, P and the candidate. No V predictions enter this audit.
SLOTS = dict(zip(codec.MODELS, MODELS, strict=True))
if tuple(SLOTS[k] for k in codec.BASES) != BASES or codec.BASES[:3] != REFS:
    raise ValueError("Incompatible reference layout")


def _masks(labels):
    masks = codec._masks(labels)
    norm, mi, sttc, cd, hyp = labels.T
    masks[HYP_NEG] = ("MI", masks["MI_only"][1] & (mi | hyp))
    masks[OTHER_REST] = ("MI", (mi & (sttc | cd | hyp)) | (~mi & ~norm & ~hyp & (sttc | cd)))
    return masks


def _counts(part):
    row = codec._counts(part)
    row["arms"] = {SLOTS[k]: {**a, "vs": {SLOTS[b]: v for b, v in a["vs"].items()}}
                   for k, a in row["arms"].items()}
    rank = _dense(part["rank2"], 2 * row["pairs"])
    before, after = BITS[MODELS.index("ABoff")], BITS[MODELS.index("AB")]
    states = dict(fixed=before & ~after, introduced=~before & after,
                  shared=before & after, kept_correct=~before & ~after)
    row["off_to_ab"] = {
        state: {k: dict(correct=int(rank[mask & ~err].sum()) / 2,
                        wrong=int(rank[mask & err].sum()) / 2)
                for k, err in zip(MODELS, BITS, strict=True)}
        for state, mask in states.items()}
    return row


def _summary(parts):
    rows = [_counts(p) for p in parts]
    rates = {k: float(np.mean([r["arms"][k]["loss"] / r["pairs"] for r in rows]))
             if all(r["pairs"] for r in rows) else None for k in MODELS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=_sum_counts(rows), mean_rate=rates, patterns=parts)


def _changes(ids, labels, prob):
    return {field: {SLOTS[name]: {SLOTS[base]: row for base, row in refs.items()}
                    for name, refs in arms.items()}
            for field, arms in codec._changes(ids, labels, prob).items()}


def _track(ids, labels, prob, jprob, old):
    eligible = labels[:, HYP] & ~labels[:, CLASSES.index("STTC")]
    hit = prob[:, :, HYP] > .5
    j, k = jprob[:, HYP] > .5, hit[MODELS.index("K")]
    patterns, positions = {}, {}
    for key, change in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        mask = eligible & change
        private = dict(fit_index=ids[mask].tolist())
        for name, result in zip(MODELS[2:], hit[2:], strict=True):
            private[name + "_fn"] = ids[mask & ~result].tolist()
        if any(private[field] != old[key][field] for field in ("fit_index", "P_fn")):
            raise ValueError("Different J/K/P HYP identities")
        positions[key] = private
        patterns[key] = _sparse(_hist(~hit[:, mask]))
    return patterns, positions


def _tracked(patterns):
    old = _read("occupancy_cases")["tracked"]["folds"]
    rows = []
    for _, part, prior in zip(FOLDS, patterns, old, strict=True):
        if set(part) != set(COHORTS):
            raise ValueError("Missing J/K cohort")
        row = {}
        for key, counts in part.items():
            n = prior[key]["n"]
            hist = _dense(counts, n)
            if int(hist[BITS[1]].sum()) != (n if key == "new_fn" else 0):
                raise ValueError("Inconsistent K transition")
            cohort = dict(n=n)
            for name, miss in zip(MODELS[2:], BITS[2:], strict=True):
                result = dict(tp=int(hist[~miss].sum()), fn=int(hist[miss].sum()))
                for ref in ("P", "AB"):
                    other = BITS[MODELS.index(ref)]
                    result["both_tp_with_" + ref] = int(hist[~miss & ~other].sum())
                    result["both_fn_with_" + ref] = int(hist[miss & other].sum())
                cohort[name] = result
            if cohort["P"]["tp"] != prior[key]["P"]["tp"]:
                raise ValueError("Changed P historical decisions")
            row[key] = cohort
        rows.append(row)
    total = _sum_counts(rows)
    if {k: r["n"] for k, r in total.items()} != COHORTS:
        raise ValueError("Different J/K HYP totals")
    return dict(folds=rows, total=total, patterns=patterns)


def _check_mi(parts, cells, previous):
    """Reconcile the new slice with the disjoint MI-only and NORM strata."""
    all_mi, single, norm, hyp, rest = (parts[k] for k in ("MI", "MI_only", "MI_norm", HYP_NEG, OTHER_REST))
    _check_subset(hyp, single, cells)
    if (rest["positive"] != previous["other_non_norm"]["positive"]
            or rest["negative"] + hyp["negative"] != single["negative"]
            or rest["negative"] != sum(c["negative"] for k, c in cells.items() if "HYP" not in k)
            or norm["fn"] != all_mi["fn"]
            or _dense(rest["fp"], rest["negative"]).tolist() != (
                _dense(single["fp"], single["negative"]) - _dense(hyp["fp"], hyp["negative"])).tolist()):
        raise ValueError("Different complementary MI support or decisions")
    # Both positive groups lie in all MI positives. The only possible extra
    # rows have just MI and NORM. All three pair sets below are disjoint.
    for field, groups in (("fn", (single, rest)), ("fp", (single, norm)),
                          ("rank2", (single, rest, norm))):
        remaining = all_mi[field].copy()
        for group in groups:
            for mask, count in group[field].items():
                if count > remaining.get(mask, 0):
                    raise ValueError("Overlapping or inconsistent MI patterns")
                remaining[mask] -= count
    if any(t < a + b + c for t, a, b, c in zip(
            all_mi["ties"], single["ties"], rest["ties"], norm["ties"], strict=True)):
        raise ValueError("Inconsistent MI subset ties")


def check_public(cases, folds):
    """Rebuild all AB comparisons from sparse public patterns, without private records."""
    if (set(folds) != set(MODELS) or cases["models"] != list(MODELS)
            or set(cases["groups"]) != set(GROUPS)):
        raise ValueError("Missing AB comparison or group")
    mi = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    groups = cases["groups"]
    for group, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AB aggregate patterns disagree with summary")
        if group in (HYP_NEG, OTHER_REST, "MI_norm"):
            continue
        for i, row in zip(FOLDS, panel["folds"], strict=True):
            for name, arm in row["arms"].items():
                source = folds[name][i]
                ref = source["classes" if group in CLASSES else "groups"][group]
                if (source["fold"] != i or any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                        or any(arm[k] != ref[k] for k in ("loss", "ties", "fn", "fp"))
                        or name != "T" and any(arm["vs"]["T"][k] != ref[k] for k in
                                               ("fixed", "introduced", "shared", "wins", "losses", "both_wrong"))):
                    raise ValueError("AB paired errors disagree with grouping ledger")
    for i, cell, previous in zip(FOLDS, cells, mi, strict=True):
        codec._check_norm(groups["MI_norm"]["folds"][i], previous)
        _check_mi({k: panel["patterns"][i] for k, panel in groups.items()}, cell, previous)
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("Different MI vs pure NORM rates")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different HYP cohort intersections")


def audit(folds):
    prior = _read("grouped_occupancy")["folds"]
    if (set(folds) != set(MODELS)
            or any(json.loads(json.dumps(folds[k])) != prior[k] for k in REFS)):
        raise ValueError("Invalid AB references")
    y, fold = index()
    locked = {**folds, "J": constraint.published()["folds"]["J"]}
    old = json.loads((PRIVATE / "occupancy_cases.json").read_bytes())
    groups, tracked, private = {g: [] for g in GROUPS}, [], []
    for i, earlier in zip(FOLDS, old, strict=True):
        if earlier["outer"] != i:
            raise ValueError("Historical cohort order changed")
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        raw, prob = _load((*MODELS, "J"), i, labels.shape, locked)
        cohorts, positions = _track(ids, labels, prob[:-1], prob[-1], earlier["tracked"])
        tracked.append(cohorts)
        private.append(dict(outer=i, tracked=positions, **_changes(ids, labels, prob[:-1])))
        for g, (target, mask) in _masks(labels).items():
            c = CLASSES.index(target)
            groups[g].append(_partition(labels[mask, c], raw[:-1, mask, c], prob[:-1, mask, c]))
    panels = {g: _summary(parts) for g, parts in groups.items()}
    cases = dict(models=list(MODELS), groups=panels, mi_norm_rate=dict(panels["MI_norm"]["mean_rate"]),
                 tracked=_tracked(tracked), definitions=dict(
                     ranking="Grouped fit only. Compare raw scores within fold. Positive below negative "
                             "costs one, equal costs half. Fold rates have equal weight, null if unsupported.",
                     MI_norm="All MI positives vs pure NORM negatives.",
                     MI_only_HYP_neg="MI-only positives vs HYP positives without MI or NORM.",
                     MI_other_rest="MI with STTC, CD or HYP vs negatives without MI, NORM or HYP.",
                     patterns="Error bits in model order. Two half-layers per pair at loss > 0 and > 0.5. "
                              "FN and FP are record counts using calibrated probability strictly above 0.5.",
                     vs="New versus reference. Retained_over_X intersects both repairs relative to X.",
                     off_to_ab="For each ABoff to AB transition, correct and wrong pair mass for every arm.",
                     tracked="HYP positives without STTC missed or recovered from J to K. Joint misses "
                             "are counted on the original cohorts, with intersections against P and AB."))
    check_public(cases, folds)
    path = PRIVATE / "direction_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AB changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
