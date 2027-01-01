"""AA grouped-fit paired ranking, deletion controls and HYP decision regressions."""

import json

import numpy as np

from . import constraint, enrichment_cases as previous
from .constraint_pairs import _load
from .enrichment_cases import BITS, CLASSES, _dense, _hist, _partition, _sparse
from .morphology_cases import COHORTS, HYP
from .observe import index
from .order_ledger import _read
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = ("T", "K", "P", "AA", "AAlow", "AAperm", "AAopen", "AAmi0", "AAhalf", "AAall", "AAoff")
BASES = MODELS[:4]
REFS = BASES[:3]
HYP_NEG = "MI_only_HYP_neg"
GROUPS = (*previous.GROUPS, HYP_NEG)
# Both experiments use the same positional 11-bit ledger with the first four
# slots as references. Translate its keys only, never reuse V predictions.
SLOTS = dict(zip(previous.MODELS, MODELS, strict=True))
if previous.BASES != previous.MODELS[:4] or previous.BASES[:3] != REFS:
    raise ValueError("Incompatible reference layout")


def _masks(labels):
    masks = previous._masks(labels)
    mi = labels[:, CLASSES.index("MI")]
    masks[HYP_NEG] = ("MI", masks["MI_only"][1] & (mi | labels[:, HYP]))
    return masks


def _counts(part):
    row = previous._counts(part)
    row["arms"] = {SLOTS[name]: {**arm, "vs": {SLOTS[k]: v for k, v in arm["vs"].items()}}
                   for name, arm in row["arms"].items()}
    rank = _dense(part["rank2"], 2 * row["pairs"])
    before, after, off = (BITS[MODELS.index(k)] for k in ("AAopen", "AA", "AAmi0"))
    states = dict(fixed=before & ~after, introduced=~before & after,
                  shared=before & after, kept_correct=~before & ~after)
    row["open_to_aa"] = {k: dict(mi0_correct=int(rank[mask & ~off].sum()) / 2,
                                 mi0_wrong=int(rank[mask & off].sum()) / 2)
                         for k, mask in states.items()}
    return row


def _summary(parts):
    rows = [_counts(p) for p in parts]
    rates = {k: float(np.mean([r["arms"][k]["loss"] / r["pairs"] for r in rows]))
             if all(r["pairs"] for r in rows) else None for k in MODELS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=_sum_counts(rows), mean_rate=rates, patterns=parts)


def _track(ids, labels, prob, jprob, old):
    """Match the original J/K transitions and P decisions before pooling."""
    eligible = labels[:, HYP] & _masks(labels)["HYP_no_STTC"][1]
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
        patterns[key] = _sparse(_hist(~hit[:, mask]))
        positions[key] = private
    return patterns, positions


def _tracked(patterns):
    old = _read("occupancy_cases")["tracked"]["folds"]
    rows = []
    for _, part, prior in zip(FOLDS, patterns, old, strict=True):
        if set(part) != set(COHORTS):
            raise ValueError("Missing HYP cohort")
        row = {}
        for key, counts in part.items():
            n = prior[key]["n"]
            hist = _dense(counts, n)
            if int(hist[BITS[1]].sum()) != (n if key == "new_fn" else 0):
                raise ValueError("Inconsistent K transition")
            cohort = dict(n=n)
            for name, miss in zip(MODELS[2:], BITS[2:], strict=True):
                result = dict(tp=int(hist[~miss].sum()), fn=int(hist[miss].sum()))
                for ref in ("P", "AA"):
                    other = BITS[MODELS.index(ref)]
                    result["both_tp_with_" + ref] = int(hist[~miss & ~other].sum())
                    result["both_fn_with_" + ref] = int(hist[miss & other].sum())
                cohort[name] = result
            if cohort["P"]["tp"] != prior[key]["P"]["tp"]:
                raise ValueError("Different P cohort decisions")
            row[key] = cohort
        rows.append(row)
    total = _sum_counts(rows)
    if {k: r["n"] for k, r in total.items()} != COHORTS:
        raise ValueError("Different J/K HYP totals")
    return dict(folds=rows, total=total, patterns=patterns)


def _check_subset(child, parent, cells):
    """The complementary MI-only negatives must also form a valid paired table."""
    expected = sum(c["negative"] for key, c in cells.items() if "HYP" in key)
    if (child["positive"] != parent["positive"] or child["fn"] != parent["fn"]
            or child["negative"] != expected):
        raise ValueError("Different MI-only HYP negative support")
    rest = dict(positive=parent["positive"], negative=parent["negative"]-expected, fn=parent["fn"],
                ties=(np.array(parent["ties"]) - child["ties"]).tolist())
    for key in ("rank2", "fp"):
        if any(v > parent[key].get(k, 0) for k, v in child[key].items()):
            raise ValueError("HYP negatives are not a subset of the MI-only comparison")
        rest[key] = {k: v - child[key].get(k, 0) for k, v in parent[key].items()
                     if v > child[key].get(k, 0)}
    previous._counts(rest)


def check_public(cases, folds):
    """Rebuild same-pair counts from aggregate patterns alone."""
    if (set(folds) != set(MODELS) or cases["models"] != list(MODELS)
            or set(cases["groups"]) != set(GROUPS)):
        raise ValueError("Missing AA comparison or group")
    mi = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    groups = cases["groups"]
    for group, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AA aggregate patterns disagree with summary")
        for i, row in zip(FOLDS, panel["folds"], strict=True):
            if group == "MI_norm":
                previous._check_norm(row, mi[i])
                continue
            if group == HYP_NEG:
                _check_subset(panel["patterns"][i], groups["MI_only"]["patterns"][i], cells[i])
                continue
            for name, arm in row["arms"].items():
                source = folds[name][i]
                ref = source["classes" if group in CLASSES else "groups"][group]
                if (source["fold"] != i or any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                        or any(arm[k] != ref[k] for k in ("loss", "ties", "fn", "fp"))
                        or name != "T" and any(arm["vs"]["T"][k] != ref[k]
                                               for k in ("fixed", "introduced", "shared", "wins",
                                                         "losses", "both_wrong"))):
                    raise ValueError("AA paired errors disagree with grouping ledger")
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("MI vs pure NORM gate rates changed")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different AA cohort intersections")


def _changes(ids, labels, prob):
    decisions = previous._changes(ids, labels, prob)
    return {k: {SLOTS[name]: {SLOTS[base]: row for base, row in refs.items()}
                for name, refs in data.items()} for k, data in decisions.items()}


def audit(folds):
    prior = _read("grouped_occupancy")["folds"]
    if (set(folds) != set(MODELS)
            or any(json.loads(json.dumps(folds[k])) != prior[k] for k in REFS)):
        raise ValueError("Invalid AA references")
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
                     ranking="Grouped fit only. Within-fold raw positive below negative costs 1, "
                             "tie 0.5. Sum counts and average rates equally. Missing support gives null.",
                     MI_norm="All MI positives vs negatives labeled only NORM.",
                     MI_only_HYP_neg="MI-only positives vs HYP positives without MI or NORM.",
                     patterns="Error bits in model order. Each rank contributes a half at loss > 0 and "
                              "a half at loss > 0.5. FN and FP use strict calibrated p > 0.5.",
                     vs="New vs reference. Retained_over_X intersects both arms' repairs over X.",
                     open_to_aa="AAopen to AA. Each state splits by whether AAmi0 ranks that layer "
                                "correctly or incorrectly.",
                     tracked="HYP positives without STTC newly missed or recovered from J to K. "
                             "The patterns count joint misses, with overlap against P and AA."))
    check_public(cases, folds)
    path = PRIVATE / "subspace_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AA changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
