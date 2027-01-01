"""Grouped-fit AD joint rankings, deletion regressions and AC reference checks."""

from collections import Counter
import json

import numpy as np

from . import constraint, cross_cases, direction_cases as codec
from .constraint_pairs import _load
from .direction_cases import BITS, CLASSES, GROUPS, HYP_NEG, OTHER_REST, _dense, _masks, _partition
from .enrichment_cases import _check_norm
from .observe import index
from .order_ledger import _read
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = ("T", "K", "P", "AD", "ADshift", "ADdup", "ADmean", "ADcov", "ADnoD", "AC", "ADoff")
REFS = ("T", "K", "P", "AC")
BASES = (*MODELS[:4], "AC")
NAMES = tuple(k for k in MODELS if k not in REFS)
SLOTS = dict(zip(codec.MODELS, MODELS, strict=True))
if tuple(SLOTS[k] for k in codec.BASES) != BASES[:4] or SLOTS["ABoff"] != "ADoff":
    raise ValueError("Incompatible AD comparison slots")
KEYS = {**SLOTS, **{k + "_fn": v + "_fn" for k, v in SLOTS.items()},
        "both_fn_with_AB": "both_fn_with_AD", "both_tp_with_AB": "both_tp_with_AD",
        "off_to_ab": "off_to_ad"}
ERROR = dict(zip(MODELS, BITS, strict=True))


def _named(value):
    """Rename the positional codec's result, without moving any error bits."""
    if isinstance(value, dict):
        return {KEYS.get(k, k): _named(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_named(v) for v in value]
    return value


def _counts(part):
    row = _named(codec._counts(part))
    rank = _dense(part["rank2"], 2 * row["pairs"])
    wrong = _dense(part["fn"], row["positive"]) + _dense(part["fp"], row["negative"])
    ac, ad = ERROR["AC"], ERROR["AD"]
    for name in NAMES:
        new = ERROR[name]
        vs = row["arms"][name]["vs"]
        fixed, added, shared = ac & ~new, ~ac & new, ac & new
        comparison = dict(fixed=int(rank[fixed].sum()) / 2, introduced=int(rank[added].sum()) / 2,
                          shared=int(rank[shared].sum()) / 2, wins=int(wrong[fixed].sum()),
                          losses=int(wrong[added].sum()), both_wrong=int(wrong[shared].sum()))
        for ref in BASES[:4]:
            if ref != name:
                comparison["retained_over_" + ref] = int(rank[ERROR[ref] & ~ac & ~new].sum()) / 2
        vs["AC"] = comparison
        if name != "AD":
            vs["AD"]["retained_over_AC"] = int(rank[ac & ~ad & ~new].sum()) / 2
    return row


def _summary(parts):
    rows = [_counts(p) for p in parts]
    rates = {k: float(np.mean([r["arms"][k]["loss"] / r["pairs"] for r in rows]))
             if all(r["pairs"] for r in rows) else None for k in MODELS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=_sum_counts(rows), mean_rate=rates, patterns=parts)


def _tracked(patterns):
    result = _named(codec._tracked(patterns))
    for part, cohorts in zip(patterns, result["folds"], strict=True):
        for key, cohort in cohorts.items():
            hist = _dense(part[key], cohort["n"])
            for name in MODELS[2:]:
                both = ERROR[name] & ERROR["AC"]
                neither = ~ERROR[name] & ~ERROR["AC"]
                cohort[name]["both_fn_with_AC"] = int(hist[both].sum())
                cohort[name]["both_tp_with_AC"] = int(hist[neither].sum())
    result["total"] = _sum_counts(result["folds"])
    return result


def _changes(ids, labels, prob):
    """Private record changes against the original bases and AC, including AD vs AC."""
    changes = _named(codec._changes(ids, labels, prob))
    wrong = (prob > .5) != labels
    ac = wrong[MODELS.index("AC")]
    for name in NAMES:
        new = wrong[MODELS.index(name)]
        for field, mask in (("repairs", ac & ~new), ("regressions", ~ac & new)):
            changes[field][name]["AC"] = {
                c: dict(fn=ids[mask[:, j] & labels[:, j]].tolist(),
                        fp=ids[mask[:, j] & ~labels[:, j]].tolist())
                for j, c in enumerate(CLASSES)}
    return changes


def _projection(hist, models):
    """Retain joint T/K/P/AC errors rather than four separate marginals."""
    slots = [models.index(k) for k in REFS]
    result = Counter()
    for bits, count in hist.items():
        result["".join(bits[j] for j in slots)] += count
    return result


def _anchors(cases, old):
    if (old["models"] != list(cross_cases.MODELS) or cases["models"] != list(MODELS)
            or set(old["groups"]) != set(cases["groups"])):
        raise ValueError("Changed AC reference slots or panels")
    now, prior = cases["models"], old["models"]
    for key, panel in cases["groups"].items():
        previous = old["groups"][key]["patterns"]
        for a, b in zip(panel["patterns"], previous, strict=True):
            if (any(a[k] != b[k] for k in ("positive", "negative"))
                    or any(a["ties"][now.index(k)] != b["ties"][prior.index(k)] for k in REFS)
                    or any(_projection(a[k], now) != _projection(b[k], prior) for k in ("rank2", "fn", "fp"))):
                raise ValueError(f"Changed AC reference errors or support in {key}")
    for a, b in zip(cases["tracked"]["patterns"], old["tracked"]["patterns"], strict=True):
        if any(_projection(a[k], now) != _projection(b[k], prior) for k in codec.COHORTS):
            raise ValueError("Changed AC reference errors on the J/K cohorts")


def _references(folds):
    prior = _read("grouped_cross")["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != prior[k] for k in REFS):
        raise ValueError("Changed AD reference folds")


def check_public(cases, folds):
    """Rebuild the aggregate tables, including AC intersections, without reading private scores."""
    _references(folds)
    if cases["models"] != list(MODELS) or set(cases["groups"]) != set(GROUPS):
        raise ValueError("Missing AD comparison or group")
    groups = cases["groups"]
    for key, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AD joint patterns disagree with summary")
        if key in (HYP_NEG, OTHER_REST, "MI_norm"):
            continue
        for i, row in zip(FOLDS, panel["folds"], strict=True):
            for name, arm in row["arms"].items():
                source = folds[name][i]
                ref = source["classes" if key in CLASSES else "groups"][key]
                if (source["fold"] != i or any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                        or any(arm[k] != ref[k] for k in ("loss", "ties", "fn", "fp"))
                        or name != "T" and any(arm["vs"]["T"][k] != ref[k] for k in
                                               ("fixed", "introduced", "shared", "wins", "losses", "both_wrong"))):
                    raise ValueError("AD comparison differs from the held-out scores")
    previous = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    for i, cell, mi in zip(FOLDS, cells, previous, strict=True):
        _check_norm(groups["MI_norm"]["folds"][i], mi)
        codec._check_mi({k: p["patterns"][i] for k, p in groups.items()}, cell, mi)
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("Different AD single-label NORM rates")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different AD HYP cohort intersections")
    _anchors(cases, _read("cross_cases"))


def audit(folds):
    _references(folds)
    y, fold = index()
    locked = {**folds, "J": constraint.published()["folds"]["J"]}
    old = json.loads((PRIVATE / "cross_cases.json").read_bytes())
    groups, tracked, private = {g: [] for g in GROUPS}, [], []
    for i, earlier in zip(FOLDS, old, strict=True):
        if earlier["outer"] != i:
            raise ValueError("Historical cohort order changed")
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        raw, prob = _load((*MODELS, "J"), i, labels.shape, locked)
        cohorts, positions = codec._track(ids, labels, prob[:-1], prob[-1], earlier["tracked"])
        positions = _named(positions)
        if any(positions[k]["AC_fn"] != earlier["tracked"][k]["AC_fn"] for k in codec.COHORTS):
            raise ValueError("Different historical AC HYP identities")
        tracked.append(cohorts)
        private.append(dict(outer=i, tracked=positions, **_changes(ids, labels, prob[:-1])))
        for g, (target, mask) in _masks(labels).items():
            c = CLASSES.index(target)
            groups[g].append(_partition(labels[mask, c], raw[:-1, mask, c], prob[:-1, mask, c]))
    panels = {g: _summary(parts) for g, parts in groups.items()}
    cases = dict(models=list(MODELS), groups=panels, mi_norm_rate=dict(panels["MI_norm"]["mean_rate"]),
                 tracked=_tracked(tracked), definitions=dict(
                     ranking="Grouped fit only. Within-fold raw loss 1 below, 0.5 at equality. Equal fold "
                             "weights, null on empty support.",
                     MI_norm="All MI positives vs pure NORM negatives.",
                     MI_only_HYP_neg="MI-only positives vs HYP positives without MI or NORM.",
                     MI_other_rest="MI with STTC, CD or HYP vs negatives without MI, NORM or HYP.",
                     patterns="Error bits in model order. Two half-layers per pair at loss > 0 and > 0.5. "
                              "FN and FP use calibrated probability strictly above 0.5.",
                     vs="New versus reference. Retained_over_X intersects both repairs relative to X.",
                     off_to_ad="Correct and wrong mass of every arm on each ADoff to AD transition.",
                     tracked="HYP positives without STTC missed or recovered from J to K. "
                             "Same-record intersections with P, AD and AC."))
    check_public(cases, folds)
    path = PRIVATE / "conditional_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AD changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
