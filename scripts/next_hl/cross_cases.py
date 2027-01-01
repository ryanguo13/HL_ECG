"""AC grouped-fit joint rankings, fixed-threshold decisions and deletion regressions."""

import json

import numpy as np

from . import constraint, direction_cases as codec
from .constraint_pairs import _load
from .cross import NAMES, REFS
from .direction_cases import CLASSES, GROUPS, HYP_NEG, OTHER_REST, _masks, _partition
from .enrichment_cases import _check_norm
from .observe import index
from .order_ledger import _read
from .split import FOLDS, PRIVATE

MODELS = REFS + NAMES
BASES = (*REFS, "AC")
# Reuse the eleven-bit positional codec. Only labels on the resulting counts
# change. There are no AB scores in the AC comparisons, including the off arm.
SLOTS = dict(zip(codec.MODELS, MODELS, strict=True))
if (tuple(SLOTS[k] for k in codec.BASES) != BASES or codec.REFS != REFS
        or SLOTS["ABoff"] != "ACoff"):
    raise ValueError("Incompatible AC comparison slots")
KEYS = {**SLOTS, **{k + "_fn": v + "_fn" for k, v in SLOTS.items()},
        "both_fn_with_AB": "both_fn_with_AC", "both_tp_with_AB": "both_tp_with_AC",
        "off_to_ab": "off_to_ac"}


def _named(value):
    """Translate only named fields. Keep masks, array order and row indices unchanged."""
    if isinstance(value, dict):
        return {KEYS.get(k, k): _named(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_named(v) for v in value]
    return value


def _counts(part):
    return _named(codec._counts(part))


def _summary(parts):
    return _named(codec._summary(parts))


def _tracked(patterns):
    return _named(codec._tracked(patterns))


def check_public(cases, folds):
    """Rebuild joint AC results and check same-fold denominators without loading predictions."""
    if (set(folds) != set(MODELS) or cases["models"] != list(MODELS)
            or set(cases["groups"]) != set(GROUPS)):
        raise ValueError("Missing AC comparison or group")
    groups = cases["groups"]
    for key, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AC joint patterns disagree with summary")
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
                    raise ValueError("AC comparison differs from the held-out scores")
    mi = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    for i, cell, previous in zip(FOLDS, cells, mi, strict=True):
        _check_norm(groups["MI_norm"]["folds"][i], previous)
        codec._check_mi({k: panel["patterns"][i] for k, panel in groups.items()}, cell, previous)
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("Different AC single-label NORM rates")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different AC HYP cohort intersections")


def audit(folds):
    prior = _read("grouped_direction")["folds"]
    if (set(folds) != set(MODELS)
            or any(json.loads(json.dumps(folds[k])) != prior[k] for k in REFS)):
        raise ValueError("Changed AC references")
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
        cohorts, positions = codec._track(ids, labels, prob[:-1], prob[-1], earlier["tracked"])
        tracked.append(cohorts)
        private.append(_named(dict(outer=i, tracked=positions, **codec._changes(ids, labels, prob[:-1]))))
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
                     off_to_ac="Correct and wrong mass of every arm on each ACoff to AC transition.",
                     tracked="HYP positives without STTC missed or recovered from J to K. "
                             "Same-record intersections with P and AC."))
    check_public(cases, folds)
    path = PRIVATE / "cross_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AC changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
