"""Grouped-fit AE joint rankings and record changes in the existing eleven slots."""

import json

import numpy as np

from . import conditional_cases as counts, constraint, direction_cases as codec
from .constraint_pairs import _load
from .direction_cases import CLASSES, GROUPS, HYP_NEG, OTHER_REST, _masks, _partition
from .enrichment_cases import _check_norm
from .observe import index
from .order_ledger import _read
from .orientation import NAMES, REFS
from .split import FOLDS, PRIVATE

MODELS = (*REFS[:3], *NAMES[:-1], "AC", "AEoff")
BASES = (*MODELS[:4], "AC")
# Only the positional half-pair arithmetic is reused. No AD predictions are read.
SLOTS = dict(zip(counts.MODELS, MODELS, strict=True))
if (tuple(SLOTS[k] for k in counts.BASES) != BASES or SLOTS["ADoff"] != "AEoff"
        or tuple(SLOTS[k] for k in counts.NAMES) != NAMES):
    raise ValueError("Incompatible AE bitmap slots")
KEYS = {**SLOTS, **{k + "_fn": v + "_fn" for k, v in SLOTS.items()},
        "both_fn_with_AD": "both_fn_with_AE", "both_tp_with_AD": "both_tp_with_AE",
        "retained_over_AD": "retained_over_AE", "off_to_ad": "off_to_ae"}


def _named(value):
    if isinstance(value, dict):
        return {KEYS.get(k, k): _named(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_named(v) for v in value]
    return value


def _counts(part):
    return _named(counts._counts(part))


def _summary(parts):
    return _named(counts._summary(parts))


def _tracked(patterns):
    return _named(counts._tracked(patterns))


def _changes(ids, labels, prob):
    return _named(counts._changes(ids, labels, prob))


def _references(folds):
    prior = _read("grouped_cross")["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != prior[k] for k in REFS):
        raise ValueError("Changed AE reference folds")


def _anchors(cases, old):
    """Check reference identities, then AEoff equivalence on each half-pair and record."""
    if cases["models"] != list(MODELS):
        raise ValueError("Changed AE bitmap order")
    # T, K, P and AC occupy the same positions in the two eleven-arm formats.
    counts._anchors({**cases, "models": list(counts.MODELS)}, old)
    ac, off = MODELS.index("AC"), MODELS.index("AEoff")

    def identical(hist):
        if any(bits[ac] != bits[off] for bits, n in hist.items() if n):
            raise ValueError("AEoff disagrees with AC on the same pairs or records")

    for panel in cases["groups"].values():
        for part in panel["patterns"]:
            if part["ties"][ac] != part["ties"][off]:
                raise ValueError("AEoff disagrees with AC on ties")
            for field in ("rank2", "fn", "fp"):
                identical(part[field])
    for part in cases["tracked"]["patterns"]:
        for hist in part.values():
            identical(hist)


def check_public(cases, folds):
    """Validate the released bitmap and all marginals without loading private records."""
    _references(folds)
    groups = cases["groups"]
    if cases["models"] != list(MODELS) or set(groups) != set(GROUPS):
        raise ValueError("Missing AE comparison or group")
    for key, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AE joint patterns disagree with summary")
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
                    raise ValueError("AE comparison differs from the held-out scores")
    previous = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    for i, cell, mi in zip(FOLDS, cells, previous, strict=True):
        _check_norm(groups["MI_norm"]["folds"][i], mi)
        codec._check_mi({k: p["patterns"][i] for k, p in groups.items()}, cell, mi)
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("Different AE single-label NORM rates")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different AE HYP cohort intersections")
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
        positions = _named(counts._named(positions))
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
                     off_to_ae="Correct and wrong mass of every arm on each AEoff to AE transition.",
                     tracked="HYP positives without STTC missed or recovered from J to K. "
                             "Same-record intersections with P, AE and AC."))
    check_public(cases, folds)
    path = PRIVATE / "orientation_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AE changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
