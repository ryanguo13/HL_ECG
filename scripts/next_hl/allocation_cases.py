"""Grouped-fit AP joint rankings and record changes in the existing eleven slots."""

import json

import numpy as np

from . import conditional_cases as counts, constraint, direction_cases as codec
from .alignment_overlap import _project
from .constraint_pairs import _load
from .direction_cases import CLASSES, GROUPS, HYP_NEG, OTHER_REST, _masks, _partition
from .enrichment_cases import _check_norm
from .observe import index
from .order_ledger import _read
from .allocation import NAMES, REFS
from .split import FOLDS, PRIVATE
from . import innovation_cases as template

MODELS = (*REFS[:3], *NAMES[:-1], "AC", "APoff")
BASES = (*MODELS[:4], "AC", "APbase")
STRATA = ("00", "01", "10", "11")
SUBSET = ("AC", "APbase", "AP")
# Reuse the eleven-position half-pair arithmetic, never AO predictions. Only
# keys in an explicit slot map are relabelled. Histogram bits stay in place.
SLOTS = dict(zip(template.MODELS, MODELS, strict=True))
if (tuple(SLOTS[k] for k in template.BASES) != BASES
        or tuple(SLOTS[k] for k in template.SUBSET) != SUBSET
        or tuple(SLOTS[k] for k in template.NAMES) != NAMES):
    raise ValueError("Incompatible AP bitmap slots")
KEYS = {**SLOTS, **{k + "_fn": v + "_fn" for k, v in SLOTS.items()},
        "off_to_ao": "off_to_ap", "base_to_ao": "base_to_ap"}
for prefix in ("both_fn_with_", "both_tp_with_", "retained_over_"):
    for name in ("AO", "AObase"):
        KEYS[prefix + name] = prefix + SLOTS[name]


def _named(value):
    if isinstance(value, dict):
        return {KEYS.get(k, k): _named(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_named(v) for v in value]
    return value


def _counts(part):
    return _named(template._counts(part))


def _summary(parts):
    return _named(template._summary(parts))


def _tracked(patterns):
    return _named(template._tracked(patterns))


def _changes(ids, labels, prob):
    return _named(template._changes(ids, labels, prob))


def _strata(labels, raw):
    return template._strata(labels, raw)


def _stratum_summary(parts):
    return _named(template._stratum_summary(parts))


def _check_strata(cases):
    cells = cases["hyp_no_sttc_by_positive"]
    if set(cells) != set(STRATA):
        raise ValueError("Missing HYP stratum")
    for cell in cells.values():
        parts = [{k: row[k] for k in ("positive", "negative", "rank2")} for row in cell["folds"]]
        if cell != _stratum_summary(parts):
            raise ValueError("Changed HYP stratum summary")
    for i, whole in zip(FOLDS, cases["groups"]["HYP_no_STTC"]["patterns"], strict=True):
        rows = [cell["folds"][i] for cell in cells.values()]
        projected = _project(whole["rank2"], MODELS, SUBSET)
        if (sum(r["positive"] for r in rows) != whole["positive"]
                or any(r["negative"] != whole["negative"] for r in rows)
                or any(sum(r["rank2"][j] for r in rows) != projected[f"{j:03b}"] for j in range(8))):
            raise ValueError("HYP strata do not reconstruct the same pairs")


def _references(folds):
    prior = _read("grouped_cross")["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != prior[k] for k in REFS):
        raise ValueError("Changed AP reference folds")


def _anchors(cases, old):
    """Check reference identities, then APoff equivalence on each half-pair and record."""
    if cases["models"] != list(MODELS):
        raise ValueError("Changed AP bitmap order")
    # T, K, P and AC occupy the same positions in the two eleven-arm formats.
    counts._anchors({**cases, "models": list(counts.MODELS)}, old)
    ac, off = MODELS.index("AC"), MODELS.index("APoff")

    def identical(hist):
        if any(bits[ac] != bits[off] for bits, n in hist.items() if n):
            raise ValueError("APoff disagrees with AC on the same pairs or records")

    for panel in cases["groups"].values():
        for part in panel["patterns"]:
            if part["ties"][ac] != part["ties"][off]:
                raise ValueError("APoff disagrees with AC on ties")
            for field in ("rank2", "fn", "fp"):
                identical(part[field])
    for part in cases["tracked"]["patterns"]:
        for hist in part.values():
            identical(hist)


def _base_anchor(cases, previous):
    """Project both eleven-bit ledgers to the same T/K/P/AC/AL error patterns."""
    now, old = cases["models"], previous["models"]
    selected = (*REFS, "APbase")
    historical = (*REFS, "AL")

    def same(a, b):
        return _project(a, now, selected) == _project(b, old, historical)

    for group, panel in cases["groups"].items():
        for a, b in zip(panel["patterns"], previous["groups"][group]["patterns"], strict=True):
            if (a["ties"][now.index("APbase")] != b["ties"][old.index("AL")]
                    or any(not same(a[k], b[k]) for k in ("rank2", "fn", "fp"))):
                raise ValueError("APbase differs from AL on the same pairs or decisions")
    for a, b in zip(cases["tracked"]["patterns"], previous["tracked"]["patterns"], strict=True):
        if any(not same(a[k], b[k]) for k in codec.COHORTS):
            raise ValueError("APbase differs from AL on the J/K cohorts")
    for key, cell in cases["hyp_no_sttc_by_positive"].items():
        prior = previous["hyp_no_sttc_by_positive"][key]
        for a, b in zip(cell["folds"], prior["folds"], strict=True):
            # AC, APbase, AP -> AC, AL. Previously AC, ALsame, AL -> AC, AL.
            if (any(a[k] != b[k] for k in ("positive", "negative"))
                    or not np.array_equal(np.reshape(a["rank2"], (2, 2, 2)).sum(axis=2),
                                          np.reshape(b["rank2"], (2, 2, 2)).sum(axis=1))):
                raise ValueError("APbase differs from AL on the HYP strata")


def check_public(cases, folds):
    """Validate the released bitmap and all marginals without loading private records."""
    _references(folds)
    groups = cases["groups"]
    if cases["models"] != list(MODELS) or set(groups) != set(GROUPS):
        raise ValueError("Missing AP comparison or group")
    for key, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AP joint patterns disagree with summary")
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
                    raise ValueError("AP comparison differs from the held-out scores")
    previous = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    for i, cell, mi in zip(FOLDS, cells, previous, strict=True):
        _check_norm(groups["MI_norm"]["folds"][i], mi)
        codec._check_mi({k: p["patterns"][i] for k, p in groups.items()}, cell, mi)
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("Different AP single-label NORM rates")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different AP HYP cohort intersections")
    _anchors(cases, _read("cross_cases"))
    _check_strata(cases)
    _base_anchor(cases, _read("warp_cases"))


def audit(folds):
    _references(folds)
    y, fold = index()
    locked = {**folds, "J": constraint.published()["folds"]["J"]}
    old = json.loads((PRIVATE / "cross_cases.json").read_bytes())
    groups, tracked, private = {g: [] for g in GROUPS}, [], []
    cells = []
    for i, earlier in zip(FOLDS, old, strict=True):
        if earlier["outer"] != i:
            raise ValueError("Historical cohort order changed")
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        raw, prob = _load((*MODELS, "J"), i, labels.shape, locked)
        cells.append(_strata(labels, raw[:-1]))
        cohorts, positions = codec._track(ids, labels, prob[:-1], prob[-1], earlier["tracked"])
        positions = _named(template._named(counts._named(positions)))
        if any(positions[k]["AC_fn"] != earlier["tracked"][k]["AC_fn"] for k in codec.COHORTS):
            raise ValueError("Different historical AC HYP identities")
        tracked.append(cohorts)
        private.append(dict(outer=i, tracked=positions, **_changes(ids, labels, prob[:-1])))
        for g, (target, mask) in _masks(labels).items():
            c = CLASSES.index(target)
            groups[g].append(_partition(labels[mask, c], raw[:-1, mask, c], prob[:-1, mask, c]))
    panels = {g: _summary(parts) for g, parts in groups.items()}
    cases = dict(models=list(MODELS), groups=panels, mi_norm_rate=dict(panels["MI_norm"]["mean_rate"]),
                 hyp_no_sttc_by_positive={k: _stratum_summary([cell[k] for cell in cells]) for k in STRATA},
                 tracked=_tracked(tracked), definitions=dict(
                     hyp_no_sttc_by_positive="Both sides lack STTC. Split HYP positives by MI, CD bits, "
                         "reuse all negatives. rank2 bins in AC, APbase, AP error-bit order. "
                         "Mean delta is AP net repairs divided by stratum pairs, averaged over folds.",
                     ranking="Grouped fit only. Within-fold raw loss 1 below, 0.5 at equality. Equal fold "
                             "weights, null on empty support.",
                     MI_norm="All MI positives vs pure NORM negatives.",
                     MI_only_HYP_neg="MI-only positives vs HYP positives without MI or NORM.",
                     MI_other_rest="MI with STTC, CD or HYP vs negatives without MI, NORM or HYP.",
                     patterns="Error bits in model order. Two half-layers per pair at loss > 0 and > 0.5. "
                              "FN and FP use calibrated probability strictly above 0.5.",
                     vs="New versus reference. Retained_over_X intersects both repairs relative to X.",
                     off_to_ap="Correct and wrong mass of every arm on each APoff to AP transition.",
                     base_to_ap="The same transitions relative to APbase, a refit of AL.",
                     tracked="HYP positives without STTC missed or recovered from J to K. "
                             "Same-record intersections with P, AP, AC and APbase."))
    check_public(cases, folds)
    path = PRIVATE / "allocation_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AP changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
