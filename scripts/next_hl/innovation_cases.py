"""Grouped-fit AO joint rankings and record changes in the existing eleven slots."""

import json

import numpy as np

from . import conditional_cases as counts, constraint, direction_cases as codec
from .alignment_overlap import _project
from .constraint_pairs import _load
from .direction_cases import CLASSES, GROUPS, HYP_NEG, OTHER_REST, _masks, _partition
from .enrichment_cases import _check_norm
from .observe import index
from .order_ledger import _read
from .innovation import NAMES, REFS
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = (*REFS[:3], *NAMES[:-1], "AC", "AOoff")
BASES = (*MODELS[:4], "AC", "AObase")
STRATA = ("00", "01", "10", "11")
SUBSET = ("AC", "AObase", "AO")
# Only the positional half-pair arithmetic is reused. No AD predictions are read.
SLOTS = dict(zip(counts.MODELS, MODELS, strict=True))
if (tuple(SLOTS[k] for k in counts.BASES) != BASES[:-1] or SLOTS["ADoff"] != "AOoff"
        or tuple(SLOTS[k] for k in counts.NAMES) != NAMES):
    raise ValueError("Incompatible AO bitmap slots")
KEYS = {**SLOTS, **{k + "_fn": v + "_fn" for k, v in SLOTS.items()},
        "both_fn_with_AD": "both_fn_with_AO", "both_tp_with_AD": "both_tp_with_AO",
        "retained_over_AD": "retained_over_AO", "off_to_ad": "off_to_ao"}


def _named(value):
    if isinstance(value, dict):
        return {KEYS.get(k, k): _named(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_named(v) for v in value]
    return value


ERROR = dict(zip(MODELS, codec.BITS, strict=True))


def _counts(part):
    """AObase is both a deletion and the previous winner, in one bitmap slot."""
    result = _named(counts._counts(part))
    rank = codec._dense(part["rank2"], 2 * result["pairs"])
    wrong = codec._dense(part["fn"], result["positive"]) + codec._dense(part["fp"], result["negative"])
    base, full = ERROR["AObase"], ERROR["AO"]
    states = dict(fixed=base & ~full, introduced=~base & full, shared=base & full,
                  kept_correct=~base & ~full)
    result["base_to_ao"] = {
        state: {name: dict(correct=int(rank[mask & ~err].sum()) / 2,
                           wrong=int(rank[mask & err].sum()) / 2)
                for name, err in ERROR.items()}
        for state, mask in states.items()}
    for name in NAMES:
        if name == "AObase":
            continue
        new = ERROR[name]
        fixed, added, shared = base & ~new, ~base & new, base & new
        vs = result["arms"][name]["vs"]
        comparison = dict(fixed=int(rank[fixed].sum()) / 2, introduced=int(rank[added].sum()) / 2,
                          shared=int(rank[shared].sum()) / 2, wins=int(wrong[fixed].sum()),
                          losses=int(wrong[added].sum()), both_wrong=int(wrong[shared].sum()))
        for ref in BASES[:-1]:
            if ref != name:
                comparison["retained_over_" + ref] = int(rank[ERROR[ref] & ~base & ~new].sum()) / 2
        vs["AObase"] = comparison
        if name != "AO":
            vs["AO"]["retained_over_AObase"] = int(rank[base & ~full & ~new].sum()) / 2
    return result


def _summary(parts):
    rows = [_counts(part) for part in parts]
    rates = {name: float(np.mean([r["arms"][name]["loss"] / r["pairs"] for r in rows]))
             if all(r["pairs"] for r in rows) else None for name in MODELS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=_sum_counts(rows), mean_rate=rates, patterns=parts)


def _tracked(patterns):
    result = _named(counts._tracked(patterns))
    base = ERROR["AObase"]
    for part, cohorts in zip(patterns, result["folds"], strict=True):
        for key, cohort in cohorts.items():
            hist = codec._dense(part[key], cohort["n"])
            for name in MODELS[2:]:
                cohort[name]["both_fn_with_AObase"] = int(hist[ERROR[name] & base].sum())
                cohort[name]["both_tp_with_AObase"] = int(hist[~ERROR[name] & ~base].sum())
    result["total"] = _sum_counts(result["folds"])
    return result


def _changes(ids, labels, prob):
    record = _named(counts._changes(ids, labels, prob))
    wrong = (prob > .5) != labels
    base = wrong[MODELS.index("AObase")]
    for name in NAMES:
        if name == "AObase":
            continue
        new = wrong[MODELS.index(name)]
        for field, mask in (("repairs", base & ~new), ("regressions", ~base & new)):
            record[field][name]["AObase"] = {
                c: dict(fn=ids[mask[:, j] & labels[:, j]].tolist(),
                        fp=ids[mask[:, j] & ~labels[:, j]].tolist())
                for j, c in enumerate(CLASSES)}
    return record


def _strata(labels, raw):
    """Split positives only. Every cell faces all same-fold HYP negatives without STTC."""
    _, mi, sttc, cd, hyp = labels.T
    x = raw[[MODELS.index(k) for k in SUBSET], :, CLASSES.index("HYP")]
    neg = x[:, ~sttc & ~hyp]
    result = {}
    for key in STRATA:
        keep = hyp & ~sttc & (mi == (key[0] == "1")) & (cd == (key[1] == "1"))
        hist = np.zeros(8, np.int64)
        for p in np.flatnonzero(keep):
            for compare in (np.less, np.less_equal):
                code = np.array([4, 2, 1]) @ compare(x[:, p, None], neg)
                hist += np.bincount(code, minlength=8)
        result[key] = dict(positive=int(keep.sum()), negative=neg.shape[1], rank2=hist.tolist())
    return result


def _stratum_summary(parts):
    rows = []
    for i, part in zip(FOLDS, parts, strict=True):
        h = np.asarray(part["rank2"])
        pairs = part["positive"]*part["negative"]
        if (h.shape != (8,) or h.dtype.kind != "i" or h.min() < 0 or h.sum() != 2*pairs
                or any(type(part[k]) != int or part[k] < 0 for k in ("positive", "negative"))):
            raise ValueError("Invalid HYP stratum support")
        vs = {}
        for ref, bit in zip(SUBSET[:2], (4, 2), strict=True):
            before = (np.arange(8) & bit) > 0
            after = (np.arange(8) & 1) > 0
            f, a, s = (int(h[mask].sum())/2 for mask in (before & ~after, after & ~before, before & after))
            vs[ref] = dict(fixed=f, introduced=a, shared=s, net=f-a)
        rows.append(dict(outer=i, **part, pairs=pairs, vs=vs))
    total = {k: sum(r[k] for r in rows) for k in ("positive", "negative", "pairs")}
    total["vs"] = {ref: {k: sum(r["vs"][ref][k] for r in rows) for k in rows[0]["vs"][ref]}
                   for ref in SUBSET[:2]}
    mean = {ref: sum(r["vs"][ref]["net"]/r["pairs"] for r in rows)/len(rows)
            if all(r["pairs"] for r in rows) else None for ref in SUBSET[:2]}
    return dict(folds=rows, total=total, mean_delta=mean)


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
        raise ValueError("Changed AO reference folds")


def _anchors(cases, old):
    """Check reference identities, then AOoff equivalence on each half-pair and record."""
    if cases["models"] != list(MODELS):
        raise ValueError("Changed AO bitmap order")
    # T, K, P and AC occupy the same positions in the two eleven-arm formats.
    counts._anchors({**cases, "models": list(counts.MODELS)}, old)
    ac, off = MODELS.index("AC"), MODELS.index("AOoff")

    def identical(hist):
        if any(bits[ac] != bits[off] for bits, n in hist.items() if n):
            raise ValueError("AOoff disagrees with AC on the same pairs or records")

    for panel in cases["groups"].values():
        for part in panel["patterns"]:
            if part["ties"][ac] != part["ties"][off]:
                raise ValueError("AOoff disagrees with AC on ties")
            for field in ("rank2", "fn", "fp"):
                identical(part[field])
    for part in cases["tracked"]["patterns"]:
        for hist in part.values():
            identical(hist)


def _base_anchor(cases, previous):
    """Project both eleven-bit ledgers to the same T/K/P/AC/AL error patterns."""
    now, old = cases["models"], previous["models"]
    selected = (*REFS, "AObase")
    historical = (*REFS, "AL")

    def same(a, b):
        return _project(a, now, selected) == _project(b, old, historical)

    for group, panel in cases["groups"].items():
        for a, b in zip(panel["patterns"], previous["groups"][group]["patterns"], strict=True):
            if (a["ties"][now.index("AObase")] != b["ties"][old.index("AL")]
                    or any(not same(a[k], b[k]) for k in ("rank2", "fn", "fp"))):
                raise ValueError("AObase differs from AL on the same pairs or decisions")
    for a, b in zip(cases["tracked"]["patterns"], previous["tracked"]["patterns"], strict=True):
        if any(not same(a[k], b[k]) for k in codec.COHORTS):
            raise ValueError("AObase differs from AL on the J/K cohorts")
    for key, cell in cases["hyp_no_sttc_by_positive"].items():
        prior = previous["hyp_no_sttc_by_positive"][key]
        for a, b in zip(cell["folds"], prior["folds"], strict=True):
            # AC, AObase, AO -> AC, AL. Previously AC, ALsame, AL -> AC, AL.
            if (any(a[k] != b[k] for k in ("positive", "negative"))
                    or not np.array_equal(np.reshape(a["rank2"], (2, 2, 2)).sum(axis=2),
                                          np.reshape(b["rank2"], (2, 2, 2)).sum(axis=1))):
                raise ValueError("AObase differs from AL on the HYP strata")


def check_public(cases, folds):
    """Validate the released bitmap and all marginals without loading private records."""
    _references(folds)
    groups = cases["groups"]
    if cases["models"] != list(MODELS) or set(groups) != set(GROUPS):
        raise ValueError("Missing AO comparison or group")
    for key, panel in groups.items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("AO joint patterns disagree with summary")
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
                    raise ValueError("AO comparison differs from the held-out scores")
    previous = _read("p_cells")["summary"]["folds"]
    cells = _read("v_cells")["partitions"]
    for i, cell, mi in zip(FOLDS, cells, previous, strict=True):
        _check_norm(groups["MI_norm"]["folds"][i], mi)
        codec._check_mi({k: p["patterns"][i] for k, p in groups.items()}, cell, mi)
    if cases["mi_norm_rate"] != groups["MI_norm"]["mean_rate"]:
        raise ValueError("Different AO single-label NORM rates")
    if cases["tracked"] != _tracked(cases["tracked"]["patterns"]):
        raise ValueError("Different AO HYP cohort intersections")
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
                 hyp_no_sttc_by_positive={k: _stratum_summary([cell[k] for cell in cells]) for k in STRATA},
                 tracked=_tracked(tracked), definitions=dict(
                     hyp_no_sttc_by_positive="Both sides lack STTC. Split HYP positives by MI, CD bits, "
                         "reuse all negatives. rank2 bins in AC, AObase, AO error-bit order. "
                         "Mean delta is AO net repairs divided by stratum pairs, averaged over folds.",
                     ranking="Grouped fit only. Within-fold raw loss 1 below, 0.5 at equality. Equal fold "
                             "weights, null on empty support.",
                     MI_norm="All MI positives vs pure NORM negatives.",
                     MI_only_HYP_neg="MI-only positives vs HYP positives without MI or NORM.",
                     MI_other_rest="MI with STTC, CD or HYP vs negatives without MI, NORM or HYP.",
                     patterns="Error bits in model order. Two half-layers per pair at loss > 0 and > 0.5. "
                              "FN and FP use calibrated probability strictly above 0.5.",
                     vs="New versus reference. Retained_over_X intersects both repairs relative to X.",
                     off_to_ao="Correct and wrong mass of every arm on each AOoff to AO transition.",
                     base_to_ao="The same transitions relative to AObase, a refit of AL.",
                     tracked="HYP positives without STTC missed or recovered from J to K. "
                             "Same-record intersections with P, AO, AC and AObase."))
    check_public(cases, folds)
    path = PRIVATE / "innovation_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private AO changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
