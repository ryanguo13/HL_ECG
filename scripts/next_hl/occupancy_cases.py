"""Grouped fit only. P sampling comparisons, pruning regressions and HYP cohorts."""

import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, constraint_pairs as pairs
from .metrics import _decisions, _groups
from .morphology_cases import COHORTS, HYP
from .observe import index
from .occupancy import CUTS, NAMES
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = ("T", "K", *NAMES)
CONTROLS = ("Pmix", "Pshift", "Pwhole")
FOCUS = ("T", "K", "P", *CONTROLS, *CUTS)
DIRECT = tuple(("P", k) for k in CONTROLS) + tuple((k, "P") for k in CUTS)
COMPARISONS = (("K", "T"),) + tuple((k, ref) for k in NAMES for ref in ("T", "K")) + DIRECT
GROUPS = (*constraint.GROUPS, "CD")
STRATA = ("both_supported", "missing_positive", "missing_negative", "missing_both")


def _support(fold):
    from .occupancy_design import support
    ticks, _ = support(fold)
    if (ticks.shape != fold.shape or ticks.dtype.kind not in "iu" or np.any(ticks > 980)
            or np.any(ticks % 40) or np.any((ticks != 0) & (ticks < 200))):
        raise ValueError("Invalid P complete-window support")
    return ticks > 0


def _fold(truth, raw, prob, supported):
    """FOCUS order. Include K repairs as denominators for the direct intersections."""
    row = pairs._fold(truth, raw, prob, FOCUS, ("T", "K"))
    arms = row["arms"]
    arms["T"]["vs"].clear()
    del arms["K"]["vs"]["K"]
    for name in FOCUS[2:]:
        del arms[name]["vs"]["T"]  # already in assess and the full T/K ledger
    missing = ~supported
    row["without_windows"] = dict(
        positive=int(missing[truth].sum()), negative=int(missing[~truth].sum()),
        **_decisions(truth[missing], prob[1, missing], prob[2, missing]))
    strata = np.zeros((4, 4), np.int64)
    changes = np.zeros((len(DIRECT), 3), np.int64)
    pos, neg = missing[truth], missing[~truth]
    for start, cost in _loss_blocks(truth, raw):
        k, p = cost[1], cost[2]
        cells = pos[start:start + len(k), None] + 2 * neg[None, :]
        for i, block in enumerate((k, p, np.maximum(k - p, 0), np.maximum(p - k, 0))):
            strata[:, i] += np.bincount(cells.ravel(), block.ravel(), minlength=4).astype(np.int64)
        for i, (new, old) in enumerate(DIRECT):
            a, b = cost[FOCUS.index(new)], cost[FOCUS.index(old)]
            retained = np.maximum(k - np.maximum(a, b), 0)
            changes[i] += (np.maximum(b-a, 0).sum(), np.maximum(a-b, 0).sum(), retained.sum())
    fields = ("K_loss", "P_loss", "fixed", "introduced")
    row["by_support"] = {name: dict(zip(fields, values, strict=True))
                         for name, values in zip(STRATA, (strata / 2).tolist(), strict=True)}
    for i, name in enumerate(STRATA):
        row["by_support"][name]["pairs"] = int((pos == bool(i & 1)).sum() * (neg == bool(i & 2)).sum())
    for (new, old), (fixed, added, kept) in zip(DIRECT, (changes / 2).tolist(), strict=True):
        before, after = prob[[FOCUS.index(old), FOCUS.index(new)]]
        arms[new]["vs"][old] = dict(fixed=fixed, introduced=added, retained_over_K=kept,
                                    **pairs._decide(truth, before, after))
    return row


def _summary(rows):
    mean = {k: float(np.mean([r["arms"][k]["loss"] / r["pairs"] for r in rows]))
            if all(r["pairs"] for r in rows) else None for k in FOCUS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=_sum_counts(rows), mean_rate=mean)


def _track(ids, labels, prob, j_prob, previous):
    eligible = labels[:, HYP] & _groups(labels)["HYP_no_STTC"][1]
    j, k, p = j_prob[:, HYP] > .5, prob[1, :, HYP] > .5, prob[2, :, HYP] > .5
    cohorts, positions = {}, {}
    for key, change in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        mask = eligible & change
        selected = ids[mask].tolist()
        if selected != previous[key]["fit_index"]:
            raise ValueError("J/K HYP cohort identities changed")
        positions[key] = dict(fit_index=selected)
        cohorts[key] = dict(n=len(selected))
        for name in NAMES:
            hit = prob[MODELS.index(name), :, HYP] > .5
            missed = ids[mask & ~hit].tolist()
            positions[key][name + "_fn"] = missed
            cohorts[key][name] = dict(tp=len(selected) - len(missed), fn=len(missed),
                                      both_tp_with_P=int((mask & p & hit).sum()),
                                      both_fn_with_P=int((mask & ~p & ~hit).sum()))
    return cohorts, positions


def _changes(ids, labels, prob):
    decisions, private = {}, dict(repairs={}, regressions={})
    wrong = (prob > .5) != labels
    for new, old in COMPARISONS:
        a, b = MODELS.index(old), MODELS.index(new)
        counts = decisions.setdefault(new, {})[old] = {}
        for c, name in enumerate(CLASSES):
            y = labels[:, c]
            counts[name] = _decisions(y, prob[a, :, c], prob[b, :, c])
            for field, key, change in (("repairs", "wins", wrong[a, :, c] & ~wrong[b, :, c]),
                                       ("regressions", "losses", ~wrong[a, :, c] & wrong[b, :, c])):
                ledger = private[field].setdefault(new, {}).setdefault(old, {})
                ledger[name] = dict(fn=ids[y & change].tolist(), fp=ids[~y & change].tolist())
                if sum(map(len, ledger[name].values())) != counts[name][key]:
                    raise ValueError("P decision positions disagree")
    return decisions, private


def _check_decisions(d, before, after):
    if (before["fn"] + before["fp"] != d["wins"] + d["both_wrong"]
            or after["fn"] + after["fp"] != d["losses"] + d["both_wrong"]
            or min(d[k] for k in ("wins", "losses", "both_wrong")) < 0):
        raise ValueError("P threshold changes inconsistent")


def _check_group(row, refs):
    arms = row["arms"]
    if set(arms) != set(FOCUS):
        raise ValueError("Missing P direct comparison arm")
    for name, arm in arms.items():
        ref = refs[name]
        expected = {old for new, old in DIRECT if new == name}
        if name != "T":
            expected.add("T" if name == "K" else "K")
        if (set(arm["vs"]) != expected or any(arm[f] != ref[f] for f in ("loss", "fn", "fp"))
                or any(row[f] != ref[f] for f in ("pairs", "positive", "negative"))):
            raise ValueError("Changed P group support or errors")
        for old, d in arm["vs"].items():
            base = arms[old]
            _check_decisions(d, base, arm)
            if (base["loss"] - d["fixed"] + d["introduced"] != arm["loss"]
                    or not 0 <= d["fixed"] <= min(base["loss"], row["pairs"] - arm["loss"])
                    or not 0 <= d["introduced"] <= min(arm["loss"], row["pairs"] - base["loss"])):
                raise ValueError("P pair accounting mismatch")
            if old == "T":
                if any(d[f] != ref[f] for f in ("fixed", "introduced", "wins", "losses", "both_wrong")):
                    raise ValueError("Changed K comparison with T")
                continue
            if old == "K":
                earlier, current, kept = refs["K"]["fixed"], ref["fixed"], d["retained_over_T"]
            else:
                earlier, current = base["vs"]["K"]["fixed"], arm["vs"]["K"]["fixed"]
                kept = d["retained_over_K"]
            if not max(0, earlier-d["introduced"], current-d["fixed"]) <= kept <= min(earlier, current):
                raise ValueError("Impossible retained P repairs")

    missing = row["without_windows"]
    _check_decisions(missing, {f: missing["base_" + f] for f in ("fn", "fp")}, missing)
    for field, error in (("positive", "fn"), ("negative", "fp")):
        if (not 0 <= missing[field] <= row[field]
                or not 0 <= missing[error] <= min(arms["P"][error], missing[field])
                or not 0 <= missing["base_" + error] <= min(arms["K"][error], missing[field])):
            raise ValueError("Invalid unsupported P decisions")
    strata = row["by_support"]
    if set(strata) != set(STRATA):
        raise ValueError("Missing P support stratum")
    for i, name in enumerate(STRATA):
        s = strata[name]
        pos = missing["positive"] if i & 1 else row["positive"] - missing["positive"]
        neg = missing["negative"] if i & 2 else row["negative"] - missing["negative"]
        if (s["pairs"] != pos * neg or s["K_loss"] - s["fixed"] + s["introduced"] != s["P_loss"]
                or not 0 <= s["fixed"] <= s["K_loss"] <= s["pairs"]
                or not 0 <= s["introduced"] <= s["P_loss"] <= s["pairs"]):
            raise ValueError("Invalid P support stratum")
    d = arms["P"]["vs"]["K"]
    if _sum_counts(list(strata.values())) != dict(
            pairs=row["pairs"], K_loss=arms["K"]["loss"], P_loss=arms["P"]["loss"],
            fixed=d["fixed"], introduced=d["introduced"]):
        raise ValueError("P support partition does not cover all pairs")


def check_public(cases, folds):
    """Check aggregate assess()-style folds and the public pre-P HYP cohort sizes."""
    if (set(folds) != set(MODELS) or cases["models"] != list(MODELS)
            or set(cases["groups"]) != set(GROUPS)):
        raise ValueError("Incomplete P report")
    for group, panel in cases["groups"].items():
        field = "classes" if group == "CD" else "groups"
        rows = []
        for i, row in zip(FOLDS, panel["folds"], strict=True):
            if row["outer"] != i or any(folds[k][i]["fold"] != i for k in MODELS):
                raise ValueError("Changed P fold order")
            _check_group(row, {k: folds[k][i][field][group] for k in FOCUS})
            rows.append({k: v for k, v in row.items() if k != "outer"})
        if panel != _summary(rows):
            raise ValueError("P pair totals changed")

    cd = cases["groups"]["CD"]["total"]["arms"]
    for new, old in COMPARISONS:
        for c in CLASSES:
            d = cases["class_decisions"][new][old][c]
            before = {f: d["base_" + f] for f in ("fn", "fp")}
            _check_decisions(d, before, d)
            for name, counts in ((new, d), (old, before)):
                if any(counts[f] != sum(r["classes"][c][f] for r in folds[name]) for f in ("fn", "fp")):
                    raise ValueError("P class error totals changed")
            if c == "CD" and new in cd and old in cd[new]["vs"]:
                if any(cd[new]["vs"][old][f] != d[f] for f in ("wins", "losses", "both_wrong")):
                    raise ValueError("CD threshold changes disagree")

    tracked = cases["tracked"]
    original = _read("coherence_cases")["tracked"]["folds"]
    for _, row, old in zip(FOLDS, tracked["folds"], original, strict=True):
        for key in COHORTS:
            cohort = row[key]
            n, p = cohort["n"], cohort["P"]
            if n != old[key]["n"] or set(cohort) != {"n", *NAMES}:
                raise ValueError("Changed J/K HYP cohort")
            for name in NAMES:
                a = cohort[name]
                both = a["both_tp_with_P"]
                if (a["tp"] + a["fn"] != n or min(a["tp"], a["fn"]) < 0
                        or not max(0, a["tp"] + p["tp"] - n) <= both <= min(a["tp"], p["tp"])
                        or a["both_fn_with_P"] != n - a["tp"] - p["tp"] + both
                        or (name == "P" and both != p["tp"])):
                    raise ValueError("Invalid HYP intersection with P")
    if (_sum_counts(tracked["folds"]) != tracked["total"]
            or {k: r["n"] for k, r in tracked["total"].items()} != COHORTS):
        raise ValueError("Changed HYP cohort totals")


def audit(folds):
    """Read locked fit predictions. Only the returned aggregates may be published."""
    locked = constraint.published()["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != locked[k] for k in ("T", "K")):
        raise ValueError("Missing P arms or changed T/K references")
    y, fold = index()
    supported = _support(fold)
    original = json.loads((PRIVATE / "coherence_cases.json").read_bytes())
    groups = {g: [] for g in GROUPS}
    tracked, decisions, private = [], [], []
    focus = [MODELS.index(k) for k in FOCUS]
    for i, old in zip(FOLDS, original, strict=True):
        if old["outer"] != i:
            raise ValueError("Changed HYP record fold")
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        scores, prob = pairs._load((*MODELS, "J"), i, labels.shape, {**folds, "J": locked["J"]})
        cohorts, positions = _track(ids, labels, prob[:-1], prob[-1], old["tracked"])
        changes, locations = _changes(ids, labels, prob[:-1])
        tracked.append(cohorts)
        decisions.append(changes)
        private.append(dict(outer=i, tracked=positions, **locations))
        masks = _groups(labels)
        for g in GROUPS:
            target, mask = ("CD", slice(None)) if g == "CD" else masks[g]
            c = CLASSES.index(target)
            groups[g].append(_fold(labels[mask, c], scores[focus, :, c][:, mask],
                                   prob[focus, :, c][:, mask], supported[ids][mask]))
    report = dict(
        models=list(MODELS), groups={g: _summary(rows) for g, rows in groups.items()},
        tracked=dict(folds=tracked, total=_sum_counts(tracked)), class_decisions=_sum_counts(decisions),
        definitions=dict(
            groups="Fit only, within-fold raw scores. Ties cost half. Pool counts and average fold rates "
                   "equally. Missing support on either side yields a null mean rate.",
            vs="New arm vs old. Fixed and introduced sum the two positive parts of the pair loss change. "
               "Retained_over_X sums per-pair minimum repairs over X. Compare controls to P, then "
               "P to each deletion. All T/K comparisons are in the companion ledger.",
            by_support="K to P. Split pairs by which endpoint has fewer than five complete windows. "
                       "Without_windows counts threshold changes only on these individual records.",
            decisions="Strict calibrated p > 0.5. Track HYP positives without STTC lost or recovered "
                      "from J to K and intersect detections with P on the same records. Positions private."))
    check_public(report, folds)
    path = PRIVATE / "occupancy_cases.json"
    text = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing private P changes differ")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    return report
