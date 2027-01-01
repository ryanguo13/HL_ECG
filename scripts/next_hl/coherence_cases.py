"""Fit-only O pair intersections, deletion regressions and J/K HYP cohorts."""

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

NAMES = ("O", "Oskip", "Oshift", "Ocommon", "Odiff", "Oenergy", "Ozero")
MODELS = ("T", "K", *NAMES)
DIRECT = (("O", "Oskip"), ("O", "Oshift"), ("O", "Oenergy"),
          ("Ocommon", "O"), ("Odiff", "O"))
COMPARISONS = (("K", "T"),) + tuple((k, b) for k in NAMES for b in ("T", "K")) + DIRECT
MI = CLASSES.index("MI")
GROUPS = ("MI", "MI_only")


def _supported(outer, fold):
    from . import coherence_design as design
    if design.NAMES != NAMES or design.width("O") != 768:
        raise ValueError("Unregistered O design")
    # No look at training rows or other arms to define the positive stratum.
    x = design.load((outer,), fold)["O"][fold == outer]
    if x.shape != (int((fold == outer).sum()), 768) or not np.isfinite(x).all():
        raise ValueError("Invalid O validation code")
    return x.any(1)


def _fold(truth, raw, prob, j_raw, supported=None):
    """Repeated inversions are intersected per pair before summation, in half units."""
    row = pairs._fold(truth, raw, prob, MODELS, ("T", "K"))
    arms = row["arms"]
    arms["T"]["vs"].clear()
    del arms["K"]["vs"]["K"]
    direct = np.zeros((len(DIRECT), 3), dtype=np.int64)
    fields = ("K_loss", "O_loss", "fixed", "introduced", "shared_jk", "fixed_shared_jk")
    by_positive = np.zeros((int(truth.sum()), len(fields)), dtype=np.int64)
    for start, loss in _loss_blocks(truth, np.vstack((raw, j_raw))):
        k, o, j = loss[1], loss[2], loss[-1]
        common = np.minimum(j, k)
        block = (k, o, np.maximum(k - o, 0), np.maximum(o - k, 0),
                 common, np.maximum(common - o, 0))
        by_positive[start:start + len(k)] = np.column_stack([v.sum(1) for v in block])
        for i, (new, old) in enumerate(DIRECT):
            a, b = loss[MODELS.index(new)], loss[MODELS.index(old)]
            retained = np.minimum(np.maximum(k - a, 0), np.maximum(k - b, 0))
            direct[i] += (np.maximum(b - a, 0).sum(), np.maximum(a - b, 0).sum(), retained.sum())
    for (new, old), (fixed, introduced, retained) in zip(DIRECT, (direct / 2).tolist(), strict=True):
        before, after = prob[[MODELS.index(old), MODELS.index(new)]]
        arms[new]["vs"][old] = dict(fixed=fixed, introduced=introduced, retained_over_K=retained,
                                    **pairs._decide(truth, before, after))
    mass, fixed = (by_positive[:, -2:].sum(0) / 2).tolist()
    row["shared_jk"] = dict(mass=mass, fixed_by_O=fixed, remaining=mass - fixed)
    if supported is not None:
        strata = row["by_positive_code"] = {}
        for key, keep in (("nonzero", supported[truth]), ("zero", ~supported[truth])):
            n = int(keep.sum())
            counts = dict(zip(fields, (by_positive[keep].sum(0) / 2).tolist(), strict=True))
            strata[key] = dict(positive=n, pairs=n * row["negative"], **counts)
    return row


def _summary(rows):
    total = _sum_counts(rows)
    rates = {k: float(np.mean([r["arms"][k]["loss"] / r["pairs"] for r in rows]))
             if all(r["pairs"] for r in rows) else None for k in MODELS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=total, mean_rate=rates)


def _track(ids, labels, prob, j_prob):
    eligible = labels[:, HYP] & _groups(labels)["HYP_no_STTC"][1]
    j, k = j_prob[:, HYP] > .5, prob[MODELS.index("K"), :, HYP] > .5
    cohorts, positions = {}, {}
    for key, mask in (("new_fn", eligible & j & ~k), ("recovered_fn", eligible & ~j & k)):
        n = int(mask.sum())
        cohorts[key] = dict(n=n)
        positions[key] = dict(fit_index=ids[mask].tolist())
        for name in NAMES:
            missed = ids[mask & (prob[MODELS.index(name), :, HYP] <= .5)].tolist()
            cohorts[key][name] = dict(tp=n - len(missed), fn=len(missed))
            positions[key][name + "_fn"] = missed
    return cohorts, positions


def _changes(ids, labels, prob):
    decisions, private = {}, dict(regressions={}, repairs={})
    for new, old in COMPARISONS:
        before, after = prob[[MODELS.index(old), MODELS.index(new)]]
        counts = decisions.setdefault(new, {})[old] = {}
        for c, name in enumerate(CLASSES):
            y, a, b = labels[:, c], before[:, c], after[:, c]
            counts[name] = _decisions(y, a, b)
            wrong_a, wrong_b = (a > .5) != y, (b > .5) != y
            for field, key, mask in (("regressions", "losses", ~wrong_a & wrong_b),
                                     ("repairs", "wins", wrong_a & ~wrong_b)):
                ledger = private[field].setdefault(new, {}).setdefault(old, {})
                ledger[name] = dict(fn=ids[mask & y].tolist(), fp=ids[mask & ~y].tolist())
                if sum(map(len, ledger[name].values())) != counts[name][key]:
                    raise ValueError("Decision positions disagree")
    return decisions, private


def _check_group(row, refs, stratified):
    arms, shared = row["arms"], row["shared_jk"]
    if set(arms) != set(MODELS):
        raise ValueError("Incomplete O arms")
    for name, arm in arms.items():
        ref = refs[name]
        if (any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                or any(arm[k] != ref[k] for k in ("loss", "fn", "fp"))
                or set(arm["vs"]) != {old for new, old in COMPARISONS if new == name}):
            raise ValueError(f"Registered counts or references changed for {name}")
        for old, d in arm["vs"].items():
            base = arms[old]
            if (base["loss"] - d["fixed"] + d["introduced"] != arm["loss"]
                    or not 0 <= d["fixed"] <= min(base["loss"], row["pairs"] - arm["loss"])
                    or not 0 <= d["introduced"] <= min(arm["loss"], row["pairs"] - base["loss"])
                    or base["fn"] + base["fp"] != d["wins"] + d["both_wrong"]
                    or arm["fn"] + arm["fp"] != d["losses"] + d["both_wrong"]):
                raise ValueError("Pair or threshold accounting mismatch")
            if old == "T":
                if any(d[k] != ref[k] for k in ("fixed", "introduced", "wins", "losses", "both_wrong")):
                    raise ValueError("Published comparison against T changed")
                continue
            ancestor = "T" if old == "K" else "K"
            kept = d["retained_over_" + ancestor]
            earlier = base["vs"][ancestor]["fixed"]
            current = arm["vs"][ancestor]["fixed"]
            if not max(0, earlier - d["introduced"], current - d["fixed"]) <= kept <= min(earlier, current):
                raise ValueError("Impossible retained repair count")
    # J and K have identical MI ordering, checked pairwise from their scores in audit().
    k, o = arms["K"], arms["O"]
    fixed = o["vs"]["K"]["fixed"]
    if shared != dict(mass=k["loss"], fixed_by_O=fixed, remaining=k["loss"] - fixed):
        raise ValueError("J/K shared inversion accounting changed")
    if stratified:
        strata = row["by_positive_code"]
        if set(strata) != {"nonzero", "zero"}:
            raise ValueError("Missing code support stratum")
        for s in strata.values():
            if (s["pairs"] != s["positive"] * row["negative"] or s["shared_jk"] != s["K_loss"]
                    or s["fixed_shared_jk"] != s["fixed"]
                    or s["K_loss"] - s["fixed"] + s["introduced"] != s["O_loss"]
                    or not 0 <= s["fixed"] <= s["K_loss"] <= s["pairs"]
                    or not 0 <= s["introduced"] <= s["O_loss"] <= s["pairs"]):
                raise ValueError("Invalid within-stratum support")
        if _sum_counts(list(strata.values())) != dict(
                positive=row["positive"], pairs=row["pairs"], K_loss=k["loss"], O_loss=o["loss"],
                fixed=fixed, introduced=o["vs"]["K"]["introduced"], shared_jk=k["loss"],
                fixed_shared_jk=fixed):
            raise ValueError("Incomplete code support partition")


def check_public(report, folds):
    """Check against public assess() folds and the previous public J→K counts only."""
    if (report["models"] != list(MODELS) or set(folds) != set(MODELS)
            or set(report["groups"]) != set(GROUPS)):
        raise ValueError("Incomplete O case report")
    for group in GROUPS:
        section = report["groups"][group]
        field = "classes" if group == "MI" else "groups"
        rows = []
        for i, row in zip(FOLDS, section["folds"], strict=True):
            if row["outer"] != i or any(folds[k][i]["fold"] != i for k in MODELS):
                raise ValueError("Outer fold order changed")
            _check_group(row, {k: folds[k][i][field][group] for k in MODELS}, group == "MI_only")
            rows.append({k: v for k, v in row.items() if k != "outer"})
        if section != _summary(rows):
            raise ValueError("Published pair totals changed")

    for new, old in COMPARISONS:
        for c in CLASSES:
            d = report["class_decisions"][new][old][c]
            for name, prefix, side in ((old, "base_", "wins"), (new, "", "losses")):
                for key in ("fn", "fp"):
                    if d[prefix + key] != sum(r["classes"][c][key] for r in folds[name]):
                        raise ValueError("Published class errors changed")
                if d[side] + d["both_wrong"] != d[prefix + "fn"] + d[prefix + "fp"]:
                    raise ValueError("Threshold correction totals changed")
            if c == "MI":
                changes = report["groups"]["MI"]["total"]["arms"][new]["vs"][old]
                if any(changes[k] != d[k] for k in ("wins", "losses", "both_wrong")):
                    raise ValueError("MI decisions disagree")

    tracked = report["tracked"]
    for outer, row, previous in zip(FOLDS, tracked["folds"], _read("k_cases")["folds"], strict=True):
        old = previous["comparisons"]["J"]["HYP_no_STTC"]["counts"]["positive"]
        for key, change in (("new_fn", "losses"), ("recovered_fn", "wins")):
            cohort = row[key]
            if previous["outer"] != outer or cohort["n"] != old[change] or any(
                    min(cohort[k]["tp"], cohort[k]["fn"]) < 0
                    or cohort[k]["tp"] + cohort[k]["fn"] != cohort["n"] for k in NAMES):
                raise ValueError("Changed HYP cohort")
    if (_sum_counts(tracked["folds"]) != tracked["total"]
            or {k: r["n"] for k, r in tracked["total"].items()} != COHORTS):
        raise ValueError("Changed HYP cohort totals")


def audit(folds):
    """Accept assess()['folds'] for T, K and all O arms. Save only local positions."""
    locked = constraint.published()["folds"]
    if set(folds) != set(MODELS) or any(json.loads(json.dumps(folds[k])) != locked[k] for k in ("T", "K")):
        raise ValueError("Missing O arms or changed T/K references")
    y, fold = index()
    groups = {g: [] for g in GROUPS}
    tracked, decisions, private = [], [], []
    for i in FOLDS:
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        scores, probs = pairs._load((*MODELS, "J"), i, labels.shape, {**folds, "J": locked["J"]})
        if not np.array_equal(scores[-1, :, MI], scores[1, :, MI]):
            raise ValueError("J/K MI scores no longer agree")
        supported = _supported(i, fold)
        for g in GROUPS:
            mask = np.ones(len(ids), bool) if g == "MI" else _groups(labels)[g][1]
            groups[g].append(_fold(labels[mask, MI], scores[:-1, mask, MI], probs[:-1, mask, MI],
                                   scores[-1, mask, MI], supported[mask] if g == "MI_only" else None))
        cohorts, positions = _track(ids, labels, probs[:-1], probs[-1])
        counts, changes = _changes(ids, labels, probs[:-1])
        tracked.append(cohorts)
        decisions.append(counts)
        private.append(dict(outer=i, tracked=positions, **changes))

    report = dict(
        models=list(MODELS), groups={g: _summary(rows) for g, rows in groups.items()},
        tracked=dict(folds=tracked, total=_sum_counts(tracked)), class_decisions=_sum_counts(decisions),
        definitions=dict(
            groups="Fit only. Raw pair inversions within an outer fold, ties cost half. Pool counts. "
                   "mean_rate weights fold loss rates equally, null if a fold has no pairs.",
            vs="New arm against named reference. Fixed and introduced sum positive parts of the "
               "same-pair loss changes. Retained_over_X sums pairwise minima of both repairs over X. "
               "O vs Oskip, Oshift and Oenergy. Ocommon and Odiff vs O after deletion.",
            shared_jk="Sum pairwise minimum of J/K losses. Fixed_by_O is the sum of positive parts of "
                      "this minimum minus O loss. J and K MI raw scores are identical.",
            by_positive_code="MI_only positives split by any nonzero outer O code coordinate, each "
                             "compared against all eligible negatives. Zero is a proxy for missing windows.",
            decisions="Strict calibrated p > 0.5. Wins correct prior errors, losses regress prior "
                      "correct decisions. Track HYP positives without STTC newly missed or recovered "
                      "by J to K. Individual fit positions stay private."))
    check_public(report, folds)
    path = PRIVATE / "coherence_cases.json"
    text = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing private O regressions changed")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    return report
