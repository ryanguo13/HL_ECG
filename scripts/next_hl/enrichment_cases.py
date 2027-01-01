"""Grouped-fit V comparisons and pruning regressions. No row positions in public results."""

import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint
from .constraint_pairs import _load
from .enrichment import NAMES, REFS
from .metrics import _groups
from .morphology_cases import COHORTS, HYP
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = REFS + NAMES
BASES = (*REFS, "V")
GROUPS = (*CLASSES, *constraint.GROUPS, "MI_norm")
WIDTH = 1 << len(MODELS)
BITS = (np.arange(WIDTH)[None] >> np.arange(len(MODELS)-1, -1, -1)[:, None]) & 1
BITS = BITS.astype(bool)


def _masks(labels):
    if labels.dtype != bool or labels.ndim != 2 or labels.shape[1] != len(CLASSES):
        raise ValueError("Expected aligned binary labels")
    groups = _groups(labels)
    norm, mi = labels.T[:2]
    pure = norm & ~labels[:, 1:].any(1)
    return {**{c: (c, slice(None)) for c in CLASSES},
            **{g: groups[g] for g in constraint.GROUPS}, "MI_norm": ("MI", mi | pure)}


def _hist(errors):
    """First model occupies the most significant bit. Eleven bits require uint16."""
    code = np.zeros(errors.shape[1:], dtype=np.uint16)
    for bit in errors:
        code <<= 1
        code |= bit
    return np.bincount(code.ravel(), minlength=WIDTH)


def _sparse(counts):
    return {format(int(j), f"0{len(MODELS)}b"): int(counts[j]) for j in np.flatnonzero(counts)}


def _partition(truth, raw, prob):
    if (truth.ndim != 1 or truth.dtype != bool or raw.shape != (len(MODELS), len(truth))
            or prob.shape != raw.shape or not np.isfinite(raw).all() or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1))):
        raise ValueError("Expected aligned predictions and probabilities")
    hist = np.zeros(WIDTH, np.int64)
    ties = np.zeros(len(MODELS), np.int64)
    for _, cost in _loss_blocks(truth, raw):
        equal = cost == 1
        if equal.any():
            ties += equal.sum((1, 2))
            hist += _hist(cost > 0) + _hist(cost > 1)
        else:
            hist += 2 * _hist(cost > 0)
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()), ties=ties.tolist(),
                rank2=_sparse(hist), fn=_sparse(_hist(prob[:, truth] <= .5)),
                fp=_sparse(_hist(prob[:, ~truth] > .5)))


def _dense(counts, expected):
    dense = np.zeros(WIDTH, np.int64)
    for mask, n in counts.items():
        if (len(mask) != len(MODELS) or set(mask) - {"0", "1"}
                or type(n) is not int or not 0 < n <= expected):
            raise ValueError("Invalid V error pattern")
        dense[int(mask, 2)] = n
    if int(dense.sum()) != expected:
        raise ValueError("Incomplete V pattern counts")
    return dense


def _counts(part):
    pos, neg = part["positive"], part["negative"]
    if any(type(n) is not int or n < 0 for n in (pos, neg)):
        raise ValueError("Invalid V support")
    pairs = pos * neg
    rank = _dense(part["rank2"], 2 * pairs)
    fn, fp = _dense(part["fn"], pos), _dense(part["fp"], neg)
    ties = np.asarray(part["ties"])
    loss = BITS @ rank
    if (ties.shape != loss.shape or ties.dtype.kind not in "iu" or np.any(ties < 0)
            or np.any(ties > np.minimum(loss, 2 * pairs - loss)) or np.any((loss - ties) % 2)):
        raise ValueError("Inconsistent V half ties")
    wrong = fn + fp
    arms = {}
    for j, name in enumerate(MODELS):
        new = BITS[j]
        vs = {}
        for i, old in enumerate(BASES[:j]):
            before = BITS[i]
            fixed, added = before & ~new, ~before & new
            shared = before & new
            # A comparison to P keeps P's repairs over T and K. A deletion
            # from V additionally tracks V's repairs over P on those same pairs.
            kept = {"retained_over_" + base: int(rank[BITS[h] & ~before & ~new].sum()) / 2
                    for h, base in enumerate(BASES[:i])}
            vs[old] = dict(fixed=int(rank[fixed].sum()) / 2, introduced=int(rank[added].sum()) / 2,
                           shared=int(rank[shared].sum()) / 2, wins=int(wrong[fixed].sum()),
                           losses=int(wrong[added].sum()), both_wrong=int(wrong[shared].sum()), **kept)
        arms[name] = dict(loss=int(loss[j]) / 2, ties=int(ties[j]), fn=int(fn[new].sum()),
                          fp=int(fp[new].sum()), vs=vs)
    return dict(positive=pos, negative=neg, pairs=pairs, arms=arms)


def _summary(parts):
    rows = [_counts(p) for p in parts]
    rates = {k: float(np.mean([r["arms"][k]["loss"] / r["pairs"] for r in rows]))
             if all(r["pairs"] for r in rows) else None for k in MODELS}
    return dict(folds=[dict(outer=i, **r) for i, r in zip(FOLDS, rows, strict=True)],
                total=_sum_counts(rows), mean_rate=rates, patterns=parts)


def _track(ids, labels, prob, jprob, old):
    eligible = labels[:, HYP] & _groups(labels)["HYP_no_STTC"][1]
    j = jprob[:, HYP] > .5
    k, p, v = prob[1:4, :, HYP] > .5
    cohorts, positions = {}, {}
    for key, change in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        mask = eligible & change
        record = dict(fit_index=ids[mask].tolist())
        if (record["fit_index"] != old[key]["fit_index"]
                or ids[mask & ~p].tolist() != old[key]["P_fn"]):
            raise ValueError("Different J/K/P HYP identities")
        row = dict(n=int(mask.sum()))
        for name, values in zip(MODELS[2:], prob[2:, :, HYP], strict=True):
            hit = values > .5
            record[name + "_fn"] = ids[mask & ~hit].tolist()
            row[name] = dict(tp=int((mask & hit).sum()), fn=int((mask & ~hit).sum()),
                             both_tp_with_P=int((mask & p & hit).sum()),
                             both_fn_with_P=int((mask & ~p & ~hit).sum()),
                             both_tp_with_V=int((mask & v & hit).sum()),
                             both_fn_with_V=int((mask & ~v & ~hit).sum()))
        cohorts[key], positions[key] = row, record
    return cohorts, positions


def _changes(ids, labels, prob):
    """Retain record positions privately for each whole-class comparison."""
    wrong = (prob > .5) != labels
    result = dict(repairs={}, regressions={})
    for j, name in enumerate(MODELS):
        for i, ref in enumerate(BASES[:j]):
            for field, changed in (("repairs", wrong[i] & ~wrong[j]),
                                   ("regressions", ~wrong[i] & wrong[j])):
                result[field].setdefault(name, {})[ref] = {
                    c: dict(fn=ids[changed[:, k] & labels[:, k]].tolist(),
                            fp=ids[changed[:, k] & ~labels[:, k]].tolist())
                    for k, c in enumerate(CLASSES)}
    return result


def _check_tracked(tracked):
    previous = _read("occupancy_cases")["tracked"]["folds"]
    for _, row, old in zip(FOLDS, tracked["folds"], previous, strict=True):
        if set(row) != set(COHORTS):
            raise ValueError("Missing V historical cohort")
        for key, cohort in row.items():
            n = cohort["n"]
            if (set(cohort) != {"n", *MODELS[2:]} or n != old[key]["n"]
                    or cohort["P"]["tp"] != old[key]["P"]["tp"]):
                raise ValueError("Historical P cohort changed")
            for name in MODELS[2:]:
                a = cohort[name]
                if any(type(v) is not int or v < 0 for v in a.values()) or a["tp"] + a["fn"] != n:
                    raise ValueError("Invalid V cohort counts")
                for base in ("P", "V"):
                    tp, other = a["tp"], cohort[base]["tp"]
                    same = a["both_tp_with_" + base]
                    if (not max(0, tp + other - n) <= same <= min(tp, other)
                            or a["both_fn_with_" + base] != n - tp - other + same
                            or name == base and same != tp):
                        raise ValueError("Invalid V cohort intersection")
            if cohort["P"]["both_tp_with_V"] != cohort["V"]["both_tp_with_P"]:
                raise ValueError("Asymmetric P/V intersection")
    if (tracked["total"] != _sum_counts(tracked["folds"])
            or {k: v["n"] for k, v in tracked["total"].items()} != COHORTS):
        raise ValueError("Different J/K HYP totals")


def _check_norm(row, cell):
    """The earlier MI ledger split these same negatives by positive comorbidity."""
    left, right = (cell[k] for k in ("single_norm_only", "other_norm_only"))
    if (row["positive"] != left["positive"] + right["positive"]
            or row["negative"] != left["negative"] or left["negative"] != right["negative"]
            or row["pairs"] != left["pairs"] + right["pairs"]):
        raise ValueError("Changed single-label NORM support")
    for name in REFS:
        if any(row["arms"][name][k] != left[k][name] + right[k][name] for k in ("loss", "ties")):
            raise ValueError("Changed reference MI vs NORM ranking")
    for ref in ("T", "K"):
        if any(row["arms"]["P"]["vs"][ref][k] != left["vs"][ref][k] + right["vs"][ref][k]
               for k in ("fixed", "introduced", "shared")):
            raise ValueError("Changed P repairs against pure NORM")


def check_public(cases, folds):
    """Rebuild all comparisons from disjoint aggregate patterns, without private data."""
    if set(folds) != set(MODELS) or cases["models"] != list(MODELS) or set(cases["groups"]) != set(GROUPS):
        raise ValueError("Missing V comparison or group")
    cells = _read("p_cells")["summary"]["folds"]
    for group, panel in cases["groups"].items():
        if panel != _summary(panel["patterns"]):
            raise ValueError("V aggregate patterns disagree with summary")
        for i, row in zip(FOLDS, panel["folds"], strict=True):
            if group == "MI_norm":
                _check_norm(row, cells[i])
                continue
            for name, arm in row["arms"].items():
                source = folds[name][i]
                ref = source["classes" if group in CLASSES else "groups"][group]
                if (source["fold"] != i or any(row[k] != ref[k] for k in ("positive", "negative", "pairs"))
                        or any(arm[k] != ref[k] for k in ("loss", "ties", "fn", "fp"))
                        or name != "T" and any(arm["vs"]["T"][k] != ref[k]
                                               for k in ("fixed", "introduced", "shared", "wins",
                                                         "losses", "both_wrong"))):
                    raise ValueError("V paired errors disagree with grouping ledger")
    if cases["mi_norm_rate"] != cases["groups"]["MI_norm"]["mean_rate"]:
        raise ValueError("MI vs pure NORM gate rates changed")
    _check_tracked(cases["tracked"])


def audit(folds):
    previous = _read("grouped_occupancy")["folds"]
    if (set(folds) != set(MODELS)
            or any(json.loads(json.dumps(folds[k])) != previous[k] for k in REFS)):
        raise ValueError("Invalid V references")
    y, fold = index()
    locked = {**folds, "J": constraint.published()["folds"]["J"]}
    old = json.loads((PRIVATE / "occupancy_cases.json").read_bytes())
    groups, tracked, private = {g: [] for g in GROUPS}, [], []
    for i, earlier in zip(FOLDS, old, strict=True):
        if earlier["outer"] != i:
            raise ValueError("Historical V cohort order changed")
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
                 tracked=dict(folds=tracked, total=_sum_counts(tracked)),
                 definitions=dict(
                     ranking="Fit only. Within-fold raw positive below negative costs 1, tie 0.5. "
                             "Sum counts and average rates equally over folds, null if any group side empty.",
                     MI_norm="All MI positives against negatives with exactly one label, NORM.",
                     patterns="Error bits in model order. Rank2 splits each pair into two layers at loss > 0 "
                              "and > 0.5. FN and FP count individual records at calibrated p > 0.5.",
                     vs="New vs old. Retained_over_X intersects the two arms' repairs over X on each layer.",
                     tracked="HYP positives without STTC newly missed or recovered from J to K. "
                             "Check identical records and changes for P, V and all controls."))
    check_public(cases, folds)
    path = PRIVATE / "enrichment_cases.json"
    encoded = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError("Existing private V record changes differ")
    else:
        path.write_text(encoded, encoding="utf-8", newline="\n")
    return cases
