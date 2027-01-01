"""Split existing J/T to K fit-fold pair margins by Fisher order. No fitting."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, k_cases, nested, observe
from .c_cube import publish
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC
from .trajectory_pairs import _sum_counts

REFS = ("J", "T")
TARGETS = ("HYP", "STTC", "MI")
GROUPS = ("HYP_no_STTC", "HYP_CD", "STTC_MI", "MI_only", *TARGETS)
CELLS = ("fixed", "introduced", "shared")
FIELDS = ("first", "second", "other", "fisher", "total")
ATOL = 2e-10


def _layout(inf):
    expected = tuple(f"fv.{moment}.g{k:02d}.pc{j:02d}"
                     for moment in ("mean", "variance") for k in range(24) for j in range(16))
    if (not inf.SECOND_ORDER or (inf.N_COMPONENTS, inf.N_PCS) != (24, 16)
            or len(inf.FEATURE_NAMES) != 1895 or inf.FEATURE_NAMES[583:1351] != expected):
        raise ValueError("Unexpected Fisher order in T")
    return slice(583, 967), slice(967, 1351), np.r_[0:583, 1351:2534]


def _replay(i, y, fold, z, rows, blocks):
    valid = fold == i
    train = observe.training_indices(fold, (i,))
    t = nested.t_matrix((i,), fold)
    x, extra = t[valid], z[valid]
    centered = np.column_stack((x - t[train].mean(0), extra - z[train].mean(0)))
    prior = y[train].mean(0)
    arms, errors = {}, {}
    for name in (*REFS, "K"):
        a = k_cases._read(name, i, x, extra, rows[name][i])
        # Saved coefficients are already in original units. T is zero-padded by _read.
        a["parts"] = np.stack([centered[:, col] @ a["coef"][col] for col in blocks], axis=-1)
        error = float(np.abs(a["parts"].sum(-1) + prior - a["scores"]).max())
        if not error <= ATOL:
            raise ValueError("Training-centered score replay failed")
        arms[name], errors[name] = a, error
    control = [CLASSES.index(label) for label in ("MI", "CD", "NORM")]
    for key in ("coef", "scores"):
        if not np.array_equal(arms["J"][key][:, control], arms["K"][key][:, control]):
            raise ValueError("J and K control outputs changed")
    return arms, errors


def _stats(values, weight):
    """Rows are [first, second, other, Fisher sum, recorded raw]. Keep exact zeros."""
    if (values.shape != (len(weight), len(FIELDS)) or not np.isfinite(values).all()
            or not np.allclose(values[:, :3].sum(1), values[:, 4], atol=ATOL, rtol=0)
            or not np.allclose(values[:, :2].sum(1), values[:, 3], atol=ATOL, rtol=0)):
        raise ValueError("Inconsistent Fisher or raw margin")
    u, v = values[:, :2].T
    return dict(sums=weight @ values, positive=weight @ (values > 0),
                negative=weight @ (values < 0),
                opposed=float(weight @ (((u > 0) & (v < 0)) | ((u < 0) & (v > 0)))))


def _rates(stats, mass):
    if not mass:
        return None
    return dict(mean=(stats["sums"] / mass).round(9).tolist(),
                positive=(stats["positive"] / mass).round(8).tolist(),
                negative=(stats["negative"] / mass).round(8).tolist(),
                opposed=round(stats["opposed"] / mass, 8))


def _fold(truth, raw, parts):
    """Pair within one fold only. Twice the loss is integral, including exact ties."""
    if (truth.ndim != 1 or truth.dtype != bool or raw.shape != (2, len(truth))
            or parts.shape != (*raw.shape, 3) or not np.isfinite(raw).all()
            or not np.isfinite(parts).all()
            or not np.allclose(parts.sum(2)[1] - parts.sum(2)[0], raw[1] - raw[0],
                               rtol=0, atol=ATOL)):
        raise ValueError("Misaligned scores or components")
    values = np.concatenate((parts, parts[..., :2].sum(2, keepdims=True), raw[..., None]), axis=2)
    pos, neg = values[:, truth], values[:, ~truth]
    row = dict(positive=pos.shape[1], negative=neg.shape[1], pairs=pos.shape[1] * neg.shape[1],
               loss=np.zeros(2), ties=np.zeros(2, dtype=np.int64))
    for cell in CELLS:
        row[cell] = dict(mass=0., **{k: _stats(np.empty((0, len(FIELDS))), np.empty(0))
                                     for k in ("ref", "K", "delta")})
    for start, costs in _loss_blocks(truth, raw):
        row["loss"] += costs.sum((1, 2)) / 2
        row["ties"] += (costs == 1).sum((1, 2))
        old, new = costs
        for cell, loss in zip(CELLS, (old - new, new - old, np.minimum(old, new)), strict=True):
            a, b = np.nonzero(loss > 0)
            if not len(a):
                continue
            weights = loss[a, b] / 2
            before, after = pos[:, start + a] - neg[:, b]
            item = row[cell]
            item["mass"] += float(weights.sum())
            for key, margins in (("ref", before), ("K", after), ("delta", after - before)):
                for field, value in _stats(margins, weights).items():
                    item[key][field] += value
    return row


def _finish(row, ref):
    fixed, added, shared = (row[k]["mass"] for k in CELLS)
    if not np.array_equal(row["loss"], [fixed + shared, added + shared]):
        raise ValueError("Broken pair-loss identity")
    result = {k: row[k] for k in ("positive", "negative", "pairs")}
    result.update(loss=row["loss"].tolist(), ties=row["ties"].tolist(), net_fixed=fixed - added)
    for k in CELLS:
        cell = row[k]
        mass = cell["mass"]
        result[k] = dict(mass=mass, **{ref if name == "ref" else name: _rates(cell[name], mass)
                                      for name in ("ref", "K", "delta")})
    return result


def _check(row, locks, ref, previous=None):
    for j, lock in enumerate(locks):
        if (any(row[k] != lock[k] for k in ("positive", "negative", "pairs"))
                or row["loss"][j] != lock["loss"] or row["ties"][j] != lock["ties"]):
            raise ValueError("Pair counts differ from the registered fold")
    for key in CELLS:
        cell = row[key]
        mass = cell["mass"]
        if ref == "T":  # The published K row uses T as its reference.
            if mass != locks[1][key]:
                raise ValueError("Changed T to K repairs")
        elif previous is not None:
            if mass != previous[key]["mass"]:
                raise ValueError("Changed J to K repairs")
            if mass:
                for arm, field in (("ref", "mean_J_margin"), ("K", "mean_K_margin"),
                                   ("delta", "mean_margin_change")):
                    actual = cell[arm]["sums"][3] / mass
                    if not abs(actual - previous[key][field]["Fisher"]) <= ATOL:
                        raise ValueError("Split Fisher differs from previous J to K attribution")


def _misses(labels, arms):
    """Use strict p > .5 and keep the training prior out of the within-record change."""
    c = CLASSES.index("HYP")
    mask = ~labels[:, CLASSES.index("STTC")]
    truth = labels[mask, c]
    raw, prob, parts = (np.stack([arms[k][field][mask, c] for k in ("J", "K")])
                        for field in ("scores", "prob", "parts"))
    above, now = prob > .5
    states = {"new_fn": truth & above & ~now, "recovered": truth & ~above & now}
    ranks, _ = k_cases._rank(truth, raw, states)
    changes = parts[1] - parts[0]
    values = np.column_stack((changes, changes[:, :2].sum(1), raw[1] - raw[0]))
    result = {}
    for key, take in states.items():
        n = int(take.sum())
        result[key] = dict(n=n, rank=ranks[key], raw=raw[:, take].sum(1), prob=prob[:, take].sum(1),
                           delta=_stats(values[take], np.ones(n)))
    return result


def _miss_summary(folds):
    locked = json.loads((PUBLIC / "k_source.json").read_bytes())
    cases = json.loads((PUBLIC / "k_cases.json").read_bytes())["total"]["J"]["HYP_no_STTC"]
    report = {}
    for key, state in (("new_fn", "losses"), ("recovered", "wins")):
        rows = [f[key] for f in folds]
        pooled = _sum_counts(rows)
        n = pooled["n"]
        counts = [r["n"] for r in rows]
        means = locked["hyp_without_sttc"][key]["mean"]
        if (counts != [f[key]["n"] for f in locked["folds"]]
                or n != cases["counts"]["positive"][state] or not n
                or pooled["rank"] != cases["positive_ranking"][state]
                or not np.allclose(pooled["delta"]["sums"][3:] / n,
                                   [means["fisher"], means["raw_sum"]], atol=ATOL, rtol=0)):
            raise ValueError("Previously reported HYP switches changed")
        report[key] = dict(n=n, n_by_fold=counts, rank=pooled["rank"],
                           mean_raw=(pooled["raw"] / n).round(9).tolist(),
                           mean_prob=(pooled["prob"] / n).round(9).tolist(),
                           delta=_rates(pooled["delta"], n))
    return report


def analyze():
    z = constraint.audited_inputs(False)
    rows = constraint.published()["folds"]
    attribution = json.loads((PUBLIC / "k_attribution.json").read_bytes())["groups"]
    y, fold = observe.index()
    with observe.package() as mod:
        blocks = _layout(mod.inference)
    by_ref = {ref: {key: [] for key in GROUPS} for ref in REFS}
    checks, misses = [], []
    for i in FOLDS:
        arms, errors = _replay(i, y, fold, z, rows, blocks)
        checks.append(errors)
        labels = y[fold == i].astype(bool)
        masks = _groups(labels) | {k: (k, np.ones(len(labels), bool)) for k in TARGETS}
        misses.append(_misses(labels, arms))
        for key in GROUPS:
            target, mask = masks[key]
            c = CLASSES.index(target)
            for ref in REFS:
                pair = (ref, "K")
                raw, parts = (np.stack([arms[name][k][mask, c] for name in pair])
                              for k in ("scores", "parts"))
                row = _fold(labels[mask, c], raw, parts)
                table = "classes" if key in TARGETS else "groups"
                locks = [rows[name][i][table][key] for name in pair]
                previous = attribution[key]["folds"][i] if key in attribution else None
                _check(row, locks, ref, previous)
                by_ref[ref][key].append(row)
    comparisons = {}
    for ref, groups in by_ref.items():
        comparisons[ref] = {k: dict(folds=[_finish(r, ref) for r in v],
                                    total=_finish(_sum_counts(v), ref)) for k, v in groups.items()}
    return dict(held_out_fit_records=len(y), folds=list(FOLDS), max_abs_replay_error=checks,
                fields=list(FIELDS), comparisons=comparisons,
                hyp_without_sttc_J_to_K=_miss_summary(misses),
                definitions=dict(
                    scope="Saved outer fit scores only. Each reference vs K. Groups overlap. "
                          "Lists of folds use the indicated order. Loss and tie arrays are [ref,K].",
                    cells="Within-fold raw loss is 1 for an inversion, 0.5 for a tie. Fixed and "
                          "introduced use the positive parts of the loss difference and its reverse. "
                          "Shared uses the minimum. Totals pool these masses, never cross-fold pairs.",
                    fields="Positive minus negative margins. First and second are the two 384-column "
                           "Fisher blocks. Other includes all non-Fisher terms. Fisher is first+second. "
                           "Total is the saved raw margin. Delta is K minus reference.",
                    stats="Mass-weighted means and strict positive/negative fractions in fields order. "
                          "Opposed is the fraction with opposite first and second signs. Empty cells "
                          "give null. All identities checked before rounding.",
                    switches="Strict p>0.5, J then K. Delta here is per record on training-centered "
                             "columns. Rank counts cover all same-fold group negatives per switch."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("fisher_pairs", analyze())
