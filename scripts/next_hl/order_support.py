"""Fit-only coverage and residual MI inversions for the registered G versus C."""

import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from .c_cube import publish
from .decide import prediction
from .metrics import _groups
from .neighbors import MODELS
from .observe import index
from .order import additions
from .split import FOLDS, PUBLIC

MI = SUPERCLASS_NAMES.index("MI")
CELLS = {"both": (True, True), "positive_only": (True, False),
         "negative_only": (False, True), "neither": (False, False)}


def _flags(same, shifted):
    for a in (same, shifted):
        if a.shape != (len(same), 72) or not np.isfinite(a).all():
            raise ValueError("Invalid G measurements")
        values = a.reshape(-1, 8, 9)
        rate = values[:, :, 0]
        if ((rate < 0) | (rate > 1)).any() or values[:, :, 1:][rate == 0].any():
            raise ValueError("Invalid coverage or nonzero unsupported timing")
    supported = (same[:, ::9] > 0).any(axis=1)
    changed = (same != shifted).reshape(-1, 8, 9)
    coverage = changed[:, :, 0].any(axis=1)
    timing = changed[:, :, 1:].any(axis=(1, 2))
    return dict(any_pair=supported, no_pair=~supported, shift_changed=timing | coverage,
                timing_only=timing & ~coverage, coverage_changed=coverage)


def _describe(flags, mask):
    n = int(mask.sum())
    counts = {name: int(v[mask].sum()) for name, v in flags.items()}
    return dict(records=n, counts=counts, fractions={k: v / n if n else None for k, v in counts.items()})


def _masks(y, prob):
    _, group = _groups(y.astype(bool))["MI_only"]
    positive, negative = group & (y[:, MI] == 1), group & (y[:, MI] == 0)
    missed = positive & np.logical_and.reduce([prob[k] <= .5 for k in MODELS])
    return dict(shared_fn=missed, t_tp=positive & (prob["T"] > .5), t_tn=negative & (prob["T"] <= .5),
                positive=positive, negative=negative)


def _cell(c, g, pos, neg):
    """One within-fold support stratum. Work in integer half losses."""
    def cost(score):
        p, n = score[pos, None], score[None, neg]
        return (p < n).astype(np.int8) + (p <= n)

    old, new = cost(c), cost(g)
    common = np.minimum(old, new).sum()
    return dict(pairs=old.size, c_loss=float(old.sum() / 2), g_loss=float(new.sum() / 2),
                g_fixed_vs_c=float((old.sum() - common) / 2),
                g_introduced_vs_c=float((new.sum() - common) / 2), shared_loss=float(common / 2))


def _strata(c, g, supported, positive, negative):
    return {key: _cell(c, g, positive & (supported == p), negative & (supported == n))
            for key, (p, n) in CELLS.items()}


def _sum(rows):
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def _pooled(folds):
    cells = {key: _sum([f[key] for f in folds]) for key in CELLS}
    total = _sum(list(cells.values()))
    for cell in cells.values():
        for key in ("pairs", "g_loss", "shared_loss"):
            cell[key + "_share"] = cell[key] / total[key] if total[key] else None
        cell["shared_loss_rate"] = cell["shared_loss"] / cell["pairs"] if cell["pairs"] else None
    return dict(total=total, cells=cells)


def _locked(outer, records, shape):
    score, prob = {}, {}
    for name in (*MODELS, "G"):
        raw, p, saved = prediction(name, outer)
        row = records[name][outer]
        if (row["fold"] != outer or raw.shape != shape or p.shape != shape
                or any(row[k] != saved[k] for k in ("scores_sha256", "probabilities_sha256"))):
            raise ValueError(f"Changed predictions for {name} fold {outer}")
        score[name], prob[name] = raw[:, MI], p[:, MI]
    return score, prob


def analyze():
    records = {}
    for stage in ("first", "second"):
        records.update(json.loads((PUBLIC / f"grouped_{stage}.json").read_bytes())["folds"])
    registered = json.loads((PUBLIC / "grouped_order.json").read_bytes())["folds"]
    if any(records[k] != registered[k] for k in ("C", "T")):
        raise ValueError("G study changed a reference prediction")
    records["G"] = registered["G"]
    original = json.loads((PUBLIC / "balanced_neighbors.json").read_bytes())["groups"]["MI_only"]
    y, fold = index()
    design = additions()  # verifies shard hashes, the C prefix and Gcount
    flags = _flags(design["G"][:, 93:], design["Gshift"][:, 93:])
    populations = {"fit": np.ones(len(y), bool)}
    populations.update({k: np.zeros(len(y), bool) for k in ("shared_fn", "t_tp", "t_tn")})
    tables = {"mi_only": [], "shared_fn_vs_all_negatives": []}
    for outer, prior in zip(FOLDS, original["folds"], strict=True):
        ids = fold == outer
        score, prob = _locked(outer, records, y[ids].shape)
        masks = _masks(y[ids], prob)
        for name, field in (("shared_fn", "events"), ("t_tp", "t_tp"), ("t_tn", "t_tn")):
            if prior["fold"] != outer or masks[name].sum() != prior[field]:
                raise ValueError("Changed MI neighbor population")
            populations[name][ids] = masks[name]
        for key, pos in (("mi_only", "positive"), ("shared_fn_vs_all_negatives", "shared_fn")):
            tables[key].append(_strata(score["C"], score["G"], flags["any_pair"][ids],
                                       masks[pos], masks["negative"]))
        sums = _sum(list(tables["mi_only"][-1].values()))
        for name in ("C", "G"):
            row = registered[name][outer]["groups"]["MI_only"]
            if row["pairs"] != sums["pairs"] or row["loss"] != sums[name.lower() + "_loss"]:
                raise ValueError("Four support strata do not reconstruct registered losses")
    if populations["shared_fn"].sum() != 523:
        raise ValueError("Expected the original 523 shared MI misses")
    return {
        "support": "At least one of eight adjacent lead pairs with positive same-beat coverage. "
                   "This needs only one jointly valid beat. It does not establish repetition.",
        "shift": "Compare the 72 G and Gshift columns. Timing_only covers changed entry/exit lag, "
                 "direction or repeat statistics with all eight coverage rates unchanged. "
                 "Coverage_changed includes simultaneous timing changes.",
        "selection": "MI_only uses MI alone versus non-NORM MI negatives. T correct at strict p > 0.5. "
                     "Shared misses require p <= 0.5 for every original model " + "/".join(MODELS) + ".",
        "accounting": "G versus C raw MI scores. Pool only within-fold positive-negative pairs. "
                      "A tie costs one half. Shared loss sums the smaller loss on each pair. "
                      "Shares divide by the corresponding total. Rates divide by cell pairs. "
                      "Both and neither refer to the two records, not the same lead pair. "
                      "All negatives remain eligible when positives are restricted to shared misses.",
        "populations": {name: _describe(flags, mask) for name, mask in populations.items()},
        **{key: _pooled(rows) for key, rows in tables.items()},
    }


if __name__ == "__main__":
    publish("order_support", analyze())
