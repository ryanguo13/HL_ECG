"""Explain published J to K fit-fold ranking changes, without fitting another head."""

from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, masked_ridge, nested, observe
from .c_cube import publish
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS
from .trajectory_pairs import _sum_counts

MODELS = ("J", "K")
COMPONENTS = ("source", "rest", "Fisher", "odd", "even", "Hloop", "r", "qr")
FIELDS = (*COMPONENTS, "morphology", "total")
CELLS = ("fixed", "introduced", "shared")
ATOL = 2e-10


def _blocks(source):
    source = np.asarray(source)
    if (source.dtype.kind not in "iu" or source.shape != (272,) or len(np.unique(source)) != 272
            or source.min() < 0 or source.max() >= 583):
        raise ValueError("Invalid morphology source columns")
    return (source, np.setdiff1d(np.arange(583), source), slice(583, 1351),
            slice(1351, 1623), slice(1623, 1895), slice(1895, 2246),
            slice(2246, 2390), slice(2390, 2534))


def _selected(name, i, row, n):
    slot = constraint.GRID.index((10., 10.))
    with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as f:
        best, w, bias, raw = (f[k] for k in ("best", "coef", "bias", "scores"))
    if (row["fold"] != i or row["chosen"] != [10, 10] or best.shape != ()
            or best.dtype.kind not in "iu" or int(best) != slot or w.shape != (2534, 5)
            or bias.shape != (5,) or raw.shape != (n, 5)
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (w, bias, raw))
            or sha256(raw.astype("<f8").tobytes()).hexdigest() != row["scores_sha256"]):
        raise ValueError("Changed J/K selection or outer head")
    with np.load(nested.GRID / name / f"{i}.npz", allow_pickle=False) as grid:
        for key, actual in (("coef", w), ("bias", bias), (f"v{i}", raw)):
            if not np.array_equal(grid[key][slot], actual):
                raise ValueError("Head differs from its outer grid entry")
    return w, bias, raw


def _decompose(valid, mean, prior, heads, blocks):
    """Work in original units. The shared training prior drops out of all margins."""
    x = valid - mean
    weights, bias, raw = (np.stack(a) for a in zip(*heads, strict=True))
    parts = np.stack([x[:, col] @ weights[:, col] for col in blocks], axis=-1)
    replay = parts.sum(-1) + prior
    errors = dict(intercept=float(np.abs(mean @ weights + bias - prior).max()),
                  replay=float(np.abs(replay - raw).max()),
                  delta=float(np.abs((parts[1] - parts[0]).sum(-1) - (raw[1] - raw[0])).max()))
    if not all(np.isfinite(e) and e <= ATOL for e in errors.values()):
        raise ValueError("Training mean or decomposition mismatch")
    return raw, parts, errors


def _balance(a, b, weights):
    """Weighted same/opposite sign counts and absolute cancellation."""
    return np.array([weights @ (a * b > 0), weights @ (a * b < 0),
                     weights @ np.abs(a + b), weights @ (np.abs(a) + np.abs(b))])


def _balance_summary(values, mass):
    same, opposite, net, gross = values
    return dict(same=float(same / mass) if mass else None,
                opposite=float(opposite / mass) if mass else None,
                cancellation=float(1 - net / gross) if gross else None)


def _mapping(values):
    return dict(zip(FIELDS, values, strict=True))


def _shrinkage(x, blocks, weights, parts, raw):
    """Full held-out fold, including correctly ordered pairs' records."""
    norms = np.stack([np.linalg.norm(weights[:, col], axis=1)
                      for col in (*blocks, slice(583), slice(None))], axis=-1)
    scores = np.concatenate((parts, parts[..., :2].sum(-1, keepdims=True), raw[..., None]), axis=-1)
    sd = scores.std(axis=1)
    result = {}
    for target in (*constraint.SH, "MI"):
        c = CLASSES.index(target)
        row = {}
        for j, name in enumerate(MODELS):
            # Compare each response to its own original feature before summing over features.
            def cells(col):
                return (x[:, col] * weights[j, col, c]).ravel()

            a = cells(blocks[0])
            ones = np.ones(len(a))
            aligned = {COMPONENTS[k]: _balance_summary(_balance(a, cells(blocks[k]), ones), len(a))
                       for k in (3, 4)}
            row[name] = dict(coef_l2=_mapping(norms[j, c].tolist()),
                             score_sd=_mapping(sd[j, c].tolist()), matched_source=aligned)
        for key, values in (("coef_l2_ratio", norms), ("score_sd_ratio", sd)):
            row[key] = _mapping([float(k / j) if j else None for j, k in values[:, c].T])
        result[target] = row
    return result


def _replay(i, y, fold, z, rows, blocks):
    held = fold == i
    t = nested.t_matrix((i,), fold)
    bounded = np.tanh(t[:, blocks[0]])
    if not (np.array_equal(bounded, t[:, blocks[3]])
            and np.array_equal(bounded ** 2, t[:, blocks[4]])):
        raise ValueError("Mismatch between morphology sources and bounded columns")
    train_t, train_z, target = t[~held], z[~held], y[~held]
    heads, residuals = [], {}
    for name in MODELS:
        row = rows[name][i]
        w, b, raw = _selected(name, i, row, int(held.sum()))
        mask, base = constraint.specification(name)
        err = masked_ridge.check_solution(train_t, target, train_z, mask, row["chosen"], w, b,
                                          base_relative=base)
        if not np.isfinite(err) or err > 1e-7:
            raise ValueError("Selected head fails its normal equations")
        residuals[name + "_ridge"] = err
        heads.append((w, b, raw))
    mean = np.concatenate((train_t.mean(0), train_z.mean(0)))
    valid = np.column_stack((t[held], z[held]))
    raw, parts, errors = _decompose(valid, mean, target.mean(0), heads, blocks)
    weights = np.stack([head[0] for head in heads])
    unchanged = [CLASSES.index(c) for c in ("NORM", "MI", "CD")]
    for key, a in (("raw", raw), ("coef", weights)):
        err = float(np.abs((a[1] - a[0])[:, unchanged]).max())
        if not err <= ATOL:
            raise ValueError("Unexpected change to control outputs")
        errors["control_" + key] = err
    summary = _shrinkage(valid - mean, blocks, weights, parts, raw)
    return raw, parts, dict(outer=i, max_abs_error=errors | residuals, shrinkage=summary)


def _fold(truth, raw, parts):
    """Accumulate block changes on exactly the pairs selected by saved raw scores."""
    if (truth.dtype != bool or truth.ndim != 1 or raw.shape != (2, len(truth))
            or parts.shape != (*raw.shape, len(COMPONENTS))
            or not np.isfinite(raw).all() or not np.isfinite(parts).all()
            or not np.allclose((parts[1] - parts[0]).sum(1), raw[1] - raw[0], rtol=0, atol=ATOL)):
        raise ValueError("Misaligned scores or inconsistent components")
    values = np.concatenate((parts, parts[..., :2].sum(-1, keepdims=True), raw[..., None]), axis=-1)
    p, n = values[:, truth], values[:, ~truth]
    row = dict(positive=p.shape[1], negative=n.shape[1], pairs=p.shape[1] * n.shape[1],
               J_loss=0., K_loss=0.)
    for key in CELLS:
        row[key] = dict(mass=0., positive=np.zeros(len(FIELDS)), negative=np.zeros(len(FIELDS)),
                        margins=np.zeros((2, len(FIELDS))), source=np.zeros((3, 2, 4)))
    for start, (old, new) in _loss_blocks(truth, raw):
        row["J_loss"] += int(old.sum()) / 2
        row["K_loss"] += int(new.sum()) / 2
        for key, cost in zip(CELLS, (old - new, new - old, np.minimum(old, new)), strict=True):
            a, b = np.nonzero(cost > 0)
            if not len(a):
                continue
            w = cost[a, b] / 2
            pos, neg = p[:, start + a], n[:, b]
            margins = pos - neg
            cell = row[key]
            cell["mass"] += float(w.sum())
            cell["positive"] += w @ (pos[1] - pos[0])
            cell["negative"] += w @ (neg[1] - neg[0])
            cell["margins"] += w @ margins
            for j, d in enumerate((*margins, margins[1] - margins[0])):
                for k, col in enumerate((3, 4)):
                    cell["source"][j, k] += _balance(d[:, 0], d[:, col], w)
    return row


def _finish(row):
    result = dict(row)
    shared = row["shared"]["mass"]
    result["net_fixed"] = row["fixed"]["mass"] - row["introduced"]["mass"]
    if (row["J_loss"] != shared + row["fixed"]["mass"]
            or row["K_loss"] != shared + row["introduced"]["mass"]):
        raise ValueError("Pair loss accounting mismatch")
    for key in CELLS:
        cell = row[key]
        mass = cell["mass"]

        def means(values):
            return _mapping((values / mass).tolist() if mass else [None] * len(FIELDS))

        p, n = cell["positive"], cell["negative"]
        j, k = cell["margins"]
        if not np.allclose(p - n, k - j, atol=ATOL * mass, rtol=0):
            raise ValueError("Margin change does not match the two sides")
        balance = {name: {label: _balance_summary(s, mass)
                          for label, s in zip(("odd", "even"), stats, strict=True)}
                   for name, stats in zip((*MODELS, "delta"), cell["source"], strict=True)}
        result[key] = dict(mass=mass, mean_positive_change=means(p), mean_negative_change=means(n),
                           mean_margin_change=means(p - n), mean_J_margin=means(j),
                           mean_K_margin=means(k), source_balance=balance)
    return result


def analyze():
    z = constraint.audited_inputs(False)
    rows = constraint.published()["folds"]
    y, fold = observe.index()
    with observe.package() as package:
        blocks = _blocks(package.inference._T_COLUMNS)
    checks = []
    groups = {k: [] for k in constraint.GROUPS}
    for i in FOLDS:
        raw, parts, check = _replay(i, y, fold, z, rows, blocks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _groups(labels)
        for key, values in groups.items():
            target, mask = masks[key]
            c = CLASSES.index(target)
            row = _fold(labels[mask, c], raw[:, mask, c], parts[:, mask, c])
            for name in MODELS:
                lock = rows[name][i]["groups"][key]
                if (any(row[k] != lock[k] for k in ("positive", "negative", "pairs"))
                        or row[name + "_loss"] != lock["loss"]):
                    raise ValueError(f"Changed group or loss for {name}, {key}, fold {i}")
            values.append(row)
    return dict(
        models=list(MODELS), held_out_fit_records=len(y), chosen_each_fold=[10, 10], checks=checks,
        component_widths=dict(zip(COMPONENTS, (272, 311, 768, 272, 272, 351, 144, 144), strict=True)),
        groups={k: dict(folds=[dict(outer=i, **_finish(r)) for i, r in zip(FOLDS, v, strict=True)],
                        total=_finish(_sum_counts(v))) for k, v in groups.items()},
        definitions=dict(
            scope="Published raw J to K scores on held-out fit folds only. No training or new ranking. "
                  "Conditional descriptions on overlapping groups and dependent pairs, not deletion effects.",
            components="Original-unit coefficients times outer-training-centered features. The common "
                       "training prior cancels. Morphology is source plus rest, not a ninth term. "
                       "Odd and even are tanh(source) and its square. Total uses recorded raw scores.",
            pairs="Within each fold a positive below a negative costs 1, a tie 0.5. Fixed and introduced "
                  "are positive parts of J minus K loss and its reverse. Shared is the pairwise minimum. "
                  "Totals pool these masses across folds. No cross-fold pairs.",
            means="Weight means by cell loss mass. Margins are positive minus negative. Changes are K "
                  "minus J. Empty means and ratios with a zero denominator are null.",
            shrinkage="Per output across the whole held-out fold. Coef L2 in original units, population "
                      "SD of block score and K/J ratios. Coefficient units differ across blocks.",
            balance="Compare source with odd or even. Same and opposite are strict sign fractions, "
                    "zeros count as neither. Cancellation is one minus weighted absolute sum of the two "
                    "terms together divided by weighted sum of their separate absolute values. "
                    "Source_balance compares block margins for J, K and their changes. Matched_source "
                    "compares centered contributions before aggregation for each record and each of "
                    "272 matching column pairs, equally weighted.",
        ))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("k_attribution", analyze())
