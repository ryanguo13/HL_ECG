"""Audit AK ranking changes using only the stored grouped-fit outer heads, with no refit."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import ak_margins_geometry as geometry, nested, observe, scatter, scatter_cases as cases
from . import scatter_fit as fit, steady, steady_fit as aj
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import GROUPS, TERMS, _masks, _qr
from .ai_margins import _swap
from .aj_margins_projection import PENALTY, SLICES, TARGETS, _coordinates
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


CONTROLS = ("AKsame", "AJ", "AKshift", "AKdiag")
DELETED = ("AKr", "AKq", "AKoff")
FULL = fit.solver.LAYOUT["AK"]
FLIP_TERMS = ("before", *TERMS[:6], "Q_h", "R_h",
              *(s+"_"+step for s in ("Q", "R") for step in geometry.STEPS),
              "minus_AJ_Q", "minus_AJ_R", "after")


def _max(x):
    error = float(np.max(abs(x)))
    if not np.isfinite(error):
        raise ValueError("Nonfinite AK accounting")
    return error


def _center(x, train):
    return x-x[train].mean(0)


def _sharing(old, new, train, valid, x, beta):
    """Check the substitution using the *observed* old coefficient differences."""
    # old is the change AK minus reference. -old is the ridge projection of new.
    g, p = new.sum(2), -old.sum(2)
    error = _max(x[train].T @ (g[train]-p[train])+PENALTY*beta)
    den = np.sum(g[train]**2, axis=0)
    by = -np.sum(old[train]*g[train, :, None], axis=0)/den[:, None]
    shared = by.sum(1)
    energy = (np.sum(p[train]**2, axis=0)+PENALTY*np.sum(beta**2, axis=0))/den
    if error >= 1e-7 or _max(energy-shared) >= ATOL or np.any((shared < 0) | (shared > 1)):
        raise ValueError("AK old-column substitution failed")
    return dict(normal=error, energy_error=_max(energy-shared), shared=shared.tolist(),
                by_old=by.tolist(), rms=np.sqrt(np.mean(g[valid]**2, axis=0)).tolist(),
                residual_rms=np.sqrt(np.mean((g[valid]-p[valid])**2, axis=0)).tolist())


def _inputs(i, y, fold, h, blocks, prior, support, locks, steps):
    held, valid = (i,), fold == i
    train = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, ac, saved_ac, stamp = fit._reference(held, fold, old, missing)
    del _
    heads, saved = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    previous, before = aj._load(held, aj._signature(stamp, prior, missing, ~support))
    heads.update(AC=ac, AJ=previous["AJ"])
    saved[i].update(AC=saved_ac[i], AJ=before[i]["AJ"])
    np.testing.assert_array_equal(saved[i]["AKsame"], before[i]["AJsame"])
    scores, prob = _load((*cases.MODELS, "AJ"), i, y[valid].shape, locks)
    raw = dict(zip((*cases.MODELS, "AJ"), scores[:, :, TARGETS], strict=True))
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    features = dict(blocks, AC=blocks["AKoff"], AJ=prior["AJ"])
    parts, slopes, beta = {}, {}, {}
    errors = dict(train=0., held=0., steps=0.)
    for name, (coef, bias) in heads.items():
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=coef[j], bias=bias[j]).items():
                np.testing.assert_array_equal(data[key], value)
        np.testing.assert_array_equal(saved[i][name][j], scores[(*cases.MODELS, "AJ").index(name)])
        w = coef[j][:, TARGETS]
        layout = fit.solver.LAYOUT.get(name, FULL if name == "AJ" else FULL[:0])
        if w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all():
            raise ValueError("Unexpected AK layout or MI-only slopes")
        common = np.vstack((w[:2711], w[-639:]))
        if common[scale == 0].any():
            raise ValueError("Nonzero inactive AK coefficient")
        beta[name] = b = np.divide(common, scale[:, None], out=np.zeros_like(common),
                                   where=scale[:, None] > 0)
        shared = np.stack([x[:, s] @ b[s] for s in SLICES], axis=2)
        slopes[name] = w[3671:-639]
        added = _center(_qr(features[name], slopes[name], layout), train)
        parts[name] = np.concatenate((shared, added), axis=2)
        rebuilt = parts[name].sum(2)+mean
        errors["held"] = max(errors["held"], _max(rebuilt[valid]-raw[name]))
        errors["train"] = max(errors["train"], _max(rebuilt[train].mean(0)-mean))

    sharing, swaps, base = {}, {}, {}
    for name in (*CONTROLS, "AC", *DELETED[:2]):
        d = parts["AK"]-parts[name]
        sharing[name] = _sharing(d[:, :, :6], d[:, :, 6:], train, valid, x, beta["AK"]-beta[name])
    for name in CONTROLS:
        delta = blocks["AK"]-features[name]
        swaps[name] = np.stack([_center(_qr(delta, slopes[k], FULL), train)[valid]
                                for k in ("AK", name)], axis=-1)
    for name in ("AK", "AKsame", "AJ"):
        base[name] = _center(_qr(blocks["AKsame"], slopes[name], FULL), train)[valid]
    path = np.stack([_center(_qr(step, slopes["AK"], FULL), train)[valid] for step in steps.transpose(1, 0, 2)],
                    axis=-1)
    path0 = np.stack([_center(_qr(step, slopes["AKsame"], FULL), train)[valid]
                      for step in steps.transpose(1, 0, 2)], axis=-1)
    path = np.stack((path, path0), axis=-1)
    errors["steps"] = _max(path.sum(3)-swaps["AKsame"])
    if max(errors.values()) >= ATOL:
        raise ValueError("AK stored head reconstruction failed")
    effect_rms = {k: np.sqrt(np.mean(_center(_qr(features[k]-features["AKsame"],
                      slopes["AKsame"], FULL), train)[valid]**2, axis=0)).tolist()
                  for k in geometry.ADJUSTED}
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), errors=errors, sharing=sharing,
                 same_head_rms=effect_rms)
    return (scores[:-1], prob[:-1], {k: raw[k] for k in heads},
            {k: v[valid] for k, v in parts.items()}, swaps, base, path, check)


def _flips(truth, start, end, old, h, steps, offset):
    """Unaveraged sums in each direction. Two layers split the mass of exact ties."""
    p, n, _, bad = _layers(truth, np.column_stack((start, end, start, end)))
    columns = np.column_stack((start, old, h, steps.reshape(len(start), 8), offset, end))
    gaps = columns[p]-columns[n]
    np.testing.assert_allclose(gaps[:, :-1].sum(1), gaps[:, -1], atol=ATOL, rtol=0)
    a, b = gaps[:, 1:7].sum(1), gaps[:, 7:-1].sum(1)
    report = {}
    for name, loss in (("repair", False), ("new", True)):
        m = bad[:, 1] == loss
        report[name] = dict(n=int(m.sum())/2, pos=len(np.unique(p[m])), neg=len(np.unique(n[m])),
                            opposite=int(np.sum(m & (a*b < 0)))/2,
                            absolute=[float(np.sum(abs(x[m]))/2) for x in (a, b, a+b)],
                            sums=(gaps[m].sum(0)/2).tolist())
    return report


def _deletions(truth, raw, full):
    """Compare the fixed and re-solved deletions on identical half-pairs."""
    q, r = full[:, 6:].T
    out = {}
    end = raw["AK"]
    for name, piece in zip(DELETED, (q, r, q+r), strict=True):
        fixed = end-piece
        _, _, _, bad = _layers(truth, np.column_stack((end, fixed, raw[name], end)))
        f, a = bad[:, 0] != bad[:, 1], bad[:, 0] != bad[:, 2]
        out[name] = row = {}
        for key, use in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            row[key] = [int(np.sum(use & (bad[:, 0] == loss)))/2 for loss in (False, True)]
        for key, score in (("fixed", fixed), ("refit", raw[name])):
            row[key] = _hits(truth, end)-_hits(truth, score)
            a1, b1 = np.add(row["both"], row[key+"_only"])
            if row[key] != a1-b1:
                raise ValueError("AK deletions do not close")
    return out


def _panel(truth, raw, parts, swaps, base, path):
    end = raw["AK"]
    vs = {}
    for name in (*CONTROLS, "AC"):
        start = raw[name]
        delta = parts["AK"]-parts[name]
        vs[name] = row = _effects(truth, start, end, delta)
        if name in CONTROLS:
            row["fixed_input"] = _swap(truth, start, end, swaps[name])
        if name not in ("AKsame", "AJ"):
            continue
        common = base["AK"]-base[name]
        offset = base[name]-parts[name][:, 6:]
        steps = path[..., 0]
        row["flips"] = flips = _flips(truth, start, end, delta[:, :6], common, steps, offset)
        if flips["repair"]["n"]-flips["new"]["n"] != row["net"]:
            raise ValueError("AK flips do not close")
        old = delta[:, :6].sum(1)
        if name == "AJ":
            split = np.column_stack((old, common, steps.sum(2), offset))
            row["via_same"] = _effects(truth, start, end, split)["contributions"]
            continue
        for key, left, right in (("operations", (0, 1), (2, 3)), ("directions", (0, 2), (1, 3))):
            a, b = path[:, :, left].sum(2), path[:, :, right].sum(2)
            split = np.column_stack((old, common, a[..., 0], b[..., 0]))
            row[key] = _effects(truth, start, end, split)["contributions"]
            # First switch only a, leaving the second component off in both heads.
            row[key+"_first"] = _swap(truth, start, end-b[..., 0].sum(1), a)
    deletion = _deletions(truth, raw, parts["AK"])
    if deletion["AKoff"]["refit"] != vs["AC"]["net"]:
        raise ValueError("AKoff drift")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), vs=vs, deletion=deletion)


def audit():
    locks, previous = scatter.locked(), steady.locked()
    if (fit.GRID != aj.GRID or any(tuple(r["chosen"]) != CELL
            for lock, names in ((locks, (*fit.NAMES, "AC")), (previous, ("AJ", "AJsame")))
            for k in names for r in lock[k])):
        raise ValueError("Unexpected AK or AJ grid selection")
    locks["AJ"] = previous["AJ"]
    public = _read("scatter_cases")
    y, fold, h = fit._inputs()
    stats = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    support, blocks = fit.design._read(fold, codes=True, diagnostics=stats)
    valid, prior = aj.design._read(fold, codes=True)
    np.testing.assert_array_equal(valid, support)
    np.testing.assert_array_equal(blocks["AKsame"], prior["AJsame"])
    if fit.design.CODES[:3] != geometry.ADJUSTED:
        raise ValueError("AK diagnostic arm order drift")
    steps, summary = geometry.decompose(blocks, stats)
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, raw, parts, swaps, base, path, check = _inputs(
            i, y, fold, h, blocks, prior, support, locks, steps)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        for k, cell in cases._strata(labels, scores).items():
            r = public["hyp_no_sttc_by_positive"][k]["folds"][i]
            if any(r[key] != value for key, value in cell.items()):
                raise ValueError("AK stratum drift")
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AK public ranking bitmap drift")
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, swaps, base)]
            groups[group].append(_panel(truth, *views, path[use, j]))
        print("AK", i, [rows[-1]["vs"]["AKsame"]["net"] for rows in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), flip_terms=list(FLIP_TERMS),
                steps=list(geometry.STEPS), geometry=summary, partitions=checks, groups=groups,
                definitions=dict(
                    geometry="D=sqrt(2*(h²+1/144)). Scatter=(a-h)/D, restore=final-a/D. "
                             "Parallel and orthogonal to h. Cross=twice scatter dot restore on each.",
                    sharing="Observed change in Q+R scores AK minus reference, projected onto the old "
                            "columns by the actual negated coefficient change. Inner products on training "
                            "rows divided by change energy. RMS before and after on held rows. STTC, HYP.",
                    same_head_rms="Held input change from AKsame, under AKsame slopes. STTC,HYP by Q,R. "
                                  "All components centered using the respective training partition.",
                    vs="AK minus named reference. Half-tie net repairs. Contributions are exact order "
                       "averages on T,F,Z,H,r,qr,Q,R changes. Only endpoints were fitted.",
                    fixed_input="Switch Q, R, both inputs under AK then reference slopes. For AKsame "
                                "operations_first switches only scatter, directions_first only parallel.",
                    operations="Order averages on old together, Q and R slope changes at b(h), Q and R "
                               "scatter, Q and R restoration at AK slopes. Directions instead splits "
                               "along h then orthogonal. Via_same uses total AK change then minus AJ offset.",
                    flips="Actual changes on aligned half-pairs. Gap sums in flip_terms order. Absolute "
                          "sums for old, added, both. Opposite counts old and added changes of opposite signs.",
                    deletion="AK vs deleting Q, R or both. Fixed subtracts the centered block. Refit reads "
                             "stored heads. Disjoint cells list AK repairs and new errors.",
                    HYP_no_STTC="Both endpoints lack STTC. Suffix restricts only positives by MI then CD."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ak_margins", audit())
