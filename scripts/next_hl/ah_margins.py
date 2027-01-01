"""Reconstruct AH grouped-fit margins from the locked outer heads, without a solve."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import lag, lag_cases as cases, lag_fit as fit, nested, observe
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


TERMS = ("T", "F", "Z", "H", "r", "qr", "Q", "R")
CONTROLS = ("AHsame", "AHrev", "AHjump")
DELETED = ("AHr", "AHq", "AHoff")  # Removed Q, R, both.
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC",
          *("HYP_no_STTC_" + key for key in cases.STRATA))


def _qr(x, w, cols):
    """The R-only design starts at local column zero, corresponding to full column 192."""
    q = int((cols < 192).sum())
    return np.stack((x[:, :q] @ w[:q], x[:, q:] @ w[q:]), axis=2)


def _parts(t, f, z, h, block, name, w):
    cols = fit.solver.LAYOUT["AHoff" if name == "AC" else name]
    if (w.shape != (4310+len(cols), 2) or block.shape != (len(t), len(cols))
            or not np.isfinite(w).all() or w[2711:3671].any()):
        raise ValueError("Bad AH layout or open MI-only block")
    old = np.stack((t @ w[:1895], f @ w[1895:2303], z @ w[2303:2711],
                    h[:, :351] @ w[-639:-288], h[:, 351:495] @ w[-288:-144],
                    h[:, 495:] @ w[-144:]), axis=2)
    return np.concatenate((old, _qr(block, w[3671:-639], cols)), axis=2)


def _cross(a, b, u, v, ids, valid):
    """Change codes under each head. Subtract the corresponding training mean."""
    delta = a-b
    raw = np.stack([_qr(delta, w, fit.solver.LAYOUT["AH"]) for w in (u, v)], axis=-1)
    return raw[valid]-raw[ids].mean(0)


def _replay(i, y, fold, h, blocks, support, locks):
    held, valid = (i,), fold == i
    ids = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(ids, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, ac, prior, stamp = fit._reference(held, fold, old, missing)
    heads, stored = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    heads["AC"], stored[i]["AC"] = ac, prior[i]
    scores, prob = _load(cases.MODELS, i, y[valid].shape, locks)
    raw = dict(zip(cases.MODELS, scores[:, :, [2, 4]], strict=True))
    j = fit.GRID.index(CELL)
    mean = y[ids][:, [2, 4]].mean(0)
    errors = dict(raw=0., centered=0., train=0.)
    centered, slopes = {}, {}
    for name, (coef, bias) in heads.items():
        w, b = coef[j], bias[j]
        np.testing.assert_array_equal(scores[cases.MODELS.index(name)], stored[i][name][j])
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=w, bias=b).items():
                np.testing.assert_array_equal(data[key], value)
        values = _parts(t, f, z, h, blocks.get(name, blocks["AHoff"]), name, w[:, [2, 4]])
        centered[name] = values[valid]-values[ids].mean(0)
        slopes[name] = w[3671:-639][:, [2, 4]]
        rebuilt = values.sum(2)+b[[2, 4]]
        for key, err in (("raw", rebuilt[valid]-raw[name]), ("train", rebuilt[ids].mean(0)-mean),
                         ("centered", centered[name].sum(2)+mean-raw[name])):
            if not np.isfinite(err).all() or abs(err).max() >= ATOL:
                raise ValueError("AH score reconstruction failed")
            errors[key] = max(errors[key], float(abs(err).max()))
    crossed = {k: _cross(blocks["AH"], blocks[k], slopes["AH"], slopes[k], ids, valid)
               for k in CONTROLS}
    return scores, prob, raw, centered, crossed, dict(
        outer=i, n=int(valid.sum()), missing_ac=int(missing[valid].sum()),
        missing_i=int((~support[valid]).sum()), errors=errors)


def _deletions(truth, raw, full):
    """Return AH's repairs and new errors on disjoint half-pair layers."""
    q, r = full[:, 6:].T
    out = {}
    for ref, piece in zip(DELETED, (q, r, q+r), strict=True):
        fixed = raw["AH"]-piece
        scores = np.column_stack((raw["AH"], fixed, raw[ref], raw["AC"]))
        _, _, _, bad = _layers(truth, scores)
        f, a = bad[:, 1] != bad[:, 0], bad[:, 2] != bad[:, 0]
        row = {}
        for k, mask in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            row[k] = [int(np.sum(mask & (bad[:, 0] == err)))/2 for err in (False, True)]
        for k, value in (("fixed", fixed), ("refit", raw[ref])):
            net = _hits(truth, raw["AH"])-_hits(truth, value)
            total = np.add(row["both"], row[k+"_only"])
            if total[0]-total[1] != net:
                raise ValueError("AH deletion counts do not close")
            row[k] = net
        out[ref] = row
    return out


def _flips(truth, raw, parts, crossed):
    """On the actual AH changes, compare old and Q/R margins with the input-only part."""
    names = ("AH", *CONTROLS)
    scores = np.column_stack([raw[k] for k in names])
    left, right, layers, wrong = _layers(truth, scores)
    rows = {}
    for j, ref in enumerate(CONTROLS, 1):
        flip = wrong[:, 0] != wrong[:, j]
        p, n, layer, bad = (x[flip] for x in (left, right, layers, wrong))
        before = scores[p, j]-scores[n, j]
        after = scores[p, 0]-scores[n, 0]
        diff = parts["AH"]-parts[ref]
        delta = diff[p]-diff[n]
        np.testing.assert_allclose(before+delta.sum(1), after, atol=ATOL, rtol=0)
        old, added = delta[:, :6].sum(1), delta[:, 6:].sum(1)
        inputs = crossed[ref].mean(-1)
        code = inputs[p]-inputs[n]
        replay = before+added
        same = ((replay < 0) | ((replay == 0) & (layer == 1))) == bad[:, 0]
        gaps = np.column_stack((before, delta, after, code))
        out = {}
        for name, loss in (("repair", False), ("new", True)):
            pick = bad[:, 0] == loss
            if not pick.any():
                out[name] = dict(n=0)
                continue
            a, b = old[pick], added[pick]
            denom = abs(a).sum()+abs(b).sum()
            out[name] = dict(n=int(pick.sum())/2, pos=len(np.unique(p[pick])), neg=len(np.unique(n[pick])),
                             gap=gaps[pick].mean(0).round(10).tolist(),
                             opposite=int((a*b < 0).sum())/2, qr_only=int(same[pick].sum())/2,
                             cancel=float(1-abs(a+b).sum()/denom) if denom else None)
        rows[ref] = out
    return rows


def _panel(truth, raw, parts, crossed):
    end = raw["AH"]
    vs = {}
    flips = _flips(truth, raw, parts, crossed)
    for ref in (*CONTROLS, *DELETED, "AC"):
        start = raw[ref]
        delta = parts["AH"]-parts[ref]
        vs[ref] = row = _effects(truth, start, end, delta)
        if ref not in CONTROLS:
            continue
        if row["net"] != flips[ref]["repair"]["n"]-flips[ref]["new"]["n"]:
            raise ValueError("AH flip counts do not close")
        code = crossed[ref].mean(-1)
        split = np.column_stack((delta[:, :6].sum(1), code, delta[:, 6:]-code))
        row["split"] = _effects(truth, start, end, split)["contributions"]
        # Only the endpoints were fitted. Keep individual Q and R input swaps separate.
        row["fixed_input"] = []
        for change in (crossed[ref][:, 0], crossed[ref][:, 1], crossed[ref].sum(1)):
            a, b = change.T
            row["fixed_input"].append([_hits(truth, end)-_hits(truth, end-a),
                                       _hits(truth, start+b)-_hits(truth, start)])
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()), pairs=int(truth.sum()*(~truth).sum()),
                vs=vs, deletion=_deletions(truth, raw, parts["AH"]), flips=flips)


def _masks(labels):
    masks = cases._masks(labels)
    _, mi, sttc, cd, hyp = labels.T
    for key in cases.STRATA:
        pos = (mi == (key[0] == "1")) & (cd == (key[1] == "1"))
        masks["HYP_no_STTC_"+key] = ("HYP", ~sttc & (~hyp | pos))
    return masks


def audit():
    locks = lag.locked()
    if any(tuple(row["chosen"]) != CELL for k in ("AC", *fit.NAMES) for row in locks[k]):
        raise ValueError("Unexpected AH grid selection")
    public = _read("lag_cases")
    y, fold, h = fit._inputs()
    blocks, support = fit.design.load((0,), fold), fit.design.support(fold)
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, *values, check = _replay(i, y, fold, h, blocks, support, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        for k, cell in cases._strata(labels, scores).items():
            row = public["hyp_no_sttc_by_positive"][k]["folds"][i]
            if any(row[field] != value for field, value in cell.items()):
                raise ValueError("AH positive-stratum bitmap drift")
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AH public joint bitmap drift")
            j = ("STTC", "HYP").index(target)
            views = [{k: a[use, j] for k, a in view.items()} for view in values]
            groups[group].append(_panel(truth, *views))
        print("AH", i, [g[-1]["vs"]["AHrev"]["net"] for g in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), checks=checks, groups=groups,
                definitions=dict(
                    vs="AH minus reference, held-out within-fold net repairs. Contributions average "
                       "all insertion orders over the eight centered score changes in terms.",
                    split="Alternative order average over old terms together, Q code, R code, Q slope, R slope. "
                          "Code change uses the mean of the two original-unit slopes. Slope receives the remainder.",
                    fixed_input="Switch Q, R, both from control to AH, under AH slopes then control slopes.",
                    deletion="AH vs removing Q (AHr), R (AHq), both (AHoff). Fixed subtracts centered AH scores. "
                             "Refit reads actual heads. Disjoint cells are AH repairs and new errors, in half-pairs.",
                    flips="Actual transitions from each control to AH. Gap lists the starting margin, eight "
                          "changes, final margin, then two code components already included in Q and R. "
                          "Opposite counts old and Q+R changes with opposite signs. Qr_only counts changes "
                          "reproduced with the Q+R score change alone. Cancel is 1-sum|old+QR|/sum(|old|+|QR|).",
                    HYP_no_STTC="Both endpoints lack STTC. Suffix bits restrict only positives by MI then CD."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ah_margins", audit())
