"""Replay AL raw margins and observed deletions on the five grouped-fit holdouts."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import nested, observe, warp, warp_cases as cases, warp_fit as fit
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import GROUPS, TERMS, _masks, _qr
from .ai_margins import _swap
from .aj_margins_projection import SLICES, TARGETS, _coordinates
from .ak_margins import _center, _sharing
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


CONTROLS = ("ALsame", "ALshift", "ALflip")
DELETED = ("ALr", "ALq", "ALoff")  # Removed Q, R, both.
SWAPS = (("AL", "ALsame"), ("AL", "ALshift"), ("AL", "ALflip"),
         ("ALshift", "ALsame"), ("ALflip", "ALsame"))
COMPARISONS = (*SWAPS, ("AL", "AC"), ("AL", "ALr"), ("AL", "ALq"))
MIXED = ("old", "Q_slope", "R_slope", "Q_input", "R_input")


def _error(x):
    value = float(np.max(abs(x)))
    if not value < ATOL:
        raise ValueError("AL margin identity failed")
    return value


def _replay(i, y, fold, h, support, blocks, locks):
    """Bind the cached head to its design, then reproduce both outputs without fitting."""
    held, valid = (i,), fold == i
    train = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, ac, prior, stamp = fit._reference(held, fold, old, missing)
    del _
    heads, saved = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    heads["AC"], saved[i]["AC"] = ac, prior[i]
    scores, prob = _load(cases.MODELS, i, y[valid].shape, locks)
    raw = {k: scores[cases.MODELS.index(k)][:, TARGETS] for k in heads}
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    old_mean = np.concatenate([a[train].mean(0) for a in (t, f, z, h)])
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    parts, slopes, beta = {}, {}, {}
    errors = dict(raw=0., centered=0., intercept=0., swap=0.)
    for name, (coef, bias) in heads.items():
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=coef[j], bias=bias[j]).items():
                np.testing.assert_array_equal(data[key], value)
        np.testing.assert_array_equal(saved[i][name][j], scores[cases.MODELS.index(name)])
        w = coef[j][:, TARGETS]
        k = "ALoff" if name == "AC" else name
        layout = fit.solver.LAYOUT[k]
        if w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all():
            raise ValueError("Unexpected AL layout or nonzero MI-only slopes")
        common = np.vstack((w[:2711], w[-639:]))
        if common[scale == 0].any():
            raise ValueError("Nonzero constant-column coefficient")
        beta[name] = b = np.divide(common, scale[:, None], out=np.zeros_like(common),
                                   where=scale[:, None] > 0)
        base = np.stack([x[:, sl] @ b[sl] for sl in SLICES], axis=2)
        slopes[name] = w[3671:-639]
        qr = _qr(blocks[k], slopes[name], layout)
        parts[name] = np.concatenate((base, _center(qr, train)), axis=2)
        # Only Irel is rescaled. The original raw intercept must absorb all column means.
        rebuilt = parts[name].sum(2)+mean
        errors["centered"] = max(errors["centered"], _error(rebuilt[valid]-raw[name]))
        offset = old_mean @ common+bias[j, list(TARGETS)]
        errors["raw"] = max(errors["raw"], _error(base[valid].sum(2)+qr[valid].sum(2)+offset-raw[name]))
        errors["intercept"] = max(errors["intercept"], _error(offset+qr[train].mean(0).sum(1)-mean))

    sharing, swaps = {}, {}
    for end, start in COMPARISONS:
        delta = parts[end]-parts[start]
        sharing[end+"-"+start] = _sharing(delta[:, :, :6], delta[:, :, 6:], train, valid,
                                          x, beta[end]-beta[start])
        if (end, start) not in SWAPS:
            continue
        layout = fit.solver.LAYOUT[end]
        change = blocks[end]-blocks[start]
        direct = np.stack([_center(_qr(change, slopes[k], layout), train)[valid]
                           for k in (end, start)], axis=-1)
        swaps[end, start] = direct
        # Symmetric product difference checks both routes around the two-head square.
        center = .5*(blocks[end]+blocks[start])
        coef_change = _center(_qr(center, slopes[end]-slopes[start], layout), train)[valid]
        err = _error(coef_change+direct.mean(-1)-delta[valid, :, 6:])
        errors["swap"] = max(errors["swap"], err)
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), errors=errors, sharing=sharing)
    return scores, prob, raw, {k: v[valid] for k, v in parts.items()}, swaps, check


def _flips(truth, start, end, delta, direct=None):
    """Separate real repairs and regressions, including agreement under either fixed head."""
    others = (start, end) if direct is None else (end-direct[:, :, 0].sum(1),
                                                 start+direct[:, :, 1].sum(1))
    p, n, _, bad = _layers(truth, np.column_stack((start, end, *others)))
    changed = bad[:, 0] != bad[:, 1]
    p, n, bad = p[changed], n[changed], bad[changed]
    cols = np.column_stack((start, delta, end))
    gaps = cols[p]-cols[n]
    np.testing.assert_allclose(gaps[:, :-1].sum(1), gaps[:, -1], atol=ATOL, rtol=0)
    old, added = gaps[:, 1:7].sum(1), gaps[:, 7:9].sum(1)
    rows = {}
    for key, wrong in (("repair", False), ("new", True)):
        m = bad[:, 1] == wrong
        row = rows[key] = dict(n=int(m.sum())/2, pos=len(np.unique(p[m])), neg=len(np.unique(n[m])),
                               sums=(gaps[m].sum(0)/2).tolist(), opposite=int(np.sum(m & (old*added < 0)))/2,
                               absolute=[float(abs(a[m]).sum()/2) for a in (old, added, old+added)])
        if direct is not None:
            # bit 2: at ending slopes, bit 1: at starting slopes. Mask is conditional on a real flip.
            code = 2*(bad[m, 2] == bad[m, 0])+(bad[m, 3] == bad[m, 1])
            row["agreement"] = (np.bincount(code, minlength=4)/2).tolist()
            row["input_sums"] = ((direct[p[m]]-direct[n[m]]).sum(0)/2).tolist()
    return rows


def _deletions(truth, raw, full, labels=None):
    """Use AL minus deletion throughout. Optionally stratify the HYP_CD Q deletion."""
    q, r = full[:, 6:].T
    out = {}
    for k, piece in zip(DELETED, (q, r, q+r), strict=True):
        fixed = raw["AL"]-piece
        p, n, _, bad = _layers(truth, np.column_stack((raw["AL"], fixed, raw[k], raw["AL"])))
        a, b = bad[:, 0] != bad[:, 1], bad[:, 0] != bad[:, 2]
        row = out[k] = {}
        for key, mask in (("both", a & b), ("fixed_only", a & ~b), ("refit_only", b & ~a)):
            row[key] = [int(np.sum(mask & (bad[:, 0] == loss)))/2 for loss in (False, True)]
        for key, score in (("fixed", fixed), ("refit", raw[k])):
            row[key] = _hits(truth, raw["AL"])-_hits(truth, score)
            gain, loss = np.add(row["both"], row[key+"_only"])
            if gain-loss != row[key]:
                raise ValueError("AL deletion mismatch")
        if k != "ALr" or labels is None:
            continue
        _, mi, sttc, cd, hyp = labels.T
        if not cd.all() or not np.array_equal(truth, hyp):
            raise ValueError("HYP_CD labels required")
        cells = row["by_cd"] = {}
        for index in range(8):
            key = f"{index:03b}"
            pos = hyp & (mi == bool(index & 4)) & (sttc == bool(index & 2))
            neg = ~hyp & (sttc == bool(index & 1))
            valid = pos[p] & neg[n]
            cell = cells[key] = dict(positive=int(pos.sum()), negative=int(neg.sum()))
            for mode, flips in (("fixed", a), ("refit", b)):
                cell[mode] = [int(np.sum(valid & flips & (bad[:, 0] == loss)))/2
                              for loss in (False, True)]
        for mode in ("fixed", "refit"):
            if sum(c[mode][0]-c[mode][1] for c in cells.values()) != row[mode]:
                raise ValueError("CD strata do not close")
    return out


def _panel(truth, raw, parts, swaps, labels=None):
    rows = {}
    for after, before in COMPARISONS:
        start, end = raw[before], raw[after]
        delta = parts[after]-parts[before]
        row = rows[after+"-"+before] = _effects(truth, start, end, delta)
        direct = swaps.get((after, before))
        if direct is not None:
            row["fixed_input"] = _swap(truth, start, end, direct)
            step = direct.mean(-1)
            mixed = np.column_stack((delta[:, :6].sum(1), delta[:, 6:]-step, step))
            row["mixed"] = _effects(truth, start, end, mixed)["contributions"]
        flips = row["flips"] = _flips(truth, start, end, delta, direct)
        if flips["repair"]["n"]-flips["new"]["n"] != row["net"]:
            raise ValueError("AL actual margin count mismatch")
    deletion = _deletions(truth, raw, parts["AL"], labels)
    for k, d in deletion.items():
        if d["refit"] != rows["AL-"+("AC" if k == "ALoff" else k)]["net"]:
            raise ValueError("AL refit net mismatch")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), comparisons=rows, deletion=deletion)


def audit():
    locks = warp.locked()
    if any(tuple(row["chosen"]) != CELL for k in ("AC", *fit.NAMES) for row in locks[k]):
        raise ValueError("Unexpected AL grid selection")
    public = _read("warp_cases")
    y, fold, h = fit._inputs()
    support, blocks = fit.design._read(fold, codes=True)
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, raw, parts, swaps, check = _replay(i, y, fold, h, support, blocks, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        for k, cell in cases._strata(labels, scores).items():
            r = public["hyp_no_sttc_by_positive"][k]["folds"][i]
            if any(r[key] != value for key, value in cell.items()):
                raise ValueError("AL stratum drift")
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AL ranking bitmap drift")
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, swaps)]
            groups[group].append(_panel(truth, *views, labels[use] if group == "HYP_CD" else None))
        print("AL", i, [r[-1]["comparisons"]["AL-ALsame"]["net"] for r in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), mixed_terms=list(MIXED),
                partitions=checks, groups=groups, definitions=dict(
                    comparisons="End minus start. Net repairs with half-ties. Contributions average all "
                                "orders of inserting the eight raw changes. Only endpoints were fitted.",
                    mixed="Input difference at average slopes, slope difference at average inputs. "
                          "All old columns together. Exact order averages on the five resulting changes.",
                    fixed_input="Replace Q, R, both. Each row fixes end then start slopes. Other blocks "
                                "and the unswitched input stay at that head's own values.",
                    flips="Actual half-pair changes. Gap sums for start, eight terms and end. Absolute "
                          "sums of old, Q+R and total changes. Opposite counts opposite signs of old and Q+R.",
                    agreement="Actual flips also seen under neither, start only, end only or both fixed "
                              "heads when swapping both inputs. Input gap sums by Q,R then end,start heads.",
                    sharing="Training old-column substitution using observed coefficient differences. "
                            "STTC,HYP then six old blocks. RMS before/after substitution on held rows.",
                    deletion="AL minus deletion with fixed AL slopes or stored refit. Removed Q (ALr), "
                             "R (ALq), both (ALoff). Lists count AL repairs and new errors on half-pairs.",
                    by_cd="Both endpoints have CD. Bits: positive MI, positive STTC, negative STTC. "
                          "Counts in the same AL-minus-deletion orientation.",
                    HYP_no_STTC="Both endpoints lack STTC. Suffix restricts positives by MI then CD."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("al_margins", audit())
