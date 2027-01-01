"""Grouped-fit AI score audit. Only read the verified, previously fitted outer heads."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import ai_margins_wave as wave, bend, bend_cases as cases, bend_fit as fit, nested, observe
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import TERMS, GROUPS, _masks, _qr
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


CONTROLS = ("AIsame", "AIsym", "AIshift")
DELETED = ("AIr", "AIq", "AIoff")
SYM = ("AIsym", "AIsame")


def _parts(t, f, z, h, block, name, w):
    cols = fit.solver.LAYOUT["AIoff" if name == "AC" else name]
    if (w.shape != (4310+len(cols), 2) or block.shape != (len(t), len(cols))
            or not np.isfinite(w).all() or w[2711:3671].any()):
        raise ValueError("Bad AI layout or open MI-only block")
    old = np.stack((t @ w[:1895], f @ w[1895:2303], z @ w[2303:2711],
                    h[:, :351] @ w[-639:-288], h[:, 351:495] @ w[-288:-144],
                    h[:, 495:] @ w[-144:]), axis=2)
    return np.concatenate((old, _qr(block, w[3671:-639], cols)), axis=2)


def _project(delta, slopes, names, ids, valid):
    """Record, output, Q/R, head. With beat terms, insert step before head."""
    shape = delta.shape
    flat = delta.reshape(-1, 336)
    raw = np.stack([_qr(flat, slopes[k], fit.solver.LAYOUT["AI"]) for k in names], axis=-1)
    raw = raw.reshape(shape[0], -1, 2, 2, 2).transpose(0, 2, 3, 1, 4)
    x = raw[valid]-raw[ids].mean(0)
    return x if delta.ndim == 3 else x[:, :, :, 0]


def _replay(i, y, fold, h, blocks, support, locks, pieces):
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
    parts, slopes = {}, {}
    for name, (coef, bias) in heads.items():
        w, b = coef[j], bias[j]
        np.testing.assert_array_equal(scores[cases.MODELS.index(name)], stored[i][name][j])
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=w, bias=b).items():
                np.testing.assert_array_equal(data[key], value)
        values = _parts(t, f, z, h, blocks.get(name, blocks["AIoff"]), name, w[:, [2, 4]])
        parts[name] = values[valid]-values[ids].mean(0)
        slopes[name] = w[3671:-639][:, [2, 4]]
        rebuilt = values.sum(2)+b[[2, 4]]
        for key, err in (("raw", rebuilt[valid]-raw[name]), ("train", rebuilt[ids].mean(0)-mean),
                         ("centered", parts[name].sum(2)+mean-raw[name])):
            errors[key] = max(float(abs(err).max()), errors[key])
    crossed = {k: _project(blocks["AI"]-blocks[k], slopes, ("AI", k), ids, valid) for k in CONTROLS}
    steps = _project(pieces, slopes, SYM, ids, valid)
    direct = _project(blocks["AIsym"]-blocks["AIsame"], slopes, SYM, ids, valid)
    errors["steps"] = float(abs(steps.sum(3)-direct).max())
    if not all(x < ATOL for x in errors.values()):
        raise ValueError(f"AI reconstruction failed {errors}")
    return scores, prob, raw, parts, crossed, steps, dict(
        outer=i, n=int(valid.sum()), missing_ac=int(missing[valid].sum()),
        missing_i=int((~support[valid]).sum()), missing_both=int((missing & ~support & valid).sum()),
        errors=errors, step_rms=np.sqrt(np.mean(steps**2, axis=0)).tolist())


def _swap(y, start, end, change):
    """Switch Q, R and both. First fix the ending head, then the starting head."""
    out = []
    for a, b in (change[:, 0].T, change[:, 1].T, change.sum(1).T):
        out.append([_hits(y, end)-_hits(y, end-a), _hits(y, start+b)-_hits(y, start)])
    return out


def _deletions(y, raw, full):
    q, r = full[:, 6:].T
    out = {}
    for ref, piece in zip(DELETED, (q, r, q+r), strict=True):
        fixed = raw["AI"]-piece
        scores = np.column_stack((raw["AI"], fixed, raw[ref], raw["AC"]))
        _, _, _, bad = _layers(y, scores)
        f, a = bad[:, 1] != bad[:, 0], bad[:, 2] != bad[:, 0]
        row = {}
        for k, mask in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            row[k] = [int(np.sum(mask & (bad[:, 0] == err)))/2 for err in (False, True)]
        for k, value in (("fixed", fixed), ("refit", raw[ref])):
            net = _hits(y, raw["AI"])-_hits(y, value)
            total = np.add(row["both"], row[k+"_only"])
            if total[0]-total[1] != net:
                raise ValueError("AI deletion counts do not close")
            row[k] = net
        out[ref] = row
    return out


def _common(y, raw, parts, steps):
    """Follow AIsame to AIsym on half-pairs also flipped by both AI and AIshift."""
    names = ("AIsame", "AIsym", "AI", "AIshift")
    scores = np.column_stack([raw[k] for k in names])
    p, n, _, bad = _layers(y, scores)
    keep = (bad[:, 1:] != bad[:, :1]).all(1)
    p, n, bad = p[keep], n[keep], bad[keep]
    sym, same = SYM
    delta = parts[sym]-parts[same]
    d = delta[p]-delta[n]
    code = (steps[p]-steps[n]).mean(-1)
    old = d[:, :6].sum(1)
    new = d[:, 6:].sum(1)
    slope = d[:, 6:]-code.sum(2)
    gaps = scores[p]-scores[n]
    np.testing.assert_allclose(gaps[:, 0]+old+new, gaps[:, 1], atol=ATOL, rtol=0)
    values = np.column_stack((gaps[:, 0], d[:, :6], code.reshape(len(p), 8), slope, gaps[:, 1]))
    out = {}
    for key, loss in (("repair", False), ("new", True)):
        m = bad[:, 1] == loss
        out[key] = dict(n=int(m.sum())/2, opposite=int(np.sum(m & (old*new < 0)))/2,
                        sums=(values[m].sum(0)/2).tolist())
    return out


def _panel(y, raw, parts, crossed, steps):
    end = raw["AI"]
    vs = {}
    for ref in (*CONTROLS, *DELETED, "AC"):
        delta = parts["AI"]-parts[ref]
        vs[ref] = row = _effects(y, raw[ref], end, delta)
        if ref in CONTROLS:
            row["fixed_input"] = _swap(y, raw[ref], end, crossed[ref])
    sym, same = SYM
    delta = parts[sym]-parts[same]
    start, stop = raw[same], raw[sym]
    code = steps.mean(-1)
    slope = (delta[:, 6:]-code.sum(2)).sum(1)
    split = np.column_stack((delta[:, :6].sum(1), code.sum(1), slope))
    row = _effects(y, start, stop, delta)
    row["split"] = _effects(y, start, stop, split)["contributions"]
    row["fixed_input"] = _swap(y, start, stop, steps.sum(2))
    # Starting from W in both heads, substitute the four terms in physical order.
    row["path"] = []
    for j in range(1, 5):
        diff = steps[:, :, :j].sum(2)
        remaining = steps[:, :, j:, 0].sum((1, 2))
        row["path"].append(_swap(y, start, stop-remaining, diff)[-1])
    return dict(positive=int(y.sum()), negative=int((~y).sum()), pairs=int(y.sum()*(~y).sum()),
                vs=vs, sym=row, common=_common(y, raw, parts, steps), deletion=_deletions(y, raw, parts["AI"]))


def finish(locks, y, fold, h, blocks, support, pieces, diag):
    if any(tuple(row["chosen"]) != CELL for k in ("AC", *fit.NAMES) for row in locks[k]):
        raise ValueError("Unexpected AI grid selection")
    public = _read("bend_cases")
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, raw, parts, crossed, steps, check = _replay(i, y, fold, h, blocks, support, locks, pieces)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        for k, cell in cases._strata(labels, scores).items():
            row = public["hyp_no_sttc_by_positive"][k]["folds"][i]
            if any(row[field] != value for field, value in cell.items()):
                raise ValueError("AI positive stratum drift")
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AI public joint bitmap drift")
            j = ("STTC", "HYP").index(target)
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, crossed)]
            groups[group].append(_panel(truth, *views, steps[use, j]))
        print("AI", i, [g[-1]["sym"]["net"] for g in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), waveform=diag, checks=checks,
                groups=groups, definitions=dict(
                    vs="AI minus reference. Net repairs and insertion-order averages of centered terms in pairs.",
                    sym="AIsym minus AIsame. Split groups old scores, the four waveform steps in order, "
                        "and Q/R slope change. Input uses average slopes, slope gets remainder.",
                    path="Cumulative Q+R input swaps at step, gain, median and B under AIsym then AIsame.",
                    fixed_input="Q, R, both swaps. First fix the end head then the start head.",
                    common="AIsame half-pairs flipped by AI, AIsym and AIshift. Sums of starting gap, six "
                           "old changes, Q steps, R steps, Q and R slope changes, and final AIsym gap. "
                           "Opposite counts opposing old and Q+R gap changes.",
                    step_rms="Held-out changes centered on training rows. STTC/HYP, Q/R, step, AIsym/AIsame.",
                    changed="Count coordinates with changed median donor weights, Q then R.",
                    deletion="AI vs AIr, AIq, AIoff. Fixed subtracts centered scores, refit reads actual heads. "
                             "Both, fixed only and refit only give disjoint AI repairs and new errors.",
                    HYP_no_STTC="Both sides lack STTC. Suffix restricts positives only by MI and CD bits."))


def audit():
    locks = bend.locked()
    y, fold, h = fit._inputs()
    stats = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    support, blocks = fit.design._read(fold, codes=True, diagnostics=stats)
    if fit.design.CODES[2] != "AIsym":
        raise ValueError("Unexpected AIsym diagnostic slot")
    pieces, diag = wave.replay(fold, blocks, support, stats[:, 2])
    return finish(locks, y, fold, h, blocks, support, pieces, diag)


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ai_margins", audit())
