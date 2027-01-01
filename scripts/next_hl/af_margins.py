"""Separate the AF time axes, coefficient changes and observed refits on grouped fit."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import alignment, alignment_fit as fit, alignment_overlap as joint, nested, observe, orientation
from .ab_margins import _orders
from .ae_margins import _layers
from .alignment_cases import CLASSES, _masks
from .c_cube import publish
from .constraint_pairs import _load
from .energy_paths import _auc
from .order_ledger import _read
from .split import FOLDS


GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC")
REFS = ("AC", "AFqrank", "AFrrank")
TERMS = ("T", "F", "Z", "H", "r", "qr", "D_mean", "D_QRS", "D_rep", "D_joint", "W_mean", "W_QRS")
CELL = (10., 10.)
ATOL = 2e-10


def _phase(w):
    """Project the weights. Self-adjoint projections give the same scores on projected codes."""
    if w.shape != (1248, 2) or not np.isfinite(w).all():
        raise ValueError("Expected finite AF coefficients for STTC and HYP")
    d = w[:192].reshape(16, 12, 2)
    m = d.mean((0, 1), keepdims=True)
    q, r = d.mean(1, keepdims=True)-m, d.mean(0, keepdims=True)-m
    a = w[192:].reshape(16, 66, 2)
    v = a.mean(0, keepdims=True)
    out = np.zeros((1248, 2, 6))
    out[:192, :, :4] = np.stack(np.broadcast_arrays(m, q, r, d-m-q-r), axis=-1).reshape(192, 2, 4)
    out[192:, :, 4:] = np.stack(np.broadcast_arrays(v, a-v), axis=-1).reshape(1056, 2, 2)
    return out


def _parts(t, f, z, h, x, name, w):
    layout = fit.solver.LAYOUT["AFoff" if name == "AC" else name]
    if (w.shape != (4310 + len(layout), 2) or x.shape != (len(t), len(layout))
            or w[2711:3671].any() or not np.isfinite(w).all()):
        raise ValueError("Invalid AF layout or open MI-only columns")
    old = np.stack((t @ w[:1895], f @ w[1895:2303], z @ w[2303:2711],
                    h[:, :351] @ w[-639:-288], h[:, 351:495] @ w[-288:-144],
                    h[:, 495:] @ w[-144:]), axis=-1)
    coef = np.zeros((1248, 2))
    coef[layout] = w[3671:-639]
    phase = (x @ _phase(coef)[layout].reshape(len(layout), 12)).reshape(len(x), 2, 6)
    np.testing.assert_allclose(phase.sum(2), x @ coef[layout], rtol=0, atol=ATOL)
    return np.concatenate((old, phase), axis=2)


def _replay(i, y, fold, h, blocks, support, locks):
    held, valid = (i,), fold == i
    ids = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(ids, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, ac, prior, stamp = fit._reference(held, fold, old, missing)
    heads, stored = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    heads["AC"], stored[i]["AC"] = ac, prior[i]
    names = (*joint.ARMS, "AFoff")
    saved = _load(names, i, y[valid].shape, locks)[0]
    raw = dict(zip(names, saved[:, :, [2, 4]], strict=True))
    j = fit.GRID.index(CELL)
    mean = y[ids][:, [2, 4]].mean(0)
    parts, crossed = {}, {}
    errors = dict(scores=0., train=0., centered=0.)
    for name in heads:
        w, b = (a[j] for a in heads[name])
        scores = stored[i][name][j]
        np.testing.assert_array_equal(saved[names.index(name)], scores)
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=w, bias=b).items():
                np.testing.assert_array_equal(data[key], value)
        for c in (0, 1, 3):
            np.testing.assert_array_equal(np.unique(scores[:, c], return_inverse=True)[1],
                                          np.unique(prior[i][j, :, c], return_inverse=True)[1])
        x = blocks.get(name, blocks["AFoff"])
        values = _parts(t, f, z, h, x, name, w[:, [2, 4]])
        scores = values.sum(2) + b[[2, 4]]
        parts[name] = values[valid] - values[ids].mean(0)
        for key, err in (("scores", scores[valid]-raw[name]), ("train", scores[ids].mean(0)-mean),
                         ("centered", parts[name].sum(2)+mean-raw[name])):
            errors[key] = max(errors[key], float(abs(err).max()))
    if not max(errors.values()) < ATOL or not np.isfinite(list(errors.values())).all():
        raise ValueError("AF centered score reconstruction failed")
    for ref in REFS[1:]:
        delta = blocks["AF"][valid] - blocks[ref][valid]
        if ref == "AFrrank" and delta[:, 192:].any():
            raise ValueError("W changed under repolarization sorting")
        # Replace just the observed codes in the other head, keeping intercepts and slopes fixed.
        crossed[ref] = np.stack([delta @ heads[k][0][j, 3671:-639][:, [2, 4]]
                                 for k in ("AF", ref)], axis=-1)
    return raw, parts, crossed, dict(outer=i, n=int(valid.sum()), missing_ac=int(missing[valid].sum()),
                                     missing_i=int((~support[valid]).sum()), errors=errors)


def _hits(truth, scores):
    return round(2*int(truth.sum())*int((~truth).sum())*_auc(truth, scores))/2


def _deletions(truth, raw, af):
    full = _hits(truth, raw["AF"])
    d, w = af[:, 6:10].sum(1), af[:, 10:].sum(1)
    fixed = [full - _hits(truth, raw["AF"]-x) for x in (d, w, d+w)]
    refit = [full - _hits(truth, raw[k]) for k in ("AFwedge", "AFdot", "AFoff")]
    return dict(fixed=fixed, refit=refit)


def _effects(truth, start, end, delta, crossed=None):
    """Rank effects in pairs. Only the endpoints are fitted predictions."""
    n = int(truth.sum()*(~truth).sum())
    net = _hits(truth, end) - _hits(truth, start)
    three = np.column_stack((delta[:, :6].sum(1), delta[:, 6:10].sum(1), delta[:, 10:].sum(1)))
    out = dict(net=net)
    for name, terms in (("three", three), ("twelve", delta)):
        effects = _orders(truth, start, end, terms)*n
        np.testing.assert_allclose(effects.sum(), net, rtol=0, atol=1e-7)
        out[name] = effects.round(8).tolist()
    if crossed is not None:
        # Original code minus sorted, first with the AF slopes and then the control slopes.
        out["fixed_input"] = [_hits(truth, end) - _hits(truth, end-crossed[:, 0]),
                              _hits(truth, start+crossed[:, 1]) - _hits(truth, start)]
    return out


def _flips(truth, raw, parts):
    """AF vs AC with AE agreeing with AC, split by whether AFqrank flips too."""
    names = ("AC", "AE", "AF", "AFqrank")
    scores = np.column_stack([raw[k] for k in names])
    p, n, layer, bad = _layers(truth, scores)
    keep = (bad[:, 0] == bad[:, 1]) & (bad[:, 0] != bad[:, 2])
    p, n, layer, bad = (x[keep] for x in (p, n, layer, bad))
    gaps = scores[p]-scores[n]
    out = {}
    for ref in ("AC", "AFqrank"):
        before, end = gaps[:, names.index(ref)], gaps[:, 2]
        change = parts["AF"]-parts[ref]
        x = change[p]-change[n]
        np.testing.assert_allclose(before+x.sum(1), end, rtol=0, atol=ATOL)
        old, new = x[:, :6].sum(1), x[:, 6:].sum(1)
        alone = before + new
        same = ((alone < 0) | ((alone == 0) & (layer == 1))) == bad[:, 2]
        for status, loss in (("fixed", False), ("introduced", True)):
            for label, also in (("with_q", True), ("without_q", False)):
                if ref == "AFqrank" and also:
                    continue
                mask = (bad[:, 2] == loss) & ((bad[:, 2] == bad[:, 3]) == also)
                key = f"{label}_{status}_vs_{ref}"
                if not mask.any():
                    out[key] = dict(n=0)
                    continue
                a, b = old[mask], new[mask]
                denominator = abs(a).sum()+abs(b).sum()
                out[key] = dict(n=int(mask.sum())/2, pos=len(np.unique(p[mask])), neg=len(np.unique(n[mask])),
                                gaps=np.column_stack((before, x, end))[mask].mean(0).round(10).tolist(),
                                opposite=float(np.mean(a*b < 0)), new_only=int(same[mask].sum())/2,
                                cancel=float(1-abs(a+b).sum()/denominator) if denominator else None)
    return out


def _panel(truth, raw, parts, crossed, hist):
    scores = np.stack([raw[k] for k in joint.ARMS])
    if (truth.dtype != bool or not 0 < truth.sum() < len(truth)
            or joint._counts(truth, scores) != hist):
        raise ValueError("AF eight-arm ranking or support changed")
    results = {}
    for ref in REFS:
        delta = parts["AF"] - parts[ref]
        results[ref] = _effects(truth, raw[ref], raw["AF"], delta, crossed.get(ref))
    w_change = (parts["AF"][:, 10:]-parts["AFrrank"][:, 10:]).sum(1)
    return dict(pairs=int(truth.sum()*(~truth).sum()), vs=results, flips=_flips(truth, raw, parts),
                w_refit_rms=float(np.sqrt(np.mean(w_change**2))),
                deletion=_deletions(truth, raw, parts["AF"]))


def audit():
    locks = {**orientation.locked(), **alignment.locked()}
    if any(tuple(row["chosen"]) != CELL for k in (*joint.ARMS, "AFoff") for row in locks[k]):
        raise ValueError("Expected the same AF and reference grid")
    public = _read("alignment_overlap")
    joint.check_public(public)
    y, fold, h = fit._inputs()
    blocks, support = fit.design.load((0,), fold), fit.design.support(fold)
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        raw, parts, crossed, check = _replay(i, y, fold, h, blocks, support, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        for group in GROUPS:
            target, use = masks[group]
            c = ("STTC", "HYP").index(target)
            truth = labels[use, CLASSES.index(target)]
            views = [{k: v[use, c] for k, v in d.items()} for d in (raw, parts, crossed)]
            panel = _panel(truth, *views, public["groups"][group]["rank2"][i])
            groups[group].append(panel)
            print(i, group, panel["vs"]["AC"]["twelve"], panel["deletion"], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), checks=checks, groups=groups,
                definitions=dict(
                    vs="AF minus reference. Net and exact insertion-order averages in within-fold pairs. "
                       "Three groups old, D, W. Twelve follows terms. Endpoints are locked predictions.",
                    fixed_input="AF code minus sorted code, holding first AF and then sorted coefficients "
                                "fixed. Net instead uses the two separately fitted heads.",
                    deletion="AF minus omitting D, W, both. Fixed removes centered AF scores. Refit uses "
                             "the original AFwedge, AFdot, AFoff respectively.",
                    flips="AC and AE agree, AF flips. With_q means AFqrank also flips. Direction from AC. "
                          "Gaps are positive minus negative, reference then term changes then AF. Two "
                          "aligned half-loss layers per pair. Endpoints may repeat.",
                    opposite="Fraction with opposite old and new changes. Cancel is one minus sum "
                             "|old+new| / sum (|old|+|new|). New_only counts flips from changing only D,W "
                             "scores from the named reference, including their coefficient changes.",
                    w_refit_rms="Held-out RMS of the training-centered AF minus AFrrank W score. "
                                "W inputs are identical. Only coefficients differ."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("af_margins", audit())
