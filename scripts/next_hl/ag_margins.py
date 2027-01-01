"""Account for AG margins on grouped fit with the released heads and observed deletions."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import nested, observe, transfer, transfer_cases as cases, transfer_fit as fit
from .ab_margins import _orders
from .ae_margins import _layers
from .af_margins import _hits
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


TERMS = ("T", "F", "Z", "H", "r", "qr", "Q_mean", "Q_scatter", "R_mean", "R_scatter")
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_CD", "HYP_no_STTC",
          "HYP_no_STTC_pos_MI_CD", "HYP_no_STTC_pos_noMI_CD")
DELETED = ("AGr", "AGq", "AGoff")  # Removed Q, R, both.
CONTROLS = ("AGiso", "AGrank", "AGturn")
CELL = (10., 10.)
ATOL = 2e-10


def _parts(t, f, z, h, block, arm, w, moments):
    """Return original-unit scores. Alternate allocations only apply to the full AG head."""
    cols = fit.solver.LAYOUT["AGoff" if arm == "AC" else arm]
    if (w.shape != (4310+len(cols), 2) or block.shape != (len(t), len(cols))
            or not np.isfinite(w).all() or w[2711:3671].any()):
        raise ValueError("Bad AG layout or open MI-only block")
    old = np.stack((t @ w[:1895], f @ w[1895:2303], z @ w[2303:2711],
                    h[:, :351] @ w[-639:-288], h[:, 351:495] @ w[-288:-144],
                    h[:, 495:] @ w[-144:]), axis=2)
    coef = np.zeros((336, 2))
    coef[cols] = w[3671:-639]

    def project(a):
        return np.stack((a[:, :192] @ coef[:192], a[:, 192:] @ coef[192:]), axis=2)

    if arm in CONTROLS:
        # These heads have different codes. Never interpret their Q/R as mean or scatter.
        return np.concatenate((old, project(block)), axis=2), {}
    mean, scatter = project(moments["mean"]), project(moments["scatter"])
    full = np.stack((mean, scatter), axis=-1).reshape(len(t), 2, 4)
    np.testing.assert_allclose(full.sum(2), block @ coef[cols], atol=ATOL, rtol=0)
    extra = {}
    if arm == "AG":
        extra = dict(residual=project(moments["residual"]), pivot=project(moments["pivot_mean"]))
    return np.concatenate((old, full), axis=2), extra


def _replay(i, y, fold, h, blocks, support, locks, moments):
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
    centered, auxiliary, crossed = {}, {}, {}
    for name, (coef, bias) in heads.items():
        w, b = coef[j], bias[j]
        np.testing.assert_array_equal(scores[cases.MODELS.index(name)], stored[i][name][j])
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=w, bias=b).items():
                np.testing.assert_array_equal(data[key], value)
        values, other = _parts(t, f, z, h, blocks.get(name, blocks["AGoff"]), name, w[:, [2, 4]], moments)
        centered[name] = values[valid] - values[ids].mean(0)
        for key, a in other.items():
            auxiliary[key] = a[valid] - a[ids].mean(0)
        rebuilt = values.sum(2) + b[[2, 4]]
        for key, err in (("raw", rebuilt[valid]-raw[name]), ("train", rebuilt[ids].mean(0)-mean),
                         ("centered", centered[name].sum(2)+mean-raw[name])):
            if not np.isfinite(err).all() or abs(err).max() >= ATOL:
                raise ValueError("AG score reconstruction failed")
            errors[key] = max(errors[key], float(abs(err).max()))
    for ref in CONTROLS:
        delta = blocks["AG"][valid] - blocks[ref][valid]
        crossed[ref] = np.stack([delta @ heads[k][0][j, 3671:-639][:, [2, 4]]
                                 for k in ("AG", ref)], axis=-1)
    return scores, prob, raw, centered, auxiliary, crossed, dict(
        outer=i, n=int(valid.sum()), missing_ac=int(missing[valid].sum()),
        missing_i=int((~support[valid]).sum()), errors=errors)


def _effects(truth, start, end, delta):
    n = int(truth.sum() * (~truth).sum())
    changes = _orders(truth, start, end, delta)*n
    net = _hits(truth, end) - _hits(truth, start)
    np.testing.assert_allclose(changes.sum(), net, atol=1e-7, rtol=0)
    return dict(net=net, contributions=changes.round(8).tolist())


def _allocations(delta, other):
    """Same total AG scores, vary only the ownership of nonadditivity within each block."""
    combined = delta[:, 6:].reshape(-1, 2, 2)
    total = combined.sum(2)
    avg = combined[:, :, 0]
    half = other["residual"]/2
    for key, mean in (("symmetric", avg), ("mean_first", avg-half),
                      ("scatter_first", avg+half), ("pivot", other["pivot"])):
        split = np.stack((mean, total-mean), axis=-1).reshape(len(total), 4)
        yield key, np.column_stack((delta[:, :6].sum(1), split))


def _deletions(truth, raw, full):
    """Compare fixed and refitted deletions on the very same half-pairs."""
    q, r = full[:, 6:8].sum(1), full[:, 8:10].sum(1)
    out = {}
    for ref, piece in zip(DELETED, (q, r, q+r), strict=True):
        fixed = raw["AG"]-piece
        scores = np.column_stack((raw["AG"], fixed, raw[ref], raw["AC"]))
        _, _, _, bad = _layers(truth, scores)
        f, a = bad[:, 1] != bad[:, 0], bad[:, 2] != bad[:, 0]
        row = {}
        for k, mask in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            row[k] = [int(np.sum(mask & (bad[:, 0] == err)))/2 for err in (False, True)]
        for k, value in (("fixed", fixed), ("refit", raw[ref])):
            net = _hits(truth, raw["AG"])-_hits(truth, value)
            total = np.add(row["both"], row[k+"_only"])
            if total[0]-total[1] != net:
                raise ValueError("Deletion pair counts do not close")
            row[k] = net
        out[ref] = row
    return out


def _flips(truth, raw, parts):
    """AC→AG flips classified by whether only-Q and only-R heads also flip."""
    scores = np.column_stack([raw[k] for k in ("AC", "AG", "AGq", "AGr")])
    p, n, layer, bad = _layers(truth, scores)
    flip = bad[:, 0] != bad[:, 1]
    p, n, layer, bad = (x[flip] for x in (p, n, layer, bad))
    start, end = (scores[p, :2]-scores[n, :2]).T
    diff = parts["AG"] - parts["AC"]
    changes = diff[p] - diff[n]
    np.testing.assert_allclose(start+changes.sum(1), end, rtol=0, atol=ATOL)
    old, new = changes[:, :6].sum(1), changes[:, 6:].sum(1)
    alone = start+new
    replayed = ((alone < 0) | ((alone == 0) & (layer == 1))) == bad[:, 1]
    q, r = (bad[:, 2:] != bad[:, :1]).T
    rows = {}
    for slot, both in (("neither", ~q & ~r), ("q_only", q & ~r), ("r_only", ~q & r), ("both", q & r)):
        for direction, loss in (("repair", False), ("new", True)):
            mask = both & (bad[:, 1] == loss)
            key = slot+"_"+direction
            if not mask.any():
                rows[key] = dict(n=0)
                continue
            a, b = old[mask], new[mask]
            denom = abs(a).sum()+abs(b).sum()
            rows[key] = dict(n=int(mask.sum())/2, pos=len(np.unique(p[mask])), neg=len(np.unique(n[mask])),
                             gap=np.column_stack((start, changes, end))[mask].mean(0).round(10).tolist(),
                             opposite=int((a*b < 0).sum())/2, new_only=int(replayed[mask].sum())/2,
                             cancel=float(1-abs(a+b).sum()/denom) if denom else None)
    return rows


def _panel(truth, raw, parts, auxiliary, crossed):
    end = raw["AG"]
    by_ref = {}
    for ref in ("AC", *DELETED):
        by_ref[ref] = _effects(truth, raw[ref], end, parts["AG"]-parts[ref])
    delta = parts["AG"]-parts["AC"]
    sensitivity = {k: _effects(truth, raw["AC"], end, v)["contributions"]
                   for k, v in _allocations(delta, auxiliary)}
    ag = parts["AG"]
    merged = np.column_stack((ag[:, :6], ag[:, 6:8].sum(1), ag[:, 8:].sum(1)))
    for ref in CONTROLS:
        by_ref[ref] = _effects(truth, raw[ref], end, merged-parts[ref])
        x, y = crossed[ref].T
        by_ref[ref]["fixed_input"] = [_hits(truth, end)-_hits(truth, end-x),
                                      _hits(truth, raw[ref]+y)-_hits(truth, raw[ref])]
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()), pairs=int(truth.sum()*(~truth).sum()),
                vs=by_ref, sensitivity=sensitivity, deletion=_deletions(truth, raw, ag),
                flips=_flips(truth, raw, parts))


def audit():
    from .ag_moments import load_parts

    locks = transfer.locked()
    if any(tuple(row["chosen"]) != CELL for k in ("AC", *fit.NAMES) for row in locks[k]):
        raise ValueError("Unexpected AG grid selection")
    public = _read("transfer_cases")["groups"]
    y, fold, h = fit._inputs()
    blocks, support = fit.design.load((0,), fold), fit.design.support(fold)
    moments = load_parts(fold)
    for key in ("mean", "scatter", "residual", "pivot_mean"):
        a = moments[key]
        if a.shape != blocks["AG"].shape or not np.isfinite(a).all() or a[~support].any():
            raise ValueError("Changed AG moment support")
    gap = float(abs(moments["mean"]+moments["scatter"]-blocks["AG"]).max())
    if not gap < ATOL:
        raise ValueError("Moment allocation does not recover AG")
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, *values, check = _replay(i, y, fold, h, blocks, support, locks, moments)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = cases._masks(labels)
        _, mi, sttc, cd, hyp = labels.T
        masks["HYP_no_STTC_pos_MI_CD"] = ("HYP", ~sttc & (~hyp | (mi & cd)))
        masks["HYP_no_STTC_pos_noMI_CD"] = ("HYP", ~sttc & (~hyp | (~mi & cd)))
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            truth = labels[use, c]
            if group in public and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public[group]["patterns"][i]):
                raise ValueError("AG public joint bitmap drift")
            j = ("STTC", "HYP").index(target)
            views = [{k: a[use, j] for k, a in view.items()} for view in values]
            groups[group].append(_panel(truth, *views))
        print("AG", i, [g[-1]["vs"]["AC"]["net"] for g in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), checks=checks,
                max_code_error=gap, groups=groups, definitions=dict(
                    vs="AG minus named reference in held-out within-fold pairs. Exact order averages "
                       "over terms. For iso, rank and turn the last four terms collapse to Q and R.",
                    fixed_input="AG codes minus control codes, first holding AG slopes fixed, then "
                                "holding the control slopes fixed. Separate heads give net.",
                    sensitivity="AG vs AC, old terms grouped as one then Q mean/scatter and R mean/scatter. "
                                "Split the median residual equally, entirely to scatter, entirely to mean, "
                                "or use the central beat(s) selected on the full projection.",
                    deletion="AG vs deleting Q (AGr), R (AGq), both (AGoff). Fixed subtracts centered "
                             "scores. Refit uses released heads. Each disjoint cell gives repairs, new "
                             "errors for AG with counts in aligned half-pair layers.",
                    flips="AC to AG transitions split by whether AGq and AGr follow AG. Gap is the mean "
                          "positive-minus-negative margin from AC through term changes to AG. Opposite "
                          "counts opposing old and new sums. New_only counts flips recovered by adding "
                          "AG Q and R alone to AC. Cancel is one minus sum |old+new| / sum (|old|+|new|).",
                    HYP_no_STTC_pos="Both endpoints lack STTC. Only positives require CD and the named MI state."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ag_margins", audit())
