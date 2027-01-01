"""Account for AE ranking changes using only locked grouped-fit outer heads."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import nested, observe, orientation, orientation_cases as codec, orientation_fit as fit
from .ab_margins import _orders
from .c_cube import publish
from .energy_paths import _auc
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS


REFS = ("AC", "AEsort", "AEpool")
ARMS = ("AE", *REFS, "AEskew", "AEsym", "AEoff")
GROUPS = ("STTC", "STTC_MI", "HYP", "HYP_no_STTC")
TERMS = ("T", "F", "Z", "H", "r", "qr", "S", "A")
CELL = (10., 10.)
ATOL = 2e-10


def _parts(t, f, z, h, extra, name, w):
    """Two live outcomes in their original units. AC's MI-only columns are excluded."""
    if (name not in ARMS or w.shape != (4310 + extra.shape[1], 2)
            or w[2711:3671].any() or extra.shape[1] != fit.design.width("AEoff" if name == "AC" else name)):
        raise ValueError("Invalid STTC/HYP head or open MI-only block")
    a = w[3671:-639]
    cut = 0 if name == "AEskew" else min(792, len(a))
    return np.stack((t @ w[:1895], f @ w[1895:2303], z @ w[2303:2711],
                     h[:, :351] @ w[-639:-288], h[:, 351:495] @ w[-288:-144],
                     h[:, 495:] @ w[-144:], extra[:, :cut] @ a[:cut], extra[:, cut:] @ a[cut:]), axis=-1)


def _replay(i, y, fold, h, blocks, support):
    held = (i,)
    train = observe.training_indices(fold, held)
    valid = fold == i
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, ac, prior, stamp = fit._reference(held, fold, old, missing)
    heads, stored = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    heads["AC"], stored[i]["AC"] = ac, prior[i]
    grid = fit.GRID.index(CELL)
    raw, parts = [], []
    errors = dict(scores=0., centered=0., mean=0.)
    for k in ARMS:
        coef, bias = (a[grid] for a in heads[k])
        scores = stored[i][k][grid]
        with np.load(nested.OOF / k / f"{i}.npz", allow_pickle=False) as saved:
            for key, value in dict(best=grid, coef=coef, bias=bias, scores=scores).items():
                np.testing.assert_array_equal(saved[key], value)
        for c in (0, 1, 3):
            closed, ref = scores[:, c], prior[i][grid, :, c]
            np.testing.assert_allclose(closed, ref, rtol=0, atol=ATOL)
            np.testing.assert_array_equal(np.unique(closed, return_inverse=True)[1],
                                          np.unique(ref, return_inverse=True)[1])
        x = _parts(t, f, z, h, blocks.get(k, blocks["AEoff"]), k, coef[:, [2, 4]])
        recomputed = x.sum(-1) + bias[[2, 4]]
        raw.append(scores[:, [2, 4]])
        parts.append(x[valid] - x[train].mean(0))
        errors["scores"] = max(errors["scores"], float(abs(raw[-1] - recomputed[valid]).max()))
        errors["mean"] = max(errors["mean"], float(abs(recomputed[train].mean(0) -
                                                       y[train][:, [2, 4]].mean(0)).max()))
    raw, parts = np.stack(raw, axis=1), np.stack(parts, axis=1)
    errors["centered"] = float(abs(parts.sum(-1) + y[train][:, [2, 4]].mean(0) - raw).max())
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) >= ATOL:
        raise ValueError("AE block sum or centering changed")
    return raw, parts, dict(outer=i, n=len(raw), missing_i=int((~support[valid]).sum()),
                            missing_ac=int(missing[valid].sum()), errors=errors)


def _delete_one(truth, scores):
    """Every record is removed from both comparator arms. Recompute each denominator."""
    p, n = int(truth.sum()), int((~truth).sum())
    if min(p, n) < 2 or truth.dtype != bool or scores.shape != (p+n, 2) or not np.isfinite(scores).all():
        raise ValueError("Cannot delete a record from this comparison")
    count = np.empty((len(truth), 2), dtype=np.int64)
    for j, v in enumerate(scores.T):
        for keep, sign in ((truth, 1), (~truth, -1)):
            other = np.sort(sign * v[~keep])
            values = sign * v[keep]
            count[keep, j] = np.searchsorted(other, values, "left") + np.searchsorted(other, values, "right")
    net = (count[:, 0] - count[:, 1])/2
    total = net[truth].sum()
    if total != net[~truth].sum():
        raise ValueError("Opposite endpoint totals differ")
    return (total - net)/(p*n - np.where(truth, n, p))


def _stability(labels, raw, j):
    """Closed outputs have identical ranks across arms on the same records."""
    both = [_delete_one(labels[:, c], raw[:, [0, j], k]) for k, c in enumerate((2, 4))]
    macro = sum(both)/5
    return dict(positive=int((macro > 0).sum()), negative=int((macro < 0).sum()),
                tied=int((macro == 0).sum()), low=float(macro.min()), high=float(macro.max()))


def _effects(truth, start, end, change):
    """Use the two observed endpoints and compare two ways to group the same terms."""
    pairs = int(truth.sum() * (~truth).sum())
    joined = np.column_stack((change[:, :6].sum(1), change[:, 6:]))
    net = round(2*pairs*(_auc(truth, end) - _auc(truth, start)))/2
    out = dict(net=net)
    for key, x in (("eight", change), ("three", joined)):
        values = _orders(truth, start, end, x) * pairs
        np.testing.assert_allclose(values.sum(), net, atol=1e-7, rtol=0)
        out[key] = values.round(8).tolist()
    return out


def _deletions(truth, raw, parts):
    pairs = int(truth.sum() * (~truth).sum())
    s, a = parts[:, 0, -2:].T

    def hits(x):
        return round(2*pairs*_auc(truth, x))/2

    full = hits(raw[:, 0])
    return dict(fixed=[full - hits(raw[:, 0]-term) for term in (s, a, s+a)],
                refit=[full - hits(raw[:, j]) for j in (4, 5, 6)])


def _layers(truth, scores):
    """Only keep pairs where the four rankings disagree on at least one half-layer."""
    if (truth.dtype != bool or truth.ndim != 1 or scores.shape != (len(truth), 4)
            or not 0 < truth.sum() < len(truth) or not np.isfinite(scores).all()):
        raise ValueError("Invalid AE comparison")
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    rows = []
    for start, cost in _loss_blocks(truth, scores.T):
        a, b = np.nonzero((cost[1:] != cost[0]).any(0))
        rows.append(np.column_stack((p[start+a], n[b])))
    left, right = np.concatenate(rows).T
    gaps = scores[left] - scores[right]
    wrong = np.stack((gaps < 0, gaps <= 0))
    layer, j = np.nonzero((wrong[:, :, 1:] != wrong[:, :, :1]).any(2))
    return left[j], right[j], layer, wrong[layer, j]


def _cohort(start, delta, end, layer, left, right, mask):
    if not mask.any():
        return dict(n=0)
    before, x, after = start[mask], delta[mask], end[mask]
    np.testing.assert_allclose(before + x.sum(1), after, atol=ATOL, rtol=0)
    old, new = x[:, :6].sum(1), x[:, 6:].sum(1)
    denom = abs(old).sum()+abs(new).sum()

    def wrong(gap):
        return (gap < 0) | ((gap == 0) & (layer[mask] == 1))

    return dict(n=len(before)/2, pos=len(np.unique(left[mask])), neg=len(np.unique(right[mask])),
                gaps=np.column_stack((before, x, after)).mean(0).round(10).tolist(),
                opposite_old=float(np.mean(old*new < 0)), opposite_sa=float(np.mean(x[:, 6]*x[:, 7] < 0)),
                cancel=float(1-abs(old+new).sum()/denom) if denom else None,
                new_only=int((wrong(before+new) == wrong(after)).sum())/2)


def _panel(truth, raw, parts, expected):
    if (raw.shape != (len(truth), len(ARMS)) or parts.shape != (*raw.shape, len(TERMS))
            or not np.isfinite(parts).all() or not np.isfinite(raw).all()):
        raise ValueError("Invalid AE layout")
    count = int(truth.sum() * (~truth).sum())
    if not count or count != expected["pairs"]:
        raise ValueError("Changed AE pair denominator")
    left, right, layer, wrong = _layers(truth, raw[:, :4])
    gap = raw[left, :4] - raw[right, :4]
    common = (wrong[:, [0, 2, 3]] != wrong[:, 1:2]).all(1)
    only = (wrong[:, 1:] != wrong[:, :1]).all(1)
    refs = {}
    for j, ref in enumerate(REFS, 1):
        delta = parts[:, 0] - parts[:, j]
        row = _effects(truth, raw[:, j], raw[:, 0], delta)
        diff = delta[left] - delta[right]
        for state, loss in (("fixed", False), ("introduced", True)):
            mask = (wrong[:, 0] == loss) & (wrong[:, 0] != wrong[:, j])
            row[state] = _cohort(gap[:, j], diff, gap[:, 0], layer, left, right, mask)
            if j == 1:
                for key, select in (("common", common), ("only", only)):
                    row[key+"_"+state] = _cohort(gap[:, j], diff, gap[:, 0], layer, left, right, mask & select)
        ref_counts = expected["arms"]["AE"]["vs"][ref] if j == 1 else expected["arms"][ref]["vs"]["AE"]
        names = ("fixed", "introduced") if j == 1 else ("introduced", "fixed")
        if (any(row[k]["n"] != ref_counts[q] for k, q in zip(("fixed", "introduced"), names, strict=True))
                or row["net"] != row["fixed"]["n"] - row["introduced"]["n"]):
            raise ValueError("AE changes disagree with locked pairs")
        refs[ref] = row
    deletion = _deletions(truth, raw, parts)
    if deletion["refit"] != [expected["arms"][k]["loss"] - expected["arms"]["AE"]["loss"]
                             for k in ARMS[4:]]:
        raise ValueError("Refitted deletions disagree with locked pairs")
    return dict(pairs=count, deletion=deletion, vs=refs)


def audit():
    locks = orientation.locked()
    if any(tuple(row["chosen"]) != CELL for k in ARMS for row in locks[k]):
        raise ValueError("Unexpected AE grid")
    cases = _read("orientation_cases")["groups"]
    y, fold, h = fit._inputs()
    blocks, support = fit.design.load((0,), fold), fit.design.support(fold)
    rows, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        raw, parts, check = _replay(i, y, fold, h, blocks, support)
        labels = y[fold == i].astype(bool)
        check["macro_delete_one"] = {ref: _stability(labels, raw, j) for j, ref in enumerate(REFS, 1)}
        rows.append(check)
        masks = codec._masks(labels)
        for key in GROUPS:
            target, keep = masks[key]
            k = ("STTC", "HYP").index(target)
            truth = labels[keep, codec.CLASSES.index(target)]
            result = _panel(truth, raw[keep, :, k], parts[keep, :, k], cases[key]["folds"][i])
            groups[key].append(result)
            print(i, key, result["deletion"], result["vs"]["AC"]["three"], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), arms=list(ARMS), terms=list(TERMS),
                checks=rows, groups=groups, definitions=dict(
                    vs="AE minus each reference. Net repairs and order averages in within-fold pairs. "
                       "Eight uses terms, three uses old, S, A. Positive favors AE.",
                    deletion="AE minus omitting S, A, both in order. Fixed subtracts the centered "
                             "AE term. Refit uses the previously fitted AEskew, AEsym and AEoff.",
                    gaps="Mean positive minus negative gap of reference, eight term changes, AE. "
                         "Common and only refer to flips vs AC by AE, AEsort and AEpool or only AE. "
                         "Half layers are aligned across all arms. Endpoint counts overlap.",
                    cancel="One minus sum |old+new| / sum (|old|+|new|) over the selected half-pairs. "
                           "New_only counts flips reproduced changing S and A alone from the reference.",
                    macro_delete_one="Delete the same held-out record from all arms and both outcomes. "
                                     "Keep heads fixed, recompute this fold's two denominators and divide "
                                     "the sum of their AUROC changes by five. No training or reselection."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ae_margins", audit())
