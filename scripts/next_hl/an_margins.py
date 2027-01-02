"""Replay AN grouped-fit margins and measured deletions. No extraction or fitting."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import nested, observe, scatter, transport, transport_cases as cases, transport_fit as fit, warp
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import _masks, _qr
from .ai_margins import _swap
from .aj_margins_projection import SLICES, TARGETS, _coordinates
from .ak_margins import _center, _sharing
from .am_margins import FULL, GROUPS, SIDES, TERMS, _factors, _flips
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


ARMS = ("AN", "ANturn", "ANflat")
DELETIONS = ("ANr", "ANq", "ANbase")  # Remove Q, R or both.
SWAPS = (("ANturn", "AN"), ("ANflat", "AN"))
COMPARISONS = (("AN", "ANbase"), ("ANq", "ANbase"), ("ANr", "ANbase"),
               ("ANr", "AN"), ("ANq", "AN"), *SWAPS)
BASE = (*SLICES, slice(3350, 3542), slice(3542, 3686))
HISTORY = ("ALsame", "AC", "AK", "AL")


def _error(x):
    value = float(np.max(abs(x)))
    if not value < ATOL:
        raise ValueError("AN margin identity failed")
    return value


def _geometry(blocks):
    """Check equal-length controls, vanished common voltage and unequal perturbations."""
    lengths, summary = [], {}
    for label, side in zip(("Q", "R"), SIDES, strict=True):
        a, turn, flat = (blocks[k][:, 336:][:, side] for k in ARMS)
        norm = np.linalg.norm(a, axis=1)
        lengths.append(norm)
        energy = float(norm @ norm)
        row = summary[label] = dict(energy=energy, supported=int((norm > 0).sum()))
        row["row_sum_error"] = max(_error(x.reshape(len(x), -1, 12).sum(2)) for x in (a, turn, flat))
        for name, x in zip(ARMS[1:], (turn, flat), strict=True):
            d = float(np.sum((a-x)**2))
            row[name] = dict(length_error=_error(np.linalg.norm(x, axis=1)-norm),
                             delta2=d, energy_cosine=1-d/(2*energy))
    return np.column_stack(lengths), summary


def _weights(name, w, scale):
    """Put all six heads in the same ten blocks, with exact zeros in the missing slots."""
    layout = fit.solver.LAYOUT[name]
    if (w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all()
            or not np.array_equal(layout[:336], FULL)):
        raise ValueError("Changed AN layout or nonzero MI-only coefficients")
    common = np.vstack((w[:2711], w[-639:]))
    if common[scale == 0].any():
        raise ValueError("Nonzero constant-column coefficient")
    beta = np.divide(common, scale[:, None], out=np.zeros_like(common), where=scale[:, None] > 0)
    added = np.zeros((336, 2))
    added[layout[336:]-336] = w[4007:-639]
    return np.vstack((beta, w[3671:4007])), added


def _replay(i, y, fold, h, support, blocks, lengths, locks):
    held, valid = (i,), fold == i
    train = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    prior = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    stamp = fit._reference(held, fold, prior, missing)[-1]
    heads, saved = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    scores, prob = _load(cases.MODELS, i, y[valid].shape, locks)
    old_mean = np.concatenate([v[train].mean(0) for v in (t, f, z, h, blocks["ANbase"])])
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    x = np.column_stack((x, _center(blocks["ANbase"], train)))
    means, factors = _factors(lengths, train)
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    raw, parts, beta, slopes, uniform = {}, {}, {}, {}, {}
    errors = dict(raw=0., centered=0., intercept=0., swap=0.)
    for name in (*ARMS, *DELETIONS):
        coef, bias = heads[name]
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=coef[j], bias=bias[j]).items():
                np.testing.assert_array_equal(data[key], value)
        actual = scores[cases.MODELS.index(name)]
        np.testing.assert_array_equal(saved[i][name][j], actual)
        raw[name] = actual[:, TARGETS]
        w = coef[j][:, TARGETS]
        beta[name], slopes[name] = _weights(name, w, scale)
        base = np.stack([x[:, s] @ beta[name][s] for s in BASE], axis=2)
        added = blocks[name if name in ARMS else "AN"][:, 336:]
        qr = _qr(added, slopes[name], FULL)
        parts[name] = np.concatenate((base, _center(qr, train)), axis=2)
        uniform[name] = _center(qr*factors[:, None], train)[valid]
        offset = old_mean @ np.vstack((w[:2711], w[-639:], w[3671:4007])) + bias[j, list(TARGETS)]
        errors["raw"] = max(errors["raw"], _error(base[valid].sum(2)+qr[valid].sum(2)+offset-raw[name]))
        errors["intercept"] = max(errors["intercept"], _error(offset+qr[train].mean(0).sum(1)-mean))
        errors["centered"] = max(errors["centered"], _error(parts[name][valid].sum(2)+mean-raw[name]))

    shared, swaps = {}, {}
    for end, start in COMPARISONS:
        delta = parts[end]-parts[start]
        b = beta[end]-beta[start]
        key = end+"-"+start
        shared[key] = _sharing(delta[:, :, :8], delta[:, :, 8:], train, valid, x, b)
        if end in ("ANq", "ANr") and start == "AN":
            # Treat the retained block as part of the old design. Only the removed
            # block then drives the change, including the refit of its counterpart.
            kept = int(end == "ANr")
            side = SIDES[kept]
            design = np.column_stack((x, _center(blocks["AN"][:, 336:][:, side], train)))
            weights = np.vstack((b, (slopes[end]-slopes[start])[side]))
            old = np.concatenate((delta[:, :, :8], delta[:, :, [8+kept]]), axis=2)
            shared[key]["with_kept"] = _sharing(old, delta[:, :, [9-kept]], train, valid, design, weights)
            del design
        if (end, start) in SWAPS:
            a, c = (blocks[k][:, 336:] for k in (end, start))
            change = np.stack([_qr(a-c, slopes[k], FULL) for k in (end, start)], axis=-1)
            direct = _center(change, train)[valid]
            constant = _center(change*factors[:, None, :, None], train)[valid]
            swaps[end, start] = np.stack((direct, constant), axis=-1)
            slope = _qr(.5*(a+c), slopes[end]-slopes[start], FULL)
            errors["swap"] = max(errors["swap"], _error(_center(slope, train)[valid]
                                 +direct.mean(-1)-delta[valid, :, 8:]),
                                 _error(_center(slope*factors[:, None], train)[valid]
                                 +constant.mean(-1)-uniform[end]+uniform[start]))
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), mean_length=means.tolist(), errors=errors, sharing=shared)
    return scores, prob, raw, {k: v[valid] for k, v in parts.items()}, swaps, uniform, check


def _overlap(truth, start, fixed, end, history=None):
    """Starting from AN, compare subtraction with an observed deletion on the same half-pairs."""
    p, n, layer, bad = _layers(truth, np.column_stack((start, fixed, end, start)))
    f, a = bad[:, 0] != bad[:, 1], bad[:, 0] != bad[:, 2]

    def counts(mask):
        out = {}
        for key, use in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            out[key] = [int(np.sum(mask & use & (bad[:, 0] == loss)))/2 for loss in (True, False)]
        for key in ("fixed", "refit"):
            gain, loss = np.add(out["both"], out[key+"_only"])
            out[key] = float(gain-loss)
        return out

    row = counts(f | a)
    for key, score in (("fixed", fixed), ("refit", end)):
        if row[key] != _hits(truth, score)-_hits(truth, start):
            raise ValueError("AN deletion mismatch")
    if history is not None:
        if history.shape != (len(truth), 4) or not np.isfinite(history).all():
            raise ValueError("Invalid historical scores")
        gap = history[p]-history[n]
        same, ac, ak, al = ((gap < 0) | ((gap == 0) & (layer[:, None] == 1))).T
        fresh = (same == ac) & (same == ak) & (al != same)
        row.update(historical=counts(fresh), outside=counts(~fresh))
    return row


def _panel(truth, raw, parts, swaps, uniform, history=None):
    rows, deletion = {}, {}
    equal = {k: raw[k]+(uniform[k]-parts[k][:, 8:]).sum(1) for k in raw}
    for after, before in COMPARISONS:
        start, end = raw[before], raw[after]
        delta = parts[after]-parts[before]
        row = rows[after+"-"+before] = _effects(truth, start, end, delta)
        old = delta[:, :8].sum(1)
        row["joint"] = _effects(truth, start, end, np.column_stack((old, delta[:, 8:])))["contributions"]
        row["uniform_net"] = _hits(truth, equal[after])-_hits(truth, equal[before])
        direct = None
        if (after, before) in SWAPS:
            direct, constant = np.moveaxis(swaps[after, before], -1, 0)
            row["fixed_input"] = _swap(truth, start, end, direct)
            row["fixed_uniform"] = _swap(truth, equal[before], equal[after], constant)
        flips = row["flips"] = _flips(truth, start, end, delta, direct)
        if flips["repair"]["n"]-flips["new"]["n"] != row["net"]:
            raise ValueError("AN flip count mismatch")

    q, r = parts["AN"][:, 8:].T
    for name, piece in zip(DELETIONS, (q, r, q+r), strict=True):
        d = deletion[name] = _overlap(truth, raw["AN"], raw["AN"]-piece, raw[name], history)
        expected = -rows["AN-ANbase"]["net"] if name == "ANbase" else rows[name+"-AN"]["net"]
        if d["refit"] != expected:
            raise ValueError("AN deletion sign mismatch")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), comparisons=rows, deletion=deletion)


def _cells(labels, raw, parts, history, public):
    """Keep the negative pool fixed across four positive strata. Also check single NORM."""
    masks, out = _masks(labels), {}
    for key in (*cases.STRATA, "01_norm"):
        use = masks["HYP_no_STTC_"+key[:2]][1]
        if key == "01_norm":
            use = use & (labels[:, 4] | (labels[:, 0] & (labels.sum(1) == 1)))
        truth = labels[use, 4]
        al, start, end = (raw[k][use, 1] for k in ("ANbase", "AN", "ANq"))
        fixed = start-parts["AN"][use, 1, 9]
        row = _overlap(truth, start, fixed, end, history[use] if key.startswith("01") else None)
        row.update(positive=int(truth.sum()), negative=int((~truth).sum()),
                   full_vs_al=_hits(truth, start)-_hits(truth, al),
                   q_vs_al=_hits(truth, end)-_hits(truth, al))
        if row["q_vs_al"]-row["full_vs_al"] != row["refit"]:
            raise ValueError("Inconsistent ANq deletion")
        if key.startswith("01"):
            p = public["norm" if key == "01_norm" else "all"]
            a, b = (p["arms"][k] for k in ("AN", "ANq"))
            if (row["positive"] != p["positive"] or row["negative"] != p["negative"]
                    or row["full_vs_al"] != a["fixed"]-a["added"]
                    or row["q_vs_al"] != b["fixed"]-b["added"]
                    or row["historical"]["refit"] != b["recovered"]-b["lost"]-a["recovered"]+a["lost"]):
                raise ValueError("Changed AL reversal history")
        out[key] = row
    return out


def audit():
    locks = {**scatter.locked(), **warp.locked(), **transport.locked()}
    if any(tuple(r["chosen"]) != CELL for k in ("AC", *fit.NAMES) for r in locks[k]):
        raise ValueError("Unexpected AN grid selection")
    public, history = _read("transport_cases"), _read("transport_history")
    y, fold, h = fit._inputs()
    support, blocks = fit.design._read(fold, codes=True)
    lengths, geometry = _geometry(blocks)
    checks, cells, groups = [], [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, raw, parts, swaps, uniform, check = _replay(i, y, fold, h, support, blocks, lengths, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        reference = _load(HISTORY, i, labels.shape, locks)[0][:, :, 4].T
        masks = _masks(labels)
        for key, cell in cases._strata(labels, scores).items():
            prior = public["hyp_no_sttc_by_positive"][key]["folds"][i]
            if any(prior[k] != v for k, v in cell.items()):
                raise ValueError("AN positive stratum drift")
        cells.append(_cells(labels, raw, parts, reference, history["folds"][i]))
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AN ranking bitmap drift")
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, swaps, uniform)]
            groups[group].append(_panel(truth, *views, reference[use] if group == GROUPS[2] else None))
        print("AN", i, [r[-1]["deletion"]["ANq"]["refit"] for r in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), geometry=geometry,
                partitions=checks, groups=groups, delete_R_by_positive=cells, definitions=dict(
                    comparisons="End minus start. Net repairs with half ties. Contributions average all "
                                "orders of ten score increments. Joint groups the first eight into one.",
                    fixed_input="Switch Q, R or both, at ending then starting slopes. Each head keeps "
                                "its unswitched inputs. Uniform replaces each nonzero block length at both "
                                "ends by its training-fold mean. Missing blocks stay zero. No new fit.",
                    geometry="Energy-weighted cosine to AN. Both controls have the same lengths as AN.",
                    flips="Actual changes. Sums in start, ten terms, end order. Opposite counts old "
                          "(including both AL blocks) and new (Q+R) with opposing margin changes.",
                    agreement="Neither, start, end, both fixed heads also switch. Input sums Q,R by end,start.",
                    deletion="From AN to ANr, ANq or ANbase. Fixed subtracts Q, R or both. Refit compares "
                             "saved heads. Lists are repairs then new errors, for the indicated overlap.",
                    historical="AL reverses ALsame where AC and AK agree with ALsame. Outside is the complement.",
                    sharing="STTC, HYP. Old terms as listed. With_kept includes the surviving AN block last. "
                            "RMS before and after substitution on held rows.",
                    delete_R_by_positive="Both sides without STTC. Positive bits MI,CD. 01_norm additionally "
                                         "restricts negatives to NORM alone. HYP_no_STTC_01 uses all negatives."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("an_margins", audit())
