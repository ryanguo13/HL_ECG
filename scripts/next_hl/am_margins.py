"""Replay AM grouped-fit margins from stored heads. No observation extraction or fitting."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import clock, clock_cases as cases, clock_fit as fit, nested, observe
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import _masks, _qr
from .ai_margins import _swap
from .aj_margins_projection import OLD, SLICES, TARGETS, _coordinates
from .ak_margins import _center, _sharing
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


GROUPS = ("STTC_MI", "HYP_no_STTC", "HYP_no_STTC_01")
ARMS = ("AM", "AMabs", "AMturn")
SWAPS = (("AMabs", "AM"), ("AMturn", "AM"), ("AMabs", "AMturn"))
DELETIONS = ("AMr", "AMq", "AMbase")  # Remove Q, R, both from AM.
COMPARISONS = (*((k, "AMbase") for k in ARMS), ("AM", "AMr"), ("AM", "AMq"), *SWAPS)
TERMS = (*OLD, "AL_Q", "AL_R", "Q", "R")
MIXED = ("old", "Q_slope", "R_slope", "Q_direction", "R_direction", "Q_length", "R_length")
SIDES = (slice(0, 192), slice(192, 336))
FULL = np.arange(336)


def _error(x):
    value = float(np.max(abs(x)))
    if not value < ATOL:
        raise ValueError("AM margin identity failed")
    return value


def _lengths(blocks, stats):
    """Verify equal lengths and voltage-preserving changes of sign on physical columns."""
    lengths, by = [], {}
    for j, label in enumerate(("Q", "R")):
        sl = SIDES[j]
        a, b, c = (blocks[k][:, 336:][:, sl] for k in ARMS)
        length = np.linalg.norm(a, axis=1)
        lengths.append(length)
        d = stats[:, 0, j, 7:]
        signed = a.reshape(len(a), -1, 12)
        # abs(d) changes only the time sign. Where d = 0 the product vanishes.
        sign = np.sign(d)[:, None]
        e = _error(b.reshape(signed.shape)-signed*sign)
        e = max(e, _error(signed*(sign == 0)))
        err = max(_error(np.linalg.norm(x, axis=1)-length) for x in (b, c))
        size = float(length @ length)
        row = by[label] = dict(supported=int(np.sum(length > 0)), energy=size,
                               sign_error=e, length_error=err)
        for k, x in (("AMabs", b), ("AMturn", c)):
            distance = float(np.sum((a-x)**2))
            row[k] = dict(delta2=distance, energy_cosine=1-distance/(2*size))
    return np.column_stack(lengths), by


def _factors(lengths, train):
    """Set each present block to its training mean length. Missing blocks stay zero."""
    a = lengths[train]
    present = np.sum(a > 0, axis=0)
    if not np.all(present) or not np.isfinite(lengths).all() or np.any(lengths < 0):
        raise ValueError("Invalid AM length support")
    means = a.sum(0)/present
    return means, np.divide(means, lengths, where=lengths > 0, out=np.zeros_like(lengths))


def _weights(name, w, scale):
    layout = fit.solver.LAYOUT[name]
    if (w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all()
            or not np.array_equal(layout[:336], FULL)):
        raise ValueError("Changed AM layout or nonzero MI-only slopes")
    common = np.vstack((w[:2711], w[-639:]))
    if common[scale == 0].any():
        raise ValueError("Nonzero constant-column coefficient")
    beta = np.divide(common, scale[:, None], out=np.zeros_like(common), where=scale[:, None] > 0)
    old = np.vstack((beta, w[3671:4007]))
    # AMr stores only R after AL. Restore the zero Q slot before comparing any heads.
    added = np.zeros((336, 2))
    added[layout[336:]-336] = w[4007:-639]
    return old, added


def _replay(i, y, fold, h, support, blocks, lengths, locks):
    valid, held = fold == i, (i,)
    train = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    prior = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, _, _, stamp = fit._reference(held, fold, prior, missing)
    del _
    heads, saved = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    scores, prob = _load(cases.MODELS, i, y[valid].shape, locks)
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    old_mean = np.concatenate([x[train].mean(0) for x in (t, f, z, h, blocks["AMbase"])])
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    x = np.column_stack((x, _center(blocks["AMbase"], train)))
    slices = (*SLICES, slice(3350, 3542), slice(3542, 3686))
    means, ratio = _factors(lengths, train)
    raw, parts, beta, slopes, flat = {}, {}, {}, {}, {}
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
        b, a = _weights(name, w, scale)
        beta[name], slopes[name] = b, a
        base = np.stack([x[:, s] @ b[s] for s in slices], axis=2)
        added = blocks[name if name in ARMS else "AM"][:, 336:]
        qr = _qr(added, a, FULL)
        parts[name] = np.concatenate((base, _center(qr, train)), axis=2)
        flat[name] = _center(qr*ratio[:, None], train)[valid]
        common = np.vstack((w[:2711], w[-639:], w[3671:4007]))
        offset = old_mean @ common + bias[j, list(TARGETS)]
        errors["raw"] = max(errors["raw"], _error(base[valid].sum(2)+qr[valid].sum(2)+offset-raw[name]))
        errors["intercept"] = max(errors["intercept"], _error(offset+qr[train].mean(0).sum(1)-mean))
        errors["centered"] = max(errors["centered"], _error(parts[name][valid].sum(2)+mean-raw[name]))

    shared, swaps = {}, {}
    for end, start in COMPARISONS:
        delta = parts[end]-parts[start]
        shared[end+"-"+start] = _sharing(delta[:, :, :8], delta[:, :, 8:], train, valid,
                                         x, beta[end]-beta[start])
        if (end, start) not in SWAPS:
            continue
        change = blocks[end][:, 336:]-blocks[start][:, 336:]
        effect = np.stack([_qr(change, slopes[k], FULL) for k in (end, start)], axis=-1)
        direct = _center(effect, train)[valid]
        constant = _center(effect*ratio[:, None, :, None], train)[valid]
        swaps[end, start] = np.stack((direct, constant), axis=-1)
        midpoint = .5*(blocks[end][:, 336:]+blocks[start][:, 336:])
        slope = _qr(midpoint, slopes[end]-slopes[start], FULL)
        errors["swap"] = max(errors["swap"], _error(_center(slope, train)[valid]
                             +direct.mean(-1)-delta[valid, :, 8:]),
                             _error(_center(slope*ratio[:, None], train)[valid]
                             +constant.mean(-1)-flat[end]+flat[start]))
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), mean_length=means.tolist(), errors=errors, sharing=shared)
    return scores, prob, raw, {k: v[valid] for k, v in parts.items()}, swaps, flat, check


def _flips(truth, start, end, delta, direct=None):
    """Decompose held-out margins only on real flips. Keep both tie layers aligned."""
    other = (start, end) if direct is None else (end-direct[:, :, 0].sum(1), start+direct[:, :, 1].sum(1))
    p, n, _, bad = _layers(truth, np.column_stack((start, end, *other)))
    changed = bad[:, 0] != bad[:, 1]
    p, n, bad = p[changed], n[changed], bad[changed]
    columns = np.column_stack((start, delta, end))
    gaps = columns[p]-columns[n]
    np.testing.assert_allclose(gaps[:, :-1].sum(1), gaps[:, -1], atol=ATOL, rtol=0)
    old, added = gaps[:, 1:9].sum(1), gaps[:, 9:11].sum(1)
    rows = {}
    for key, loss in (("repair", False), ("new", True)):
        m = bad[:, 1] == loss
        row = rows[key] = dict(n=int(m.sum())/2, pos=len(np.unique(p[m])), neg=len(np.unique(n[m])),
                               sums=(gaps[m].sum(0)/2).tolist(), opposite=int(np.sum(m & (old*added < 0)))/2,
                               absolute=[float(abs(a[m]).sum()/2) for a in (old, added, old+added)])
        if direct is not None:
            code = 2*(bad[m, 2] == bad[m, 0])+(bad[m, 3] == bad[m, 1])
            row["agreement"] = (np.bincount(code, minlength=4)/2).tolist()
            row["input_sums"] = ((direct[p[m]]-direct[n[m]]).sum(0)/2).tolist()
    return rows


def _deletions(truth, raw, full):
    q, r = full[:, 8:].T
    end = raw["AM"]
    out = {}
    for name, piece in zip(DELETIONS, (q, r, q+r), strict=True):
        fixed = end-piece
        _, _, _, bad = _layers(truth, np.column_stack((end, fixed, raw[name], end)))
        f, a = bad[:, 0] != bad[:, 1], bad[:, 0] != bad[:, 2]
        row = out[name] = {}
        for key, use in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            row[key] = [int(np.sum(use & (bad[:, 0] == loss)))/2 for loss in (False, True)]
        for key, score in (("fixed", fixed), ("refit", raw[name])):
            row[key] = _hits(truth, end)-_hits(truth, score)
            gain, loss = np.add(row["both"], row[key+"_only"])
            if gain-loss != row[key]:
                raise ValueError("AM deletion mismatch")
    return out


def _panel(truth, raw, parts, swaps, flat):
    rows = {}
    uniform = {k: raw[k]+(flat[k]-parts[k][:, 8:]).sum(1) for k in raw}
    for after, before in COMPARISONS:
        start, end = raw[before], raw[after]
        delta = parts[after]-parts[before]
        row = rows[after+"-"+before] = _effects(truth, start, end, delta)
        old = delta[:, :8].sum(1)
        direct = None
        if (after, before) in SWAPS:
            direct, constant = np.moveaxis(swaps[after, before], -1, 0)
            row["fixed_input"] = _swap(truth, start, end, direct)
            row["fixed_flat"] = _swap(truth, uniform[before], uniform[after], constant)
            step, direction = direct.mean(-1), constant.mean(-1)
            mixed = np.column_stack((old, delta[:, 8:]-step, direction, step-direction))
            row["mixed"] = _effects(truth, start, end, mixed)["contributions"]
        if before == "AMbase":
            level = flat[after]
            mixed = np.column_stack((old, level, delta[:, 8:]-level))
            row["level"] = _effects(truth, start, end, mixed)["contributions"]
            row["flat_net"] = _hits(truth, uniform[after])-_hits(truth, start)
            row["fixed_added"] = _hits(truth, end)-_hits(truth, end-delta[:, 8:].sum(1))
        flips = row["flips"] = _flips(truth, start, end, delta, direct)
        if flips["repair"]["n"]-flips["new"]["n"] != row["net"]:
            raise ValueError("AM actual margin count mismatch")
    deletion = _deletions(truth, raw, parts["AM"])
    for name, d in deletion.items():
        if d["refit"] != rows["AM-"+name]["net"]:
            raise ValueError("AM refit mismatch")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), comparisons=rows, deletion=deletion)


def audit():
    locks = clock.locked()
    if any(tuple(r["chosen"]) != CELL for k in ("AC", *fit.NAMES) for r in locks[k]):
        raise ValueError("Unexpected AM grid selection")
    public = _read("clock_cases")
    y, fold, h = fit._inputs()
    stats = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    support, blocks = fit.design._read(fold, codes=True, diagnostics=stats)
    lengths, geometry = _lengths(blocks, stats)
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, raw, parts, swaps, flat, check = _replay(i, y, fold, h, support, blocks, lengths, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        cell = cases._strata(labels, scores)["01"]
        prior = public["hyp_no_sttc_by_positive"]["01"]["folds"][i]
        if any(prior[k] != v for k, v in cell.items()):
            raise ValueError("AM HYP positive stratum drift")
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AM ranking bitmap drift")
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, swaps, flat)]
            groups[group].append(_panel(truth, *views))
        print("AM", i, [r[-1]["comparisons"]["AM-AMbase"]["net"] for r in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), geometry=geometry,
                mixed_terms=list(MIXED), partitions=checks, groups=groups, definitions=dict(
                    comparisons="End minus start. Half-tie net repairs. Contributions average all insertion "
                                "orders for ten score changes. Only endpoints use actual refits.",
                    geometry="AM vs controls. Cosine weighted by AM energy. Timing signs only, not voltage.",
                    fixed_input="Switch Q, R or both at ending then starting slopes. Each head keeps "
                                "its unswitched inputs. Fixed_flat replaces each nonzero block's length "
                                "on both sides with its training mean, same slopes, missing blocks zero.",
                    mixed="Input change at mean slopes, slope change at mean inputs. Direction uses "
                          "training mean length, length is the residual input change.",
                    level="Against AMbase: old, Q and R at training mean length, Q and R residuals. "
                          "Flat_net compares that constant-length score to AMbase. Fixed_added compares "
                          "against removing both additions at the ending slopes.",
                    flips="Actual changes. Sums in start, ten terms, end order. Absolute sums and opposing "
                          "signs compare old (including both AL blocks) with Q+R on changed half-pairs.",
                    agreement="Neither, start, end, both fixed heads also switch. Input gap sums Q,R by end,start.",
                    deletion="AM minus deletion. Fixed subtracts AM scores for Q, R, or both. Refit uses "
                             "stored AMr, AMq or AMbase. Lists count AM repairs and new errors.",
                    sharing="Observed old coefficient substitution, STTC then HYP by first eight terms. "
                            "RMS before and after substitution on held rows.",
                    HYP_no_STTC_01="No STTC both sides. Only positives restricted to no MI and CD."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("am_margins", audit())
