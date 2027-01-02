"""Audit archived AP, AO and AL grouped-fit scores without extracting or fitting."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import allocation, allocation_cases as cases, allocation_fit as fit
from . import innovation, innovation_fit as prior, nested, observe, warp
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import _masks
from .aj_margins_projection import TARGETS, _coordinates
from .ak_margins import _center, _sharing
from .am_margins import FULL, SIDES, TERMS, _factors
from .an_margins import BASE, _overlap
from .ao_margins import COLUMNS, GROUPS, SUPPORT, _flips, _parts
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


CONTROLS = ("APabs", "APsort")
DELETIONS = ("APr", "APq", "APbase")
SWAPS = (("AP", "AO"), *((k, "AP") for k in CONTROLS))
COMPARISONS = (("AP", "APbase"), ("APr", "AP"), ("APq", "AP"), *SWAPS)
CHANNELS = ("Q_U", "Q_D", "R_U", "R_D")
DETAIL = tuple(k+"_"+kind for k in CHANNELS for kind in ("time", "rms"))
SUBSETS = dict(Q=(0, 1, 2, 3), R=(4, 5, 6, 7), U=(0, 1, 4, 5), D=(2, 3, 6, 7),
               time=(0, 2, 4, 6), rms=(1, 3, 5, 7), both=tuple(range(8)))
SUBSETS.update({k: (2*j, 2*j+1) for j, k in enumerate(CHANNELS)})
SUBSETS.update({k: (j,) for j, k in enumerate(DETAIL)})
PANELS = (*GROUPS, "HYP_CD", "STTC_MI_both", "HYP_no_STTC_both", "HYP_no_STTC_01_both",
          "HYP_no_STTC_other_both")
FACTORS = ("denominator", "numerator", "length", "direction")
MIXED = ("old", "Q_slope", "R_slope", "Q_den", "R_den", "Q_E_to_D", "R_E_to_D")


def _error(x):
    err = float(np.max(abs(x)))
    if not err < ATOL:
        raise ValueError("AP score or observation identity failed")
    return err


def _geometry(a, b, ao_stats, ap_stats):
    """Use the archived unscaled norms. Both arms use 1/sqrt(2*(norm**2+1))."""
    beats = ap_stats[:, 0, 0, 0]
    enough = beats >= 5
    if (not np.array_equal(ao_stats[:, 0, 0, 0], beats) or not enough.any()
            or not np.array_equal(a["AObase"], b["APbase"])):
        raise ValueError("Different AO and AP support or AL prefix")
    ratios, lengths, rows = [], {}, {}
    for name, blocks, stats in (("AO", a, ao_stats), ("AP", b, ap_stats),
                                ("APabs", b, ap_stats), ("APsort", b, ap_stats)):
        if not np.array_equal(blocks[name][:, :336], b["APbase"]):
            raise ValueError("Different AL inputs")
        x = blocks[name][:, 336:]
        r = rows[name] = {}
        n = stats[:, 0, :, 2]
        den = np.sqrt(2*(n**2+1))
        length = np.column_stack([np.linalg.norm(x[:, s], axis=1) for s in SIDES])
        if not np.array_equal(length > 0, np.broadcast_to(enough[:, None], length.shape)):
            raise ValueError("Unexpected degeneracy or missing-beat code")
        r["length_error"] = _error(length-n/den)
        lengths[name] = length
        delta = x-b["AP"][:, 336:]
        r["energy"] = [float(np.sum(x[:, c]**2)) for c in COLUMNS]
        r["delta2"] = [float(np.sum(delta[:, c]**2)) for c in COLUMNS]
        if name in CONTROLS:
            fixed = [0, 1, 4, 5] + ([3, 7] if name == "APsort" else [])
            if np.any(np.array(r["delta2"])[fixed]):
                raise ValueError("Changed prediction or sorted last row")
            _error(length-lengths["AP"])
        if name == "AO":
            ratios.append(den)
        elif name == "AP":
            ratios.append(den)
    division = ratios[0]/ratios[1]
    size = np.divide(lengths["AP"], lengths["AO"], where=enough[:, None], out=np.ones_like(division))
    for j, sl in enumerate(SIDES):
        x, y = (d[k][:, 336:][:, sl] for d, k in ((a, "AO"), (b, "AP")))
        u, v = (m.reshape(len(m), -1, 12)[:, :, :6] for m in (x, y))
        err = _error(u*ratios[0][:, j, None, None]-v*ratios[1][:, j, None, None])
        rows[("Q", "R")[j]] = dict(
            u_error=err, den_ratio=np.percentile(division[enough, j], [5, 50, 95]).tolist(),
            length_ratio=np.percentile(size[enough, j], [5, 50, 95]).tolist(),
            cosine=np.percentile(np.sum(x[enough]*y[enough], axis=1) /
                                 (lengths["AP"][enough, j]*lengths["AO"][enough, j]), [5, 50, 95]).tolist())
    return enough, lengths, np.stack((division, size)), rows


def _weights(name, w, scale):
    layout = (prior if name == "AO" else fit).solver.LAYOUT[name]
    if (w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all()
            or not np.array_equal(layout[:336], FULL)):
        raise ValueError("Changed AP physical layout or open AC block")
    old = np.vstack((w[:2711], w[-639:]))
    if scale.shape != (3350,) or old[scale == 0].any():
        raise ValueError("Invalid AP constant-column coefficient or scale")
    beta = np.divide(old, scale[:, None], out=np.zeros_like(old), where=scale[:, None] > 0)
    extra = np.zeros((336, 2))
    extra[layout[336:]-336] = w[4007:-639]
    return np.vstack((beta, w[3671:4007])), extra


def _exchange(a, b, wa, wb, ratios, train, valid):
    """Two reference heads, two exact factorizations. All swaps run from a to b."""
    if (ratios.shape != (2, len(a), 2) or not np.isfinite(ratios).all() or np.any(ratios <= 0)):
        raise ValueError("Invalid AO to AP length ratios")
    swaps, factors, raw = [], [], []
    mixed = np.zeros((len(a), 2, 8, 2))
    for end, w in ((False, wa), (True, wb)):
        x, y = _parts(a, w), _parts(b, w)
        raw.append((y-x)[valid].sum(2))
        swaps.append(_center(y-x, train)[valid])
        states = []
        for j, ratio in enumerate(ratios):
            scale = np.repeat(ratio, 4, axis=1)[:, None, :]
            # Corners x, x*scale, y/scale, y for either (1/den, h) or (length, unit direction).
            left, right = x*(scale-1), y-y/scale
            other_left, other_right = y/scale-x, y-x*scale
            _error(left+other_right-y+x)
            _error(right+other_left-y+x)
            if j == 0:
                for change in (other_left, other_right):
                    _error(change[:, :, SUBSETS["U"]])
                mixed += np.stack((left+right, other_left+other_right), axis=-1)/4
            states.extend((right, other_right) if end else (left, other_left))
        factors.append(_center(np.stack(states, axis=3), train)[valid])
    slope = _parts((a+b)/2, wb-wa)
    err = _error(slope+mixed.sum(3)-_parts(b, wb)+_parts(a, wa))
    pieces = np.concatenate((slope[..., None], mixed), axis=3)
    # Side is the faster-varying index in the six non-old terms.
    change = _center(pieces, train)[valid].reshape(int(valid.sum()), 2, 2, 4, 3).sum(3)
    return (np.stack(swaps, axis=-1), np.stack(factors, axis=-1),
            np.stack(raw, axis=-1), change.transpose(0, 1, 3, 2).reshape(len(change), 2, 6), err)


def _replay(i, y, fold, h, support, a, b, lengths, ratios, locks):
    held, valid = (i,), fold == i
    train = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    digest = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    stamp = fit._reference(held, fold, digest, missing)[-1]
    heads, saved = fit._load(held, fit._signature(stamp, b, missing, ~support))
    ao_heads, ao_saved = prior._load(held, prior._signature(stamp, a, missing, ~support))
    scores, prob = _load(cases.MODELS, i, y[valid].shape, locks)
    al, ao = _load(("AL", "AO"), i, y[valid].shape, locks)[0]
    errors = dict(raw=0., centered=0., intercept=0., swap=0.,
                  base=_error(al-scores[cases.MODELS.index("APbase")]))
    old_mean = np.concatenate([v[train].mean(0) for v in (t, f, z, h, b["APbase"])])
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    x = np.column_stack((x, _center(b["APbase"], train)))
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    raw, parts, beta, slopes, uniform, codes = {}, {}, {}, {}, {}, {}
    for name in ("AO", "AP", *CONTROLS, *DELETIONS):
        coef, bias = (ao_heads if name == "AO" else heads)[name]
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
            for key, value in dict(best=j, coef=coef[j], bias=bias[j]).items():
                np.testing.assert_array_equal(data[key], value)
        actual = ao if name == "AO" else scores[cases.MODELS.index(name)]
        np.testing.assert_array_equal((ao_saved if name == "AO" else saved)[i][name][j], actual)
        raw[name] = actual[:, TARGETS]
        w = coef[j][:, TARGETS]
        beta[name], slopes[name] = _weights(name, w, scale)
        base = np.stack([x[:, s] @ beta[name][s] for s in BASE], axis=2)
        codes[name] = a["AO"][:, 336:] if name == "AO" else b[name if name in CONTROLS else "AP"][:, 336:]
        pieces = _parts(codes[name], slopes[name])
        parts[name] = np.concatenate((base, _center(pieces, train)), axis=2)
        factor = _factors(lengths["AO" if name == "AO" else "AP"], train)[1]
        uniform[name] = _center(pieces*np.repeat(factor, 4, axis=1)[:, None], train)[valid]
        offset = old_mean @ np.vstack((w[:2711], w[-639:], w[3671:4007])) + bias[j, list(TARGETS)]
        errors["raw"] = max(errors["raw"], _error(base[valid].sum(2)+pieces[valid].sum(2)+offset-raw[name]))
        errors["intercept"] = max(errors["intercept"], _error(offset+pieces[train].mean(0).sum(1)-mean))
        errors["centered"] = max(errors["centered"], _error(parts[name][valid].sum(2)+mean-raw[name]))

    shared, swaps = {}, {}
    for end, start in COMPARISONS:
        delta, dw = parts[end]-parts[start], beta[end]-beta[start]
        row = shared[end+"-"+start] = _sharing(delta[:, :, :8], delta[:, :, 8:], train, valid, x, dw)
        if end in ("APr", "APq"):
            kept = int(end == "APr")
            side = SIDES[kept]
            design = np.column_stack((x, _center(codes[end][:, side], train)))
            weights = np.vstack((dw, (slopes[end]-slopes[start])[side]))
            qr = delta[:, :, 8:].reshape(len(y), 2, 2, 4).sum(3)
            old = np.concatenate((delta[:, :, :8], qr[:, :, [kept]]), axis=2)
            row["with_kept"] = _sharing(old, qr[:, :, [1-kept]], train, valid, design, weights)
            del design
        if (end, start) in SWAPS:
            if start == "AO":
                swaps[end], factors, native, mixed, errors["swap"] = _exchange(
                    codes[start], codes[end], slopes[start], slopes[end], ratios, train, valid)
                _error(mixed.sum(2)-delta[valid, :, 8:].sum(2))
            else:
                d = codes[end]-codes[start]
                swaps[end] = np.stack([_center(_parts(d, slopes[k]), train)[valid]
                                       for k in (start, end)], axis=-1)
                _error(swaps[end][:, :, SUBSETS["U"]])
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), errors=errors, sharing=shared)
    views = (raw, {k: v[valid] for k, v in parts.items()}, swaps, uniform,
             dict(factors=factors, native=native, mixed=mixed))
    return scores, prob, views, check

def _ends(truth, start, end, delta):
    """Average both endpoint orders, optionally with several physical changes."""
    d = np.column_stack((delta*truth[:, None], delta*(~truth)[:, None]))
    return _effects(truth, start, end, d)["contributions"]


def _switch(truth, start, end, direct, *, full=True):
    """Source head changes a to b. Target head compares b with its a substitution."""
    out = {}
    for k, idx in SUBSETS.items():
        if not full and k not in ("Q", "R", "both", "U", "D"):
            continue
        first, last = direct[:, idx].sum(1).T
        out[k] = [_hits(truth, start+first)-_hits(truth, start), _hits(truth, end)-_hits(truth, end-last)]
    return out


def _endpoint_swaps(truth, start, end, direct):
    a, b = direct.T
    return [_ends(truth, start, start+a, a[:, None]), _ends(truth, end-b, end, b[:, None])]


def _panel(truth, raw, parts, swaps, uniform, cross, present):
    if present.dtype != bool or present.shape != truth.shape or truth.dtype != bool:
        raise ValueError("Invalid AP support")
    rows, deletion = {}, {}
    equal = {k: raw[k]+(uniform[k]-parts[k][:, 8:]).sum(1) for k in raw}
    for after, before in COMPARISONS:
        start, end = raw[before], raw[after]
        d = parts[after]-parts[before]
        old, new = d[:, :8], d[:, 8:]
        qr = new.reshape(len(truth), 2, 4).sum(2)
        row = rows[after+"-"+before] = _effects(truth, start, end, np.column_stack((old, qr)))
        row["uniform_net"] = _hits(truth, equal[after])-_hits(truth, equal[before])
        row["endpoints"] = _ends(truth, start, end, np.column_stack((old.sum(1), qr)))
        if (after, before) in SWAPS:
            change = swaps[after]
            row["fixed_input"] = _switch(truth, start, end, change)
            row["fixed_endpoints"] = _endpoint_swaps(truth, start, end, change.sum(1))
        if before == "AO":
            row["native_endpoints"] = _endpoint_swaps(truth, start, end, cross["native"])
            row["factor"] = {}
            for name, change in zip(FACTORS, np.moveaxis(cross["factors"], 2, 0), strict=True):
                row["factor"][name] = dict(switch=_switch(truth, start, end, change, full=False),
                                          endpoints=_endpoint_swaps(truth, start, end, change.sum(1)))
            m = np.column_stack((old.sum(1), cross["mixed"]))
            row["mixed"] = _effects(truth, start, end, m)["contributions"]
            row["mixed_endpoints"] = _ends(truth, start, end, np.column_stack((m[:, :3].sum(1),
                                                                               m[:, 3:5].sum(1),
                                                                               m[:, 5:].sum(1))))
        for name, values in (("channel", new.reshape(len(truth), 4, 2).sum(2)), ("detail", new)):
            row[name] = _effects(truth, start, end, np.column_stack((old.sum(1), values)))["contributions"]
        if after in ("AP", "APr", "APq"):
            controls = tuple(raw[k] for k in CONTROLS) if before == "APbase" else None
            flips = row["flips"] = _flips(truth, start, end, d, present, controls)
            for key in ("repair", "new"):
                for field in ("support", "controls"):
                    if field in flips and sum(v[key]["n"] for v in flips[field].values()) != flips["all"][key]["n"]:
                        raise ValueError("AP changed-pair partition mismatch")
            if flips["all"]["repair"]["n"]-flips["all"]["new"]["n"] != row["net"]:
                raise ValueError("AP changed pairs do not close")
    ap, added = raw["AP"], parts["AP"][:, 8:]
    fixed = {k: _hits(truth, ap-added[:, idx].sum(1))-_hits(truth, ap) for k, idx in SUBSETS.items()}
    for name, k in zip(DELETIONS, ("Q", "R", "both"), strict=True):
        piece = added[:, SUBSETS[k]].sum(1)
        d = deletion[name] = _overlap(truth, ap, ap-piece, raw[name])
        expected = -rows["AP-APbase"]["net"] if name == "APbase" else rows[name+"-AP"]["net"]
        if d["fixed"] != fixed[k] or d["refit"] != expected:
            raise ValueError("AP deletion mismatch")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), comparisons=rows, deletion=deletion, fixed_drop=fixed)


def _check_support(row, history, i, pool):
    for k in SUPPORT:
        previous = history[pool][k]["folds"][i]
        for comparison, step in (("AP-APbase", "vs_al"), ("APq-AP", "drop_r")):
            cur = row["comparisons"][comparison]["flips"]["support"][k]
            if (any(cur[key] != previous[key] for key in ("positive", "negative", "pairs"))
                    or cur["repair"]["n"] != previous[step]["fixed"] or cur["new"]["n"] != previous[step]["added"]):
                raise ValueError("AP historical support mismatch")


def audit():
    locks = {**warp.locked(), **innovation.locked(), **allocation.locked()}
    if any(tuple(r["chosen"]) != CELL for k in ("AC", "AL", "AO", *fit.NAMES) for r in locks[k]):
        raise ValueError("Unexpected AP grid selection")
    public, history = _read("allocation_cases"), _read("allocation_history")
    y, fold, h = fit._inputs()
    ao, ap = [np.empty((len(fold), 3, 2, len(m.design.STATS))) for m in (prior, fit)]
    supported, a = prior.design._read(fold, codes=True, diagnostics=ao)
    support, b = fit.design._read(fold, codes=True, diagnostics=ap)
    np.testing.assert_array_equal(support, supported)
    enough, lengths, ratios, geometry = _geometry(a, b, ao, ap)
    checks, groups = [], {k: [] for k in PANELS}
    for i in FOLDS:
        scores, prob, views, check = _replay(i, y, fold, h, support, a, b, lengths, ratios, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks, eligible = _masks(labels), enough[fold == i]
        masks["HYP_no_STTC_other"] = ("HYP", masks["HYP_no_STTC"][1] &
                                      (~labels[:, 4] | ~masks["HYP_no_STTC_01"][1]))
        for key, cell in cases._strata(labels, scores).items():
            ref = public["hyp_no_sttc_by_positive"][key]["folds"][i]
            if any(ref[k] != v for k, v in cell.items()):
                raise ValueError("AP positive stratum drift")
        for group in PANELS:
            target, use = masks[group.removesuffix("_both")]
            if group.endswith("_both"):
                use = use & eligible
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AP ranking bitmap drift")
            subset = [{k: obj[use, j] for k, obj in view.items()} for view in views]
            row = _panel(truth, *subset, eligible[use])
            if group in ("HYP_no_STTC", "HYP_no_STTC_01"):
                _check_support(row, history, i, "by_support" if group.endswith("01") else "by_support_all")
            if group.endswith("_both") and group.startswith("HYP_"):
                key = {"HYP_no_STTC_both": "by_support_all", "HYP_no_STTC_01_both": "by_support",
                       "HYP_no_STTC_other_both": "by_support_other"}[group]
                cell = history[key]["11"]["folds"][i]
                if (row["pairs"] != cell["pairs"] or row["comparisons"]["AP-APbase"]["net"] != cell["vs_al"]["net"]
                        or row["comparisons"]["APq-AP"]["net"] != cell["drop_r"]["net"]):
                    raise ValueError("AP both-supported cell drift")
            groups[group].append(row)
        print("AP", i, [r[-1]["comparisons"]["AP-AO"]["net"] for r in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), channels=list(CHANNELS),
                detail=list(DETAIL), mixed=list(MIXED), geometry=geometry, supported=int(enough.sum()),
                partitions=checks, groups=groups, definitions=dict(
                    comparisons="End minus start. Net half-tie repairs. Contributions average all insertion orders. "
                                "Channel, detail and mixed each replace the first eight terms with their sum.",
                    groups="Both endpoints restricted. HYP suffix bits are MI,CD of positives. Other omits 01. "
                           "Both requires at least five beats at both ends.",
                    detail="U predicted differences. D allocation, E for AO, corresponding alternatives in controls. "
                           "Last row is the arm's own RMS convention. Time excludes it.",
                    geometry="Squared lengths and differences to AP by detail. Percentiles 5,50,95 of AO/AP "
                             "denominators, AP/AO final lengths and AO-AP cosines on supported records.",
                    fixed_input="Order is start head, end head. Switch the named inputs from start to end, "
                                "others held at that head's own inputs. No refitting.",
                    factor="Single substitutions. First replace divisor or unscaled numerator only. Separately "
                           "replace final length or unit direction only. No renormalization after a substitution.",
                    mixed="Exact score decomposition. Average input change under both heads and coefficient "
                          "change under both inputs. Split input by averaging both orders of divisor and numerator.",
                    endpoints="Positive then negative. Each lists old,Q,R for endpoints, or refit,denominator,"
                              "numerator for mixed_endpoints. Inputs centered on training means except native_endpoints "
                              "which holds intercepts fixed. Each grouping averages orders separately.",
                    uniform_net="Set each nonzero Q/R length to its own head's training mean nonzero length.",
                    flips="Actual changes. Sums in start, first eight terms, detail, end order. Opposite counts "
                          "opposing old and added changes. Controls bits are APabs and APsort also flipping from AL. "
                          "Support bits are positive and negative at least five beats.",
                    deletion="AP to APr, APq, APbase. Fixed subtracts Q, R or both. Refit uses archived heads. "
                             "Overlaps list repairs then new errors. Single-channel drops have no refitted counterpart.",
                    sharing="STTC, HYP. First eight terms in order. With_kept adds retained Q or R last. "
                            "RMS before and after old-score substitution on held rows."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ap_margins", audit())
