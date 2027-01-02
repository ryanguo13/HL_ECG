"""Audit archived AQ, AO and AL grouped-fit scores without extracting or fitting."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import passage, passage_cases as cases, passage_fit as fit
from . import innovation, innovation_fit as prior, nested, observe, warp
from .ae_margins import _layers
from .af_margins import _hits
from .ap_margins import _endpoint_swaps, _ends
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


CONTROLS = ("AQflat", "AQshift")
DELETIONS = ("AQr", "AQq", "AQbase")
SWAPS = (("AQ", "AO"), *((k, "AQ") for k in CONTROLS))
COMPARISONS = (("AQ", "AQbase"), ("AQr", "AQ"), ("AQq", "AQ"), *SWAPS)
CHANNELS = ("Q_return", "Q_net", "R_return", "R_net")
DETAIL = tuple(k+"_"+kind for k in CHANNELS for kind in ("time", "last"))
SUBSETS = dict(Q=(0, 1, 2, 3), R=(4, 5, 6, 7), back=(0, 1, 4, 5), net=(2, 3, 6, 7),
               time=(0, 2, 4, 6), last=(1, 3, 5, 7), both=tuple(range(8)))
SUBSETS.update({k: (2*j, 2*j+1) for j, k in enumerate(CHANNELS)})
SUBSETS.update({k: (j,) for j, k in enumerate(DETAIL)})
PANELS = (*GROUPS, "HYP_CD", "STTC_MI_both", "HYP_no_STTC_both", "HYP_no_STTC_01_both",
          "HYP_no_STTC_other_both")
ROUTE = ("old", "Q_remove_E", "R_remove_E", "denominator", "U_slope",
         "Q_global", "R_global", "Q_local", "R_local")
PANELS += ("STTC", "HYP")


def _error(x):
    err = float(np.max(abs(x)))
    if not err < ATOL:
        raise ValueError("AQ score or observation identity failed")
    return err


def _weights(name, w, scale):
    layout = (prior if name == "AO" else fit).solver.LAYOUT[name]
    if (w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all()
            or not np.array_equal(layout[:336], FULL)):
        raise ValueError("Changed AQ physical layout or open AC block")
    old = np.vstack((w[:2711], w[-639:]))
    if scale.shape != (3350,) or old[scale == 0].any():
        raise ValueError("Invalid AQ constant-column coefficient or scale")
    beta = np.divide(old, scale[:, None], out=np.zeros_like(old), where=scale[:, None] > 0)
    extra = np.zeros((336, 2))
    extra[layout[336:]-336] = w[4007:-639]
    return np.vstack((beta, w[3671:4007])), extra


def _replay(i, y, fold, h, support, a, b, lengths, neutral, locks):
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
                  base=_error(al-scores[cases.MODELS.index("AQbase")]))
    old_mean = np.concatenate([v[train].mean(0) for v in (t, f, z, h, b["AQbase"])])
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    x = np.column_stack((x, _center(b["AQbase"], train)))
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    raw, parts, beta, slopes, uniform, codes = {}, {}, {}, {}, {}, {}
    for name in ("AO", "AQ", *CONTROLS, *DELETIONS):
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
        codes[name] = a["AO"][:, 336:] if name == "AO" else b[name if name in CONTROLS else "AQ"][:, 336:]
        pieces = _parts(codes[name], slopes[name])
        parts[name] = np.concatenate((base, _center(pieces, train)), axis=2)
        factor = _factors(lengths["AO" if name == "AO" else "AQ"], train)[1]
        uniform[name] = _center(pieces*np.repeat(factor, 4, axis=1)[:, None], train)[valid]
        offset = old_mean @ np.vstack((w[:2711], w[-639:], w[3671:4007])) + bias[j, list(TARGETS)]
        errors["raw"] = max(errors["raw"], _error(base[valid].sum(2)+pieces[valid].sum(2)+offset-raw[name]))
        errors["intercept"] = max(errors["intercept"], _error(offset+pieces[train].mean(0).sum(1)-mean))
        errors["centered"] = max(errors["centered"], _error(parts[name][valid].sum(2)+mean-raw[name]))

    shared, swaps = {}, {}
    for end, start in COMPARISONS:
        delta, dw = parts[end]-parts[start], beta[end]-beta[start]
        row = shared[end+"-"+start] = _sharing(delta[:, :, :8], delta[:, :, 8:], train, valid, x, dw)
        if end in ("AQr", "AQq"):
            kept = int(end == "AQr")
            side = SIDES[kept]
            design = np.column_stack((x, _center(codes[end][:, side], train)))
            weights = np.vstack((dw, (slopes[end]-slopes[start])[side]))
            qr = delta[:, :, 8:].reshape(len(y), 2, 2, 4).sum(3)
            old = np.concatenate((delta[:, :, :8], qr[:, :, [kept]]), axis=2)
            row["with_kept"] = _sharing(old, qr[:, :, [1-kept]], train, valid, design, weights)
            del design
        if (end, start) in SWAPS:
            d = codes[end]-codes[start]
            swaps[end] = np.stack([_center(_parts(d, slopes[k]), train)[valid]
                                   for k in (start, end)], axis=-1)
            slope = _center(_parts(.5*(codes[end]+codes[start]), slopes[end]-slopes[start]), train)[valid]
            errors["swap"] = max(errors["swap"], _error(slope+swaps[end].mean(-1)-delta[valid, :, 8:]))
    route = _route(codes, slopes, neutral, train, valid)
    errors["route"] = _error(sum(route.values())-parts["AQ"][valid, :, 8:]+parts["AO"][valid, :, 8:])
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), errors=errors, sharing=shared)
    views = (raw, {k: v[valid] for k, v in parts.items()}, swaps, uniform, route)
    return scores, prob, views, check

def _geometry(a, b, ao, aq):
    """Recover the common signed U from AO and verify both AQ rotations at every cell."""
    beats = aq[:, 0, 0, 0]
    eligible = beats >= 5
    if (not np.array_equal(beats, ao[:, 0, 0, 0]) or not eligible.any()
            or not np.array_equal(a["AObase"], b["AQbase"])):
        raise ValueError("Changed AO/AQ beat support or AL prefix")
    x = a["AO"][:, 336:]
    neutral = np.zeros_like(x)
    lengths, report = {}, {}
    den = {k: np.sqrt(2*(d[:, 0, :, 2]**2+1)) for k, d in (("AO", ao), ("AQ", aq))}
    for k, blocks in (("AO", a), ("AQ", b), *((c, b) for c in CONTROLS)):
        if not np.array_equal(blocks[k][:, :336], b["AQbase"]):
            raise ValueError("Changed AL inputs")
        code = blocks[k][:, 336:]
        length = lengths[k] = np.column_stack([np.linalg.norm(code[:, s], axis=1) for s in SIDES])
        if not np.array_equal(length > 0, np.broadcast_to(eligible[:, None], length.shape)):
            raise ValueError("Unexpected AO/AQ degeneracy")
        ref = "AO" if k == "AO" else "AQ"
        norm = (ao if k == "AO" else aq)[:, 0, :, 2]
        d = code-b["AQ"][:, 336:]
        report[k] = dict(length_error=_error(length-norm/den[ref]),
                         energy=[float(np.sum(code[:, c]**2)) for c in COLUMNS],
                         delta2=[float(np.sum(d[:, c]**2)) for c in COLUMNS])
    ratio = den["AO"]/den["AQ"]
    for j, side in enumerate(SIDES):
        part = neutral[:, side].reshape(len(x), -1, 12)
        u = part[:, :, :6]
        u[:] = x[:, side].reshape(part.shape)[:, :, :6]*ratio[:, None, j, None]
        code = b["AQ"][:, 336:][:, side].reshape(part.shape)
        angle = np.arctan2(abs(code[:, :, 6:]), abs(code[:, :, :6]))
        g = angle[:, -1:, :]
        shifted = np.concatenate((np.roll(angle[:, :-1], (angle.shape[1]-1)//2, axis=1), g), axis=1)
        errors = {}
        for name, theta in (("AQ", angle), ("AQflat", g), ("AQshift", shifted)):
            v = b[name][:, 336:][:, side].reshape(part.shape)
            errors[name] = _error(np.concatenate((u*np.cos(theta), u*np.sin(theta)), axis=2)-v)
            if not np.array_equal(v[:, -1], code[:, -1]):
                raise ValueError("AQ control changed terminal row")
        report["QR"[j]] = dict(
            rotation_error=errors,
            unscaled_error=_error(np.linalg.norm(u.reshape(len(x), -1), axis=1)*den["AQ"][:, j]
                                  -aq[:, 0, j, 2]),
            global_fraction=np.percentile(2*g[eligible]/np.pi, [5, 50, 95]).tolist(),
            den_ratio=np.percentile(ratio[eligible, j], [5, 50, 95]).tolist(),
            length_ratio=np.percentile(lengths["AQ"][eligible, j]/lengths["AO"][eligible, j],
                                       [5, 50, 95]).tolist())
    return eligible, lengths, neutral, report


def _route(codes, slopes, neutral, train, valid):
    """Use [U,0] in each scale to avoid interpreting AQ net travel as AO residuals."""
    unrotated = codes["AO"].copy()
    unrotated[:, np.arange(336) % 12 >= 6] = 0
    wa, wb = slopes["AO"], slopes["AQ"]
    steps = dict(remove_E=(unrotated-codes["AO"], wa),
                 denominator=(neutral-unrotated, .5*(wa+wb)),
                 U_slope=(.5*(neutral+unrotated), wb-wa),
                 global_angle=(codes["AQflat"]-neutral, wb),
                 local_angle=(codes["AQ"]-codes["AQflat"], wb))
    return {k: _center(_parts(x, w), train)[valid] for k, (x, w) in steps.items()}


def _inputs():
    locks = {**warp.locked(), **innovation.locked(), **passage.locked()}
    if any(tuple(r["chosen"]) != CELL for k in ("AC", "AL", "AO", *fit.NAMES) for r in locks[k]):
        raise ValueError("Unexpected AQ grid selection")
    y, fold, h = fit._inputs()
    ao, aq = [np.empty((len(fold), 3, 2, len(m.design.STATS))) for m in (prior, fit)]
    supported, a = prior.design._read(fold, codes=True, diagnostics=ao)
    support, b = fit.design._read(fold, codes=True, diagnostics=aq)
    np.testing.assert_array_equal(support, supported)
    enough, lengths, neutral, geometry = _geometry(a, b, ao, aq)
    return (y, fold, h, support, a, b, lengths, neutral, locks), enough, geometry

def _switch(truth, start, end, direct):
    """Change the named inputs first under the starting head and last under the ending head."""
    base, total = _hits(truth, start), _hits(truth, end)
    out = {}
    for k, idx in SUBSETS.items():
        first, last = direct[:, idx].sum(1).T
        out[k] = [_hits(truth, start+first)-base, total-_hits(truth, end-last)]
    return out


def _attribution(truth, al, ao, aq, without):
    """Cross AO and AQ with the *same* layers before/after fixed AO residual removal."""
    p, n, _, bad = _layers(truth, np.column_stack((al, ao, aq, without)))
    base, a, b, removed = bad.T
    changes = {}
    for key, mask in (("lost", base & ~a & b), ("recovered", ~base & a & ~b),
                      ("fresh_new", ~base & ~a & b), ("fresh_repair", base & a & ~b),
                      ("kept_repair", base & ~a & ~b), ("kept_new", ~base & a & b)):
        same = mask & (a != removed)
        changes[key] = dict(n=int(mask.sum())/2, reversed=int(same.sum())/2,
                            positive=len(np.unique(p[same])), negative=len(np.unique(n[same])))
    changes["net"] = _hits(truth, without)-_hits(truth, ao)
    if sum(changes[k]["n"]*s for k, s in (("lost", -1), ("recovered", 1),
                                          ("fresh_new", -1), ("fresh_repair", 1))) != (
            _hits(truth, aq)-_hits(truth, ao)):
        raise ValueError("AO/AQ layer mismatch")
    return changes


def _split(x):
    return x.reshape(len(x), 2, 4).sum(2)


def _residuals(truth, raw, parts, route):
    ao, aq, al = (raw[k] for k in ("AO", "AQ", "AQbase"))
    old = (parts["AQ"]-parts["AO"])[:, :8].sum(1)
    contributions = np.column_stack((old, _split(route["remove_E"]), route["denominator"].sum(1),
                                     route["U_slope"].sum(1), _split(route["global_angle"]),
                                     _split(route["local_angle"])))
    result = _effects(truth, ao, aq, contributions)
    result["endpoint"] = _ends(truth, ao, aq, np.column_stack((
        old+contributions[:, 3:5].sum(1), contributions[:, 1:3].sum(1), contributions[:, 5:].sum(1))))
    fixed = result["remove_E"] = {}
    angles = result["angle"] = {}
    e, g, f = (route[k] for k in ("remove_E", "global_angle", "local_angle"))
    for key in ("Q", "R", "both", "time", "last", "Q_net_time", "Q_net_last", "R_net_time", "R_net_last"):
        idx = SUBSETS[key]
        without = ao+e[:, idx].sum(1)
        if key in ("Q", "R", "both"):
            fixed[key] = _attribution(truth, al, ao, aq, without)
            fixed[key]["endpoint"] = _ends(truth, ao, without, (without-ao)[:, None])
        else:
            fixed[key.replace("_net", "_E")] = dict(net=_hits(truth, without)-_hits(truth, ao))
    for key in ("Q", "R", "both", "time", "last"):
        idx = SUBSETS[key]
        flat = aq-f[:, idx].sum(1)
        zero = flat-g[:, idx].sum(1)
        hits = [_hits(truth, x) for x in (zero, flat, aq)]
        angles[key] = np.diff(hits).tolist()
    return result


def _panel(truth, raw, parts, swaps, uniform, route, present):
    if present.dtype != bool or present.shape != truth.shape or truth.dtype != bool:
        raise ValueError("Invalid AQ support")
    rows, deletion = {}, {}
    equal = {k: raw[k]+(uniform[k]-parts[k][:, 8:]).sum(1) for k in raw}
    for after, before in COMPARISONS:
        start, end = raw[before], raw[after]
        d = parts[after]-parts[before]
        old, new = d[:, :8], d[:, 8:]
        qr = _split(new)
        row = rows[after+"-"+before] = _effects(truth, start, end, np.column_stack((old, qr)))
        row["uniform_net"] = _hits(truth, equal[after])-_hits(truth, equal[before])
        row["endpoints"] = _ends(truth, start, end, np.column_stack((old.sum(1), qr)))
        row["detail"] = _effects(truth, start, end, np.column_stack((old.sum(1), new)))["contributions"]
        if (after, before) in SWAPS:
            change = swaps[after]
            row["fixed_input"] = _switch(truth, start, end, change)
            row["fixed_endpoints"] = _endpoint_swaps(truth, start, end, change.sum(1))
            if after in CONTROLS and any(row["fixed_input"]["last"]):
                raise ValueError("Changed AQ terminal inputs")
        if before == "AQbase":
            flips = row["flips"] = _flips(truth, start, end, d, present, tuple(raw[k] for k in CONTROLS))
            for key in ("repair", "new"):
                for field in ("support", "controls"):
                    if sum(v[key]["n"] for v in flips[field].values()) != flips["all"][key]["n"]:
                        raise ValueError("AQ changed-pair partition mismatch")
            if flips["all"]["repair"]["n"]-flips["all"]["new"]["n"] != row["net"]:
                raise ValueError("AQ changed pairs do not close")
    aq, added = raw["AQ"], parts["AQ"][:, 8:]
    fixed = {k: _hits(truth, aq-added[:, idx].sum(1))-_hits(truth, aq) for k, idx in SUBSETS.items()}
    for name, k in zip(DELETIONS, ("Q", "R", "both"), strict=True):
        piece = added[:, SUBSETS[k]].sum(1)
        d = deletion[name] = _overlap(truth, aq, aq-piece, raw[name])
        expected = -rows["AQ-AQbase"]["net"] if name == "AQbase" else rows[name+"-AQ"]["net"]
        if d["fixed"] != fixed[k] or d["refit"] != expected:
            raise ValueError("AQ deletion mismatch")
    route_result = _residuals(truth, raw, parts, route)
    if (route_result["net"] != rows["AQ-AO"]["net"]
            or route_result["angle"]["both"][1] != -rows["AQflat-AQ"]["fixed_input"]["both"][0]):
        raise ValueError("AQ route or angle mismatch")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), comparisons=rows, deletion=deletion,
                fixed_drop=fixed, route=route_result)


def _check_support(row, history, i, pool):
    for k in SUPPORT:
        previous = history[pool][k]["folds"][i]
        cur = row["comparisons"]["AQ-AQbase"]["flips"]["support"][k]
        if (any(cur[key] != previous[key] for key in ("positive", "negative", "pairs"))
                or cur["repair"]["n"] != previous["vs_al"]["fixed"]
                or cur["new"]["n"] != previous["vs_al"]["added"]):
            raise ValueError("AQ historical support mismatch")


def audit():
    public, history = _read("passage_cases"), _read("passage_history")
    params, enough, geometry = _inputs()
    y, fold = params[:2]
    checks, groups = [], {k: [] for k in PANELS}
    for i in FOLDS:
        scores, prob, views, check = _replay(i, *params)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks, eligible = _masks(labels), enough[fold == i]
        masks["HYP_no_STTC_other"] = ("HYP", masks["HYP_no_STTC"][1] &
                                      (~labels[:, 4] | ~masks["HYP_no_STTC_01"][1]))
        for key, cell in cases._strata(labels, scores).items():
            ref = public["hyp_no_sttc_by_positive"][key]["folds"][i]
            if any(ref[k] != v for k, v in cell.items()):
                raise ValueError("AQ positive stratum drift")
        for group in PANELS:
            target, use = masks[group.removesuffix("_both")]
            if group.endswith("_both"):
                use = use & eligible
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AQ ranking bitmap drift")
            subset = [{k: obj[use, j] for k, obj in view.items()} for view in views]
            row = _panel(truth, *subset, eligible[use])
            if group in ("HYP_no_STTC", "HYP_no_STTC_01"):
                _check_support(row, history, i, "by_support" if group.endswith("01") else "by_support_all")
            if group.endswith("_both") and group.startswith("HYP_"):
                key = {"HYP_no_STTC_both": "by_support_all", "HYP_no_STTC_01_both": "by_support",
                       "HYP_no_STTC_other_both": "by_support_other"}[group]
                cell = history[key]["11"]["folds"][i]
                if (row["pairs"] != cell["pairs"] or row["comparisons"]["AQ-AQbase"]["net"] != cell["vs_al"]["net"]
                        or row["comparisons"]["AQq-AQ"]["net"] != cell["drop_r"]["net"]):
                    raise ValueError("AQ both-supported cell drift")
            groups[group].append(row)
        print("AQ", i, [r[-1]["comparisons"]["AQ-AO"]["net"] for r in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), detail=list(DETAIL),
                route_terms=list(ROUTE), geometry=geometry, supported=int(enough.sum()),
                partitions=checks, groups=groups, definitions=dict(
                    direction="End minus start. Net half-tie repairs. Contributions average insertion orders. "
                              "For detail use old combined followed by all eight physical components.",
                    groups="Both endpoints meet the named condition. HYP suffix bits are MI,CD of positives. "
                           "Other omits 01. Suffix both also requires at least five beats at both ends.",
                    detail="Return, net for AQ. U, E for AO in the same slots. Last is the entire terminal row.",
                    geometry="Energy and squared difference from AQ by detail. Percentiles 5,50,95 on supported "
                             "records of terminal g across leads, AO/AQ denominators and AQ/AO final lengths.",
                    fixed_input="Start head, end head. Change only named inputs, leaving other inputs native. "
                                "AO and AQ slots have different meanings. No new head.",
                    route="AO to AQ via unrotated [U,0]. Remove E at AO scale and slopes. Average both orders "
                          "of changing divisor and U slope. Rotate under AQ head, first by global g then local f. "
                          "Endpoint order is old plus U slope and divisor, E removal, rotations.",
                    remove_E="Fixed AO. Keep the AO divisor. Lost and recovered are AO repairs and errors vs AL "
                             "reversed by AQ. Fresh are changes where AO agrees with AL. Reversed counts layers "
                             "also changed from AO by the specified residual removal, with distinct endpoint counts.",
                    angle="Fixed AQ. Sequential net changes from zero angle to global g, then local f. "
                          "Unchanged parts retain AQ angles.",
                    endpoints="Positive then negative. Old,Q,R on each end. Training means as reference. "
                              "Order averages depend on grouping.",
                    uniform_net="Nonzero final lengths set to each head's side-specific training nonzero mean.",
                    flips="AL to AQ. Sums in start, first eight terms, detail, end order. Opposite counts opposing "
                          "old and added changes. Control bits are AQflat and AQshift also flipping from AL. "
                          "Support bits are positive and negative at least five beats.",
                    deletion="AQ to AQr, AQq, AQbase. Fixed subtracts Q, R or both. Refit uses archived heads. "
                             "Overlaps list repairs then new errors. Single-channel drops have no refitted head.",
                    sharing="STTC, HYP. First eight terms in order. With_kept adds retained Q or R last. "
                            "RMS before and after old-score substitution on held rows."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aq_margins", audit())
