"""Account for held-out AO margins using the existing grouped-fit grids only."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import innovation, innovation_cases as cases, innovation_fit as fit, nested, observe, warp
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import _masks
from .aj_margins_projection import TARGETS, _coordinates
from .ak_margins import _center, _sharing
from .am_margins import FULL, SIDES, TERMS, _factors
from .an_margins import BASE, _overlap
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


CONTROLS = ("AOshift", "AOsort")
DELETIONS = ("AOr", "AOq", "AObase")
COMPARISONS = (("AO", "AObase"), ("AOq", "AO"), ("AOr", "AO"),
               ("AOshift", "AO"), ("AOsort", "AO"))
GROUPS = ("STTC_MI", "HYP_no_STTC", *("HYP_no_STTC_"+k for k in cases.STRATA))
CHANNELS = ("Q_P", "Q_E", "R_P", "R_E")
DETAIL = tuple(k+"_"+kind for k in CHANNELS for kind in ("time", "rms"))
COLUMNS = tuple(a[rows, c:c+6].ravel() for a in (FULL[s].reshape(-1, 12) for s in SIDES)
                for c in (0, 6) for rows in (slice(None, -1), slice(-1, None)))
SUBSETS = dict(Q=(0, 1, 2, 3), R=(4, 5, 6, 7), P=(0, 1, 4, 5), E=(2, 3, 6, 7),
               time=(0, 2, 4, 6), rms=(1, 3, 5, 7), both=tuple(range(8)))
SUBSETS.update({k: (2*j, 2*j+1) for j, k in enumerate(CHANNELS)})
SUPPORT = ("00", "01", "10", "11")


def _error(x):
    err = float(np.max(abs(x)))
    if not err < ATOL:
        raise ValueError("AO score or input identity failed")
    return err


def _geometry(blocks, stats):
    """Energy and perturbation on each physical subset, before application of the head."""
    x = blocks["AO"][:, 336:]
    lengths = np.column_stack([np.linalg.norm(x[:, s], axis=1) for s in SIDES])
    beats = stats[:, 0, 0, 0]
    if not np.array_equal(lengths > 0, (beats[:, None] >= 5) & (stats[:, 0, :, 1] == 0)):
        raise ValueError("AO beat support differs from nonzero blocks")
    rows = {}
    for j, name in enumerate(("AO", *CONTROLS)):
        a = blocks[name][:, 336:]
        if not np.array_equal(blocks[name][:, :336], blocks["AObase"]):
            raise ValueError("Changed AL prefix")
        d = a-x
        size = np.array([np.sum(a[:, idx]**2) for idx in COLUMNS])
        change = np.array([np.sum(d[:, idx]**2) for idx in COLUMNS])
        if name == "AOsort" and change[[0, 1, 3, 4, 5, 7]].any():
            raise ValueError("AOsort changed predictions or RMS")
        errors = [_error(np.linalg.norm(a[:, s], axis=1)-lengths[:, k]) for k, s in enumerate(SIDES)]
        for k, s in enumerate(SIDES):
            _error(np.sum(d[:, s]**2, axis=1)-stats[:, j, k, 5])
        rows[name] = dict(energy=size.tolist(), delta2=change.tolist(), length_error=max(errors))
    return lengths, rows


def _weights(name, w, scale):
    """Align the physical columns at Q and R. Deleted coefficients are exactly zero."""
    layout = fit.solver.LAYOUT[name]
    if (w.shape != (4310+len(layout), 2) or w[2711:3671].any() or not np.isfinite(w).all()
            or not np.array_equal(layout[:336], FULL)):
        raise ValueError("AO physical layout or MI-only mask drift")
    old = np.vstack((w[:2711], w[-639:]))
    if scale.shape != (3350,) or old[scale == 0].any():
        raise ValueError("Invalid AO constant-column coefficient or scale")
    beta = np.divide(old, scale[:, None], out=np.zeros_like(old), where=scale[:, None] > 0)
    extra = np.zeros((336, 2))
    extra[layout[336:]-336] = w[4007:-639]
    return np.vstack((beta, w[3671:4007])), extra


def _parts(x, w):
    if x.ndim != 2 or x.shape[1] != 336 or w.shape != (336, 2):
        raise ValueError("Invalid AO projection layout")
    return np.stack([x[:, s] @ w[s] for s in COLUMNS], axis=2)


def _replay(i, y, fold, h, support, blocks, lengths, locks):
    held, valid = (i,), fold == i
    train = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    prior = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    stamp = fit._reference(held, fold, prior, missing)[-1]
    heads, saved = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    scores, prob = _load(cases.MODELS, i, y[valid].shape, locks)
    al = _load(("AL",), i, y[valid].shape, locks)[0][0]
    errors = dict(raw=0., centered=0., intercept=0., swap=0.,
                  base=_error(al-scores[cases.MODELS.index("AObase")]))
    old_mean = np.concatenate([v[train].mean(0) for v in (t, f, z, h, blocks["AObase"])])
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    x = np.column_stack((x, _center(blocks["AObase"], train)))
    means, factors = _factors(lengths, train)
    ratio = np.repeat(factors, 4, axis=1)[:, None]
    j, mean = fit.GRID.index(CELL), y[train][:, TARGETS].mean(0)
    raw, parts, beta, slopes, uniform = {}, {}, {}, {}, {}
    for name in ("AO", *CONTROLS, *DELETIONS):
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
        added = blocks[name if name in CONTROLS else "AO"][:, 336:]
        pieces = _parts(added, slopes[name])
        parts[name] = np.concatenate((base, _center(pieces, train)), axis=2)
        uniform[name] = _center(pieces*ratio, train)[valid]
        offset = old_mean @ np.vstack((w[:2711], w[-639:], w[3671:4007])) + bias[j, list(TARGETS)]
        errors["raw"] = max(errors["raw"], _error(base[valid].sum(2)+pieces[valid].sum(2)+offset-raw[name]))
        errors["intercept"] = max(errors["intercept"], _error(offset+pieces[train].mean(0).sum(1)-mean))
        errors["centered"] = max(errors["centered"], _error(parts[name][valid].sum(2)+mean-raw[name]))

    shared, swaps = {}, {}
    for end, start in COMPARISONS:
        delta, b = parts[end]-parts[start], beta[end]-beta[start]
        row = shared[end+"-"+start] = _sharing(delta[:, :, :8], delta[:, :, 8:], train, valid, x, b)
        if end in ("AOq", "AOr"):
            # Count the retained AO side as part of the old design in this second check.
            kept = int(end == "AOr")
            side = SIDES[kept]
            design = np.column_stack((x, _center(blocks["AO"][:, 336:][:, side], train)))
            weights = np.vstack((b, (slopes[end]-slopes[start])[side]))
            qr = delta[:, :, 8:].reshape(len(y), 2, 2, 4).sum(3)
            old = np.concatenate((delta[:, :, :8], qr[:, :, [kept]]), axis=2)
            row["with_kept"] = _sharing(old, qr[:, :, [1-kept]], train, valid, design, weights)
            del design
        if end in CONTROLS:
            a, c = (blocks[k][:, 336:] for k in (end, start))
            change = np.stack([_parts(a-c, slopes[k]) for k in (end, start)], axis=-1)
            direct = _center(change, train)[valid]
            constant = _center(change*ratio[..., None], train)[valid]
            swaps[end] = np.stack((direct, constant), axis=-1)
            slope = _parts(.5*(a+c), slopes[end]-slopes[start])
            errors["swap"] = max(errors["swap"], _error(_center(slope, train)[valid]
                                 +direct.mean(-1)-delta[valid, :, 8:]),
                                 _error(_center(slope*ratio, train)[valid]
                                 +constant.mean(-1)-uniform[end]+uniform[start]))
    check = dict(outer=i, train=len(train), held=int(valid.sum()), missing_i=int((~support & valid).sum()),
                 missing_ac=int((missing & valid).sum()), mean_length=means.tolist(), errors=errors, sharing=shared)
    return scores, prob, raw, {k: v[valid] for k, v in parts.items()}, swaps, uniform, check


def _switch(truth, start, end, direct):
    """Change the chosen inputs under each head, leaving that head's other inputs intact."""
    out = {}
    for k, idx in SUBSETS.items():
        a, b = direct[:, idx].sum(1).T
        out[k] = [_hits(truth, end)-_hits(truth, end-a), _hits(truth, start+b)-_hits(truth, start)]
    return out


def _flips(truth, start, end, delta, present, controls=None):
    """Keep both layers of every changed pair aligned with controls and support."""
    other = (start, end) if controls is None else controls
    p, n, _, bad = _layers(truth, np.column_stack((start, end, *other)))
    changed = bad[:, 0] != bad[:, 1]
    p, n, bad = p[changed], n[changed], bad[changed]
    scores = np.column_stack((start, delta, end))
    gaps = scores[p]-scores[n]
    np.testing.assert_allclose(gaps[:, :-1].sum(1), gaps[:, -1], atol=ATOL, rtol=0)
    old, added = gaps[:, 1:9].sum(1), gaps[:, 9:-1].sum(1)
    side = 2*present[p]+present[n]

    def summarize(use):
        row = {}
        for key, loss in (("repair", False), ("new", True)):
            mask = use & (bad[:, 1] == loss)
            row[key] = dict(n=int(mask.sum())/2, pos=len(np.unique(p[mask])), neg=len(np.unique(n[mask])),
                            sums=(gaps[mask].sum(0)/2).tolist(),
                            opposite=int(np.sum(mask & (old*added < 0)))/2)
        return row

    result = dict(all=summarize(np.ones(len(p), dtype=bool)))
    if controls is not None:
        code = 2*(bad[:, 2] == bad[:, 1])+(bad[:, 3] == bad[:, 1])
        result["controls"] = {k: summarize(code == j) for j, k in enumerate(SUPPORT)}
    by = result["support"] = {}
    for j, k in enumerate(SUPPORT):
        pos = int(np.sum(truth & (present == (k[0] == "1"))))
        neg = int(np.sum(~truth & (present == (k[1] == "1"))))
        by[k] = dict(positive=pos, negative=neg, pairs=pos*neg, **summarize(side == j))
    return result


def _panel(truth, raw, parts, swaps, uniform, present):
    if present.dtype != bool or present.shape != truth.shape:
        raise ValueError("Invalid AO beat support")
    rows, deletion = {}, {}
    equal = {k: raw[k]+(uniform[k]-parts[k][:, 8:]).sum(1) for k in raw}
    for after, before in COMPARISONS:
        start, end = raw[before], raw[after]
        d = parts[after]-parts[before]
        old, new = d[:, :8], d[:, 8:]
        qr = new.reshape(len(truth), 2, 4).sum(2)
        row = rows[after+"-"+before] = _effects(truth, start, end, np.column_stack((old, qr)))
        row["uniform_net"] = _hits(truth, equal[after])-_hits(truth, equal[before])
        if after in CONTROLS:
            direct, constant = np.moveaxis(swaps[after], -1, 0)
            row["fixed_input"] = _switch(truth, start, end, direct)
            row["fixed_uniform"] = _switch(truth, equal[before], equal[after], constant)
        if after in ("AO", "AOq"):
            for name, values in (("channel", new.reshape(len(truth), 4, 2).sum(2)), ("detail", new)):
                row[name] = _effects(truth, start, end, np.column_stack((old.sum(1), values)))["contributions"]
            controls = tuple(raw[k] for k in CONTROLS) if after == "AO" else None
            flips = row["flips"] = _flips(truth, start, end, d, present, controls)
            for key in ("repair", "new"):
                for field in ("support", "controls"):
                    if field in flips and sum(v[key]["n"] for v in flips[field].values()) != flips["all"][key]["n"]:
                        raise ValueError("AO flip partition mismatch")
            if flips["all"]["repair"]["n"]-flips["all"]["new"]["n"] != row["net"]:
                raise ValueError("AO flips do not close")
    ao, added = raw["AO"], parts["AO"][:, 8:]
    fixed = {k: _hits(truth, ao-added[:, idx].sum(1))-_hits(truth, ao) for k, idx in SUBSETS.items()}
    for name, k in zip(DELETIONS, ("Q", "R", "both"), strict=True):
        piece = added[:, SUBSETS[k]].sum(1)
        d = deletion[name] = _overlap(truth, ao, ao-piece, raw[name])
        expected = -rows["AO-AObase"]["net"] if name == "AObase" else rows[name+"-AO"]["net"]
        if d["fixed"] != fixed[k] or d["refit"] != expected:
            raise ValueError("AO deletion sign mismatch")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), comparisons=rows, deletion=deletion, fixed_drop=fixed)


def _check_support(row, history, i):
    for k in SUPPORT:
        prior = history["by_support"][k]["folds"][i]
        for comparison, step in (("AO-AObase", "vs_al"), ("AOq-AO", "drop_r")):
            cur = row["comparisons"][comparison]["flips"]["support"][k]
            if (any(cur[key] != prior[key] for key in ("positive", "negative", "pairs"))
                    or cur["repair"]["n"] != prior[step]["fixed"] or cur["new"]["n"] != prior[step]["added"]):
                raise ValueError("AO historical support mismatch")


def audit():
    locks = {**warp.locked(), **innovation.locked()}
    if any(tuple(r["chosen"]) != CELL for k in ("AC", "AL", *fit.NAMES) for r in locks[k]):
        raise ValueError("Unexpected AO grid selection")
    public, history = _read("innovation_cases"), _read("innovation_history")
    y, fold, h = fit._inputs()
    stats = np.empty((len(fold), 3, 2, len(fit.design.STATS)))
    support, blocks = fit.design._read(fold, codes=True, diagnostics=stats)
    lengths, geometry = _geometry(blocks, stats)
    beats = stats[:, 0, 0, 0]
    checks, groups = [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, prob, raw, parts, swaps, uniform, check = _replay(i, y, fold, h, support, blocks, lengths, locks)
        checks.append(check)
        labels = y[fold == i].astype(bool)
        masks = _masks(labels)
        for key, cell in cases._strata(labels, scores).items():
            prior = public["hyp_no_sttc_by_positive"][key]["folds"][i]
            if any(prior[k] != v for k, v in cell.items()):
                raise ValueError("AO positive stratum drift")
        for group in GROUPS:
            target, use = masks[group]
            c = cases.CLASSES.index(target)
            j = TARGETS.index(c)
            truth = labels[use, c]
            if group in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][group]["patterns"][i]):
                raise ValueError("AO ranking bitmap drift")
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, swaps, uniform)]
            row = _panel(truth, *views, beats[fold == i][use] >= 5)
            if group == "HYP_no_STTC_01":
                _check_support(row, history, i)
            groups[group].append(row)
        print("AO", i, [r[-1]["deletion"]["AOq"]["refit"] for r in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), terms=list(TERMS), channels=list(CHANNELS),
                detail=list(DETAIL), geometry=geometry, supported=int((beats >= 5).sum()),
                partitions=checks, groups=groups, definitions=dict(
                    comparisons="End minus start. Net repairs with half ties. Equal insertion-order averages "
                                "in pair units for ten terms, or one old term followed by channels or detail.",
                    groups="Both endpoints restricted. HYP suffix bits select MI,CD of positives only.",
                    detail="Q or R, prediction P or residual E, time rows or final RMS row after compression.",
                    geometry="Squared lengths and squared differences to AO summed by detail over all fit rows.",
                    fixed_input="AO to control. Switch just the named inputs with end, then start slopes. "
                                "Others stay at that head's own inputs. Uniform sets nonzero Q and R lengths "
                                "to their separate training means. Missing stays zero.",
                    flips="Actual changes only. Half-pair gap sums in start, first eight terms, detail, end "
                          "order. Opposite counts opposing old and added changes. Pos and neg count unique "
                          "endpoints within each row, including ties.",
                    controls="On AO vs AObase flips, bits mean AOshift, AOsort also reverse that half-pair.",
                    support="Positive then negative has at least five beats. Denominators include unchanged pairs.",
                    deletion="AO to AOr, AOq or AObase. Fixed subtracts Q, R or both from AO. Refit reads "
                             "existing heads. Overlap lists repairs then new errors. Fixed_drop also separates P,E.",
                    sharing="STTC, HYP. First eight terms in order. With_kept adds the retained side last. "
                            "RMS before and after substitution evaluated on held rows."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ao_margins", audit())
