"""Independent AR replay from grouped-fit voltages by explicit held-beat deletion."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design, warp_verify
from .alignment_verify import SAMPLE, TOL
from .c_cube import publish
from .innovation_verify import _predict
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AR=672, ARwithin=672, ARshift=672, ARbase=336, ARq=528, ARr=480, ARoff=0)
CONTROLS = ("ARwithin", "ARshift")
ADJUSTED = ("AR", *CONTROLS)
SIDES = ("Q", "R")
SLICES = (slice(336, 528), slice(528, 672))
IDENTITIES = ("registration", "half_registration", "beta", "equation", "prediction", "residual",
              "median", "axes", "orthogonal", "projection", "shift_gram", "ridge_equation",
              "coefficients", "directions", "reconstruction", "channels", "products", "energy",
              "statistics")
CHECKS = (*WIDTHS, "voltage_q", "voltage_r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "fallback", "norm", "target", "actual", "delta2",
              "prediction2", "reconstruction2", "prediction_norm", "reconstruction_norm",
              "raw_prediction2", "raw_reconstruction2")
NEAR_ZERO = 1.e-8  # Descriptive only, on the compressed, unnormalized channels.
ENERGY = ("beats", "eligible_beats", *STAT_NAMES[3:8], *STAT_NAMES[10:], "near_zero_prediction",
          "near_zero_reconstruction", "max_energy_error", "max_shared_error")


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AR shape")
    error = float(np.max(np.abs(x-y), initial=0.))
    if not error < TOL:
        raise ValueError(f"Independent AR replay failed: {error}")
    return error


def _with_rms(x):
    return np.vstack((x, np.linalg.norm(x, axis=0)/np.sqrt(len(x))))


def _medians(x, inf, check, half=False):
    """Register the requested subset in isolation and explicitly omit each held beat."""
    offsets, orthogonal, equation = warp_verify._offsets(x)
    check("orthogonal", orthogonal, 0.)
    check("equation", equation, 0.)
    voltage = warp_verify._interpolate(x, offsets)
    actual = None
    if inf is not None:
        key = "half_registration" if half else "registration"
        observed = inf._al_offsets(x)
        check(key, observed, offsets)
        check(key, inf._al_interpolate(x, observed), voltage)
        actual = inf._ao_predict(voltage)
    expected, equation = _predict(voltage, None if actual is None else actual[0])
    check("equation", equation, 0.)
    beta, pred, residual = expected[:3]
    p, e = np.median(pred, axis=0), np.median(residual, axis=0)
    if actual is not None:
        check("beta", actual[0], beta)
        check("prediction", actual[1], pred)
        check("residual", actual[2], residual)
        pm, em = inf._ar_medians(x)
        check("median", pm, p)
        check("median", em, e)
    return p, e


def _residual(p, e, inf, check):
    """Construct each direction with finite differences and scalar dot products."""
    a, b, v = np.zeros((3, *p.shape))
    for j, column in enumerate(p.T):
        length = np.sqrt(column @ column)
        if length > 1.e-12:
            a[:, j] = column/length
        change = np.diff(column)
        slope = np.r_[change[0], (change[:-1]+change[1:])/2., change[-1]]
        slope -= (slope @ a[:, j])*a[:, j]
        length = np.sqrt(slope @ slope)
        if length > 1.e-12:
            b[:, j] = slope/length
        axes = np.column_stack((a[:, j], b[:, j]))
        v[:, j] = e[:, j]-axes @ (axes.T @ e[:, j])
        check("orthogonal", a[:, j] @ b[:, j], 0.)
        check("orthogonal", v[:, j] @ axes, np.zeros(2))
    if inf is not None:
        u, w, observed = inf._ar_residual(p, e)
        check("axes", u, a)
        check("axes", w, b)
        check("projection", observed, v)
    return v


def _reconstruct(v, inf, check):
    """Use an explicit per-column design and augmented SVD, without forming a Gram to fit."""
    n = v.shape[1]
    fitted = np.zeros((3, 2, n, 6))
    actual = None if inf is None else inf._ar_reconstruct(v)
    for i, name in enumerate(ADJUSTED):
        for half in range(2):
            source = v[half if name == "ARwithin" else 1-half]
            for j in range(6):
                target = v[half, :, j]
                x = source[:, [lead for lead in range(6) if lead != j]]
                if name == "ARshift":
                    shifted = x[(np.arange(n)-n//2) % n]
                    check("shift_gram", shifted.T @ shifted, x.T @ x)
                    x = shifted
                rho = np.sum(x*x)/5 + n*1.e-6
                design = np.vstack((x, np.eye(5)*np.sqrt(rho)))
                beta = np.linalg.lstsq(design, np.r_[target, np.zeros(5)], rcond=None)[0]
                fitted[i, half, :, j] = x @ beta
                solutions = [beta]
                if actual is not None:
                    observed = actual[0][i, half, j]
                    check("coefficients", observed, beta)
                    solutions.append(observed)
                for coeff in solutions:
                    check("ridge_equation", x.T @ (x @ coeff-target), -rho*coeff)
    w = .5*(fitted[:, 0]+fitted[:, 1])
    if actual is not None:
        check("directions", actual[1], fitted)
        check("reconstruction", actual[2], w)
    return w


def _block(x, s, t, inf, check):
    p = _medians(x, inf, check)[0]
    v = []
    for parity in (0, 1):
        subset = x[np.arange(len(x)) % 2 == parity]
        pm, em = _medians(subset, inf, check, half=True)
        v.append(_residual(pm, em, inf, check))
    w = _reconstruct(np.asarray(v), inf, check)
    u = np.tanh(_with_rms(p)/s)
    d = np.array([np.tanh(_with_rms(matrix)/t) for matrix in w])
    if inf is not None:
        check("channels", inf._ar_compress(p, s), u)
        check("channels", inf._ar_compress(w, t), d)
    codes, stats = [], []
    for added, raw in zip(d, w, strict=True):
        h = np.column_stack((u, added)).ravel()
        length = np.linalg.norm(h)
        code = h/np.sqrt(2.+2.*length**2)
        target = length**2/(2.+2.*length**2)
        total = code @ code
        check("energy", total, target)
        codes.append(code)
        left, right = np.hsplit(code.reshape(-1, 12), 2)
        stats.append([len(x), int(length == 0.), length, target, total, np.sum((code-codes[0])**2),
                      np.sum(left**2), np.sum(right**2), np.linalg.norm(u), np.linalg.norm(added),
                      np.sum(p*p), np.sum(raw*raw)])
    return np.array(codes), np.array(stats)


def _reference(qrs, rep, diagnostic=None, inf=None):
    """Repeat AL's registration and predict independently in each aligned segment."""
    k = len(qrs)
    errors = dict.fromkeys(IDENTITIES, 0.)

    def check(key, x, y):
        errors[key] = max(errors[key], _error(x, y))

    previous, old_errors = warp_verify._reference(qrs, rep, inf=inf)
    errors["registration"] = max(old_errors.values())
    base = previous["AL"]
    stats = np.zeros((3, 2, len(STAT_NAMES)))
    if k < 5:
        products = np.zeros((3, 336))
        stats[..., 0] = k
        stats[..., 1] = k > 0
    else:
        q, stats[:, 0] = _block(qrs, .05, .01, inf, check)
        r, stats[:, 1] = _block(rep, .02, .005, inf, check)
        products = np.column_stack((q, r))
    if inf is not None:
        check("products", inf._ar_products(qrs, rep), products)
    if diagnostic is not None:
        check("statistics", diagnostic, stats)
    result = {name: np.r_[base, added] for name, added in zip(ADJUSTED, products, strict=True)}
    result.update(ARbase=base, ARq=np.r_[base, products[0, :192]],
                  ARr=np.r_[base, products[0, 192:]], ARoff=np.empty(0))
    return result, errors


def _selected(ids, beats, ac, fallback):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AR support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    special = ids[(beats[ids] < 5) | ~ac[ids] | fallback[ids].any(axis=1)]
    return direct, np.union1d(direct, special), special


def _controls(codes, valid):
    base = codes["AR"][valid, 336:]
    results = {}
    for name in CONTROLS:
        other = codes[name][valid, 336:]
        diff = base-other
        row = dict(mean_dot=float(np.mean(np.sum(base*other, axis=1))))
        for prefix, block in (("", diff), ("q_", diff[:, :192]), ("r_", diff[:, 192:])):
            size = np.sum(block*block, axis=1)
            row[prefix+"changed"] = int((size > TOL**2).sum())
            row[prefix+"rms_distance"] = float(np.sqrt(size.mean()))
        results[name] = row
    return results


def _diagnostics(stats, codes, ids):
    """Undo each arm's own normalization and compare unnormalized U on every strip."""
    energy = {name: {} for name in ADJUSTED}
    for j, (side, sl) in enumerate(zip(SIDES, SLICES, strict=True)):
        s = stats[ids, :, j]
        k = s[:, 0, 0]
        main = codes["AR"][ids, sl]
        if (not np.isfinite(s).all() or np.any(s < 0.) or s[k < 5, :, 2:].any()
                or np.any(s[:, :, 0] != k[:, None]) or np.any(k % 1)):
            raise ValueError("Inconsistent AR support or statistics")
        shared = None
        for i, name in enumerate(ADJUSTED):
            vectors = codes[name][ids, sl]
            actual = np.sum(vectors**2, axis=1)
            failed = (k > 0) & ((k < 5) | (actual == 0.))
            if (np.any(s[:, i, 1] != failed) or vectors[k < 5].any()
                    or np.any(actual >= .5) or np.any(vectors[:, -12:] < 0.)):
                raise ValueError("Invalid AR fallback, energy or terminal RMS")
            active = (k >= 5) & ~failed
            target = s[:, i, 2]**2/(2.*s[:, i, 2]**2+2.)
            d2 = np.sum((vectors-main)**2, axis=1)
            rows = vectors.reshape(len(ids), -1, 12)
            pred, rec = np.split(rows, 2, axis=2)
            p2, w2 = (np.sum(v*v, axis=(1, 2)) for v in (pred, rec))
            _error(s[:, i, 3:8], np.column_stack((target, actual, d2, p2, w2)))
            # The inverse scale comes from the measured squared norm alone.
            factor = np.sqrt(2./(1.-2.*actual))
            u, d = (x*factor[:, None, None] for x in (pred, rec))
            if np.any(abs(u) > 1.+TOL) or np.any(abs(d) > 1.+TOL):
                raise ValueError("Invalid AR compressed channel")
            _error(np.linalg.norm(u, axis=(1, 2)), s[:, i, 8])
            _error(np.linalg.norm(d, axis=(1, 2)), s[:, i, 9])
            _error(s[:, i, 10], s[:, 0, 10])
            if shared is None:
                shared = u
            energy[name][side] = dict(
                beats=int(k.sum()), eligible_beats=int(k[k >= 5].sum()), target=float(target.sum()),
                actual=float(actual.sum()), delta2=float(d2.sum()), prediction2=float(p2.sum()),
                reconstruction2=float(w2.sum()), raw_prediction2=float(s[:, i, 10].sum()),
                raw_reconstruction2=float(s[:, i, 11].sum()),
                near_zero_prediction=int((s[active, i, 8] <= NEAR_ZERO).sum()),
                near_zero_reconstruction=int((s[active, i, 9] <= NEAR_ZERO).sum()),
                max_energy_error=_error(actual, target), max_shared_error=_error(u, shared))
    return energy


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import replicate_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    fallback = (beats[:, None] >= 5) & (stats[..., 1] == 1).any(axis=1)
    direct, sample, special = _selected(ids, beats, ac, fallback)
    extra = np.setdiff1d(ids[fallback[ids].any(axis=1) & ac[ids]], direct)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AR"))) as pkg:
        for j in sample:
            qrs, rep, q = warp_verify._beats(waves[j])
            if len(q) != beats[j] or bool(len(q)) != supported[j]:
                raise ValueError("Different I beat support")
            actual = pkg.inference._al_beats(waves[j])
            for key, x, y in zip(("voltage_q", "voltage_r", "q"), (qrs, rep, q), actual, strict=True):
                errors[key] = max(errors[key], _error(x, y))
            r = np.tanh(rep/.1)
            suffix = (np.r_[np.median(r, axis=0).ravel(), np.median(r*q[:, None], axis=0).ravel()]
                      if len(q) else np.zeros(288))
            errors["Irel"] = max(errors["Irel"], _error(suffix, old[j, -288:]))
            expected, identities = _reference(qrs, rep, stats[j], pkg.inference)
            for key, value in identities.items():
                errors[key] = max(errors[key], value)
            for key, value in expected.items():
                errors[key] = max(errors[key], _error(value, codes[key][j]))
    for name, width in WIDTHS.items():
        with _modules(_compile("inference.py", design.source(name))) as pkg:
            for j in special:
                vector = pkg.inference.features(waves[j], dictionary)
                if (vector.shape != (4310 + width,) or not np.isfinite(vector).all()
                        or (not ac[j] and vector[1895:3671].any())
                        or (not supported[j] and vector[3671:-639].any())):
                    raise ValueError("Inconsistent CPU fallback")
                errors["cpu"] = max(errors["cpu"], _error(vector[3671:-639], codes[name][j]),
                                    _error(vector[-639:], old[j]))
    energy = _diagnostics(stats, codes, ids)
    return dict(outer=i, support=len(valid), missing=len(ids)-len(valid), direct=len(direct),
                short=len(short), ac_missing=int((~ac[ids]).sum()),
                missing_both=int((~ac[ids] & ~supported[ids]).sum()),
                short_ac_missing=int((~ac[short]).sum()), direct_ac_missing=int((~ac[direct]).sum()),
                q_fallback=int(fallback[ids, 0].sum()), r_fallback=int(fallback[ids, 1].sum()),
                fallback=int(fallback[ids].any(axis=1).sum()), extra_fallback=len(extra),
                checked=len(sample), energy=energy, errors=errors,
                perturbations=_controls(codes, valid))


def _check_distances(r, before):
    n = r["support"]-r["short"]
    for side in SIDES:
        base = r["energy"]["AR"][side]
        for name in ADJUSTED:
            b = r["energy"][name][side]
            if (set(b) != set(ENERGY) or not all(np.isfinite(v) and v >= 0 for v in b.values())
                    or any(type(b[k]) is not int or b[k] != before["timing"][side][k] for k in ENERGY[:2])
                    or not 0 < b["target"] <= .5*n+TOL
                    or abs(b["target"]-b["actual"]) >= TOL
                    or any(b[k] >= TOL for k in ENERGY if k.endswith("_error"))
                    or any(type(b[k]) is not int or b[k] > n for k in ENERGY if k.startswith("near_zero_"))
                    or abs(b["raw_prediction2"]-base["raw_prediction2"]) >= TOL
                    or abs(b["prediction2"]+b["reconstruction2"]-b["actual"]) >= TOL
                    or b["delta2"] > (np.sqrt(b["actual"])+np.sqrt(base["actual"]))**2+TOL):
                raise ValueError("Inconsistent AR prediction or reconstruction energy")
            if name == "AR":
                if b["delta2"] or b["max_shared_error"]:
                    raise ValueError("Nonzero AR self difference")
            else:
                distance = r["perturbations"][name][side.lower()+"_rms_distance"]
                if not abs(b["delta2"]-distance**2*r["support"]) < TOL:
                    raise ValueError("AR distance differs from energy account")
    for name, p in r["perturbations"].items():
        q, rep = p["q_rms_distance"], p["r_rms_distance"]
        nq, nr = p["q_changed"], p["r_changed"]
        if (any(type(p[key]) is not int for key in ("q_changed", "r_changed", "changed"))
                or not 0 < nq <= p["changed"] <= n or not 0 < nr <= p["changed"] <= nq+nr
                or not 0 < q < np.sqrt(2) or not 0 < rep < np.sqrt(2)
                or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                or abs(q*q + rep*rep - p["rms_distance"]**2) >= TOL):
            raise ValueError("Invalid AR perturbation")
        total = sum(b["actual"] for arm in ("AR", name) for b in r["energy"][arm].values())
        if abs(total/r["support"]-2*p["mean_dot"]-p["rms_distance"]**2) >= TOL:
            raise ValueError("AR dot product differs from the two measured energies")


def _summary(rows):
    prior = _read("warp_verify")["folds"]
    fixed = ("support", "missing", "direct", "ac_missing", "missing_both",
             "short", "short_ac_missing", "direct_ac_missing")
    counts = (*fixed, "q_fallback", "r_fallback", "fallback", "extra_fallback", "checked")
    for i, r, before in zip(FOLDS, rows, prior, strict=True):
        base_count = (r["missing"] + r["short"] + r["ac_missing"] + r["direct"]
                      - r["missing_both"] - r["short_ac_missing"] - r["direct_ac_missing"])
        n = r["support"]-r["short"]
        q, rep, both = r["q_fallback"], r["r_fallback"], r["fallback"]
        if (r["outer"] != i or before["outer"] != i or any(r[k] != before[k] for k in fixed)
                or base_count != before["checked"]-before["extra_fallback"] or r["direct"] != SAMPLE
                or any(type(r[k]) is not int or r[k] < 0 for k in counts)
                or not max(q, rep) <= both <= min(n, q+rep)
                or not 0 <= both-r["extra_fallback"] <= base_count-r["short"]-r["missing"]
                or r["checked"] != base_count+r["extra_fallback"]
                or r["checked"] > r["support"]+r["missing"]
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["perturbations"]) != set(CONTROLS) or set(r["energy"]) != set(ADJUSTED)
                or any(set(sides) != set(SIDES) for sides in r["energy"].values())):
            raise ValueError("Changed AR verification or support")
        _check_distances(r, before)
    totals = {k: sum(r[k] for r in rows) for k in counts}
    if totals["support"]+totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    energy = {}
    for name in ADJUSTED:
        energy[name] = {}
        for side in SIDES:
            pieces = [r["energy"][name][side] for r in rows]
            energy[name][side] = {k: (max if k.startswith("max_") else sum)(b[k] for b in pieces)
                                  for k in ENERGY}
    maximum = max(max(r["errors"].values()) for r in rows)
    worst = max(v for pair in energy.values() for b in pair.values() for k, v in b.items() if k.endswith("_error"))
    return dict(**totals, near_zero_threshold=NEAR_ZERO, energy=energy, max_error=max(maximum, worst))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AR verification summary")


def audit():
    from . import replicate_design as design, warp_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS or design.CODES != (*ADJUSTED, "ARbase")):
        raise ValueError("Different AR widths or diagnostics")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    stats = np.empty((len(fold), 3, 2, len(STAT_NAMES)))
    supported, codes = design._read(fold, codes=True, diagnostics=stats)
    np.testing.assert_array_equal(codes["ARbase"].view(np.uint64),
                                  warp_design.load((0,), fold)["AL"].view(np.uint64))
    np.testing.assert_array_equal(stats[:, 0, 0, 0], warp_design.diagnostics(fold)[:, 0, 0, 0])
    np.testing.assert_array_equal(stats[:, 0, 0, 0] > 0, supported)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or (width and not np.array_equal(
                    x[:, :336].view(np.uint64), codes["ARbase"].view(np.uint64)))):
            raise ValueError("Invalid AR observations, AL prefix or fallback")
    np.testing.assert_array_equal(codes["AR"][:, :528], codes["ARq"])
    np.testing.assert_array_equal(codes["AR"][:, 528:], codes["ARr"][:, 336:])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AR", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("replicate_verify", report)
    print("AR checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
