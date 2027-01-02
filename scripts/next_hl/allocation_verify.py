"""Independent AP replay from grouped-fit voltages by explicit held-beat deletion."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design, warp_verify
from .alignment_verify import SAMPLE, TOL
from .c_cube import publish
from .innovation_verify import _predict
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AP=672, APabs=672, APsort=672, APbase=336, APq=528, APr=480, APoff=0)
CONTROLS = ("APabs", "APsort")
ADJUSTED = ("AP", *CONTROLS)
SIDES = ("Q", "R")
SLICES = (slice(336, 528), slice(528, 672))
IDENTITIES = ("registration", "beta", "equation", "prediction", "median", "expectation",
              "row_margin", "column_margin", "channels", "sort", "products", "energy", "statistics")
CHECKS = (*WIDTHS, "voltage_q", "voltage_r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "fallback", "norm", "target", "actual", "delta2",
              "prediction2", "allocation2", "prediction_norm", "allocation_norm", "row_error", "column_error")
NEAR_ZERO = 1.e-8  # Descriptive check on non-fallback L (mV) and unscaled D (dimensionless).
ENERGY = ("beats", "eligible_beats", *STAT_NAMES[3:8], "near_zero_prediction", "near_zero_allocation",
          "max_row_error", "max_column_error", "max_energy_error", "max_prediction_error", "max_allocation_error")


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AP shape")
    error = float(np.max(np.abs(x-y), initial=0.))
    if not error < TOL:
        raise ValueError(f"Independent AP replay failed: {error}")
    return error


def _with_rms(x):
    return np.vstack((x, np.linalg.norm(x, axis=0)/np.sqrt(len(x))))


def _block(x, scale, inf, check):
    """Explicitly delete the held beat and solve augmented least squares by SVD."""
    actual = inf._ao_predict(x) if inf is not None else None
    expected, equation = _predict(x, None if actual is None else actual[0])
    check("equation", equation, 0.)
    beta, predictions = expected[:2]
    p = np.median(predictions, axis=0)
    if actual is not None:
        check("beta", actual[0], beta)
        check("prediction", actual[1], predictions)
        check("median", np.median(actual[1], axis=0), p)

    energy = np.square(p)
    length = np.sqrt(energy.sum())
    fallback = length <= 1.e-10
    h = np.zeros((3, x.shape[1], 12))
    model = np.zeros_like(p)
    if not fallback:
        # Form the independent distribution directly in squared mV.
        model = np.sqrt(energy.sum(1)[:, None]*energy.sum(0)/energy.sum())
        amplitude = np.abs(p)
        d = _with_rms((amplitude-model)/np.hypot(np.hypot(p, model), .005))
        control = _with_rms(amplitude/np.hypot(p, .005))
        control *= np.sqrt(np.sum(d*d)/np.sum(control*control))
        h[:, :, :6] = np.tanh(_with_rms(p)/scale)
        h[0, :, 6:] = d
        h[1, :, 6:] = control
        h[2, :, 6:] = np.vstack((np.sort(d[:-1], axis=0), d[-1]))
    if inf is not None:
        observed, baseline, norm = inf._ap_channels(p, scale)
        check("expectation", baseline, model)
        check("expectation", norm, length)
        check("channels", observed, h)
        check("sort", observed[0, :, :6], observed[2, :, :6])
        check("sort", np.sort(observed[0, :-1, 6:], axis=0), observed[2, :-1, 6:])
        check("sort", observed[0, -1], observed[2, -1])
    margins = []
    for key, axis in (("row_margin", 1), ("column_margin", 0)):
        observed, wanted = np.square(model).sum(axis), energy.sum(axis)
        check(key, observed, wanted)
        margins.append(np.max(abs(observed-wanted)))

    norms = np.sqrt(np.sum(h*h, axis=(1, 2)))
    codes = h/np.sqrt(2.+2.*norms[:, None, None]**2)
    target = np.sum(codes[0]**2)
    stats = []
    for code, norm in zip(codes, norms, strict=True):
        total = np.sum(code**2)
        u, d = np.split(code, 2, axis=1)
        check("energy", total, target)
        check("energy", np.sum(u*u), np.sum(codes[0, :, :6]**2))
        check("energy", np.sum(d*d), np.sum(codes[0, :, 6:]**2))
        stats.append([len(x), int(fallback), norm, target, total, np.sum((code-codes[0])**2),
                      np.sum(u*u), np.sum(d*d), length, np.linalg.norm(h[0, :, 6:]), *margins])
    return codes.reshape(3, -1), np.array(stats)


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
        x, y = qrs, rep
        products = np.zeros((3, 336))
        stats[..., 0] = k
        stats[..., 1] = k > 0
    else:
        x, y = (warp_verify._interpolate(v, warp_verify._offsets(v)[0]) for v in (qrs, rep))
        q, stats[:, 0] = _block(x, .05, inf, check)
        r, stats[:, 1] = _block(y, .02, inf, check)
        products = np.column_stack((q, r))
    if inf is not None:
        check("products", inf._ap_products(x, y), products)
    if diagnostic is not None:
        check("statistics", diagnostic, stats)
    result = {name: np.r_[base, added] for name, added in zip(ADJUSTED, products, strict=True)}
    result.update(APbase=base, APq=np.r_[base, products[0, :192]],
                  APr=np.r_[base, products[0, 192:]], APoff=np.empty(0))
    return result, errors


def _selected(ids, beats, ac, fallback):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AP support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    special = ids[(beats[ids] < 5) | ~ac[ids] | fallback[ids].any(axis=1)]
    return direct, np.union1d(direct, special), special


def _controls(codes, valid):
    base = codes["AP"][valid, 336:]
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
    """Check per-arm channel energies and the two energy margins on every grouped-fit row."""
    energy = {name: {} for name in ADJUSTED}
    for j, (side, sl) in enumerate(zip(SIDES, SLICES, strict=True)):
        s = stats[ids, :, j]
        k = s[:, 0, 0]
        main = codes["AP"][ids, sl]
        target = np.sum(main**2, axis=1)
        failed = (k > 0) & ((k < 5) | (s[:, 0, 8] <= 1.e-10))
        active = (k >= 5) & ~failed
        if (np.any(s[:, :, 1] != failed[:, None]) or np.any(s[:, :, 10:] >= TOL)
                or not np.isfinite(s).all() or np.any(s < 0.) or s[k < 5, :, 2:].any()):
            raise ValueError("Inconsistent AP fallback, margin or statistics")
        m2 = s[:, 0, 2]**2
        _error(target, np.where(failed, 0., m2/(2*m2+2.)))
        original = main.reshape(len(ids), -1, 12)
        reference = [np.sum(v**2, axis=(1, 2)) for v in np.split(original, 2, axis=2)]
        for i, name in enumerate(ADJUSTED):
            vectors = codes[name][ids, sl]
            if vectors[~active].any():
                raise ValueError("Nonzero AP addition on fallback")
            rows = vectors.reshape(len(ids), -1, 12)
            _error(s[:, i, :3], s[:, 0, :3])
            _error(s[:, i, 8:], s[:, 0, 8:])
            _error(original[:, :, :6], rows[:, :, :6])
            _error(rows[:, -1, 6:], np.linalg.norm(rows[:, :-1, 6:], axis=1)/np.sqrt(rows.shape[1]-1))
            if name == "APsort":
                _error(original[:, -1], rows[:, -1])
                _error(np.sort(original[:, :-1, 6:], axis=1), rows[:, :-1, 6:])
            if name == "APabs" and np.any(rows[:, :, 6:] < 0.):
                raise ValueError("Negative APabs channel")
            actual = np.sum(vectors**2, axis=1)
            d2 = np.sum((vectors-main)**2, axis=1)
            u2, a2 = (np.sum(v**2, axis=(1, 2)) for v in np.split(rows, 2, axis=2))
            _error(s[:, i, 3:8], np.column_stack((target, actual, d2, u2, a2)))
            _error(s[:, i, 9]**2/(2.+2.*m2), a2)
            energy[name][side] = dict(
                beats=int(k.sum()), eligible_beats=int(k[k >= 5].sum()), target=float(target.sum()),
                actual=float(actual.sum()), delta2=float(d2.sum()), prediction2=float(u2.sum()),
                allocation2=float(a2.sum()), near_zero_prediction=int((s[active, i, 8] <= NEAR_ZERO).sum()),
                near_zero_allocation=int((s[active, i, 9] <= NEAR_ZERO).sum()),
                max_row_error=float(s[:, i, 10].max()), max_column_error=float(s[:, i, 11].max()),
                max_energy_error=_error(actual, target), max_prediction_error=_error(u2, reference[0]),
                max_allocation_error=_error(a2, reference[1]))
    return energy


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import allocation_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    fallback = (beats[:, None] >= 5) & (stats[:, 0, :, 1] == 1)
    direct, sample, special = _selected(ids, beats, ac, fallback)
    extra = np.setdiff1d(ids[fallback[ids].any(axis=1) & ac[ids]], direct)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AP"))) as pkg:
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
        base = r["energy"]["AP"][side]
        active = n-r[side.lower()+"_fallback"]
        for name in ADJUSTED:
            b = r["energy"][name][side]
            if (set(b) != set(ENERGY) or not all(np.isfinite(v) and v >= 0 for v in b.values())
                    or any(type(b[k]) is not int or b[k] != before["timing"][side][k] for k in ENERGY[:2])
                    or not 0 < b["target"] <= .5*active+TOL
                    or abs(b["target"]-b["actual"]) >= TOL
                    or any(b[k] >= TOL for k in ENERGY if k.endswith("_error"))
                    or any(type(b[k]) is not int or b[k] > active for k in ENERGY if k.startswith("near_zero_"))
                    or any(abs(b[k]-base[k]) >= TOL for k in ENERGY if k not in (
                        "delta2", "max_energy_error", "max_allocation_error", "max_prediction_error"))
                    or abs(b["prediction2"]+b["allocation2"]-b["actual"]) >= TOL
                    or b["delta2"] > 4*b["allocation2"]+TOL):
                raise ValueError("Inconsistent AP matched channel energy, marginal or perturbation")
            if name == "AP":
                if b["delta2"] or b["max_energy_error"] or b["max_prediction_error"] or b["max_allocation_error"]:
                    raise ValueError("Nonzero AP self difference")
            else:
                distance = r["perturbations"][name][side.lower()+"_rms_distance"]
                if not abs(b["delta2"]-distance**2*r["support"]) < TOL:
                    raise ValueError("AP distance differs from energy account")
    for name, p in r["perturbations"].items():
        q, rep = p["q_rms_distance"], p["r_rms_distance"]
        nq, nr = p["q_changed"], p["r_changed"]
        if (any(type(p[key]) is not int for key in ("q_changed", "r_changed", "changed"))
                or not 0 < nq <= p["changed"] <= n or not 0 < nr <= p["changed"] <= nq+nr
                or nq > n-r["q_fallback"] or nr > n-r["r_fallback"]
                or not 0 < q < np.sqrt(2) or not 0 < rep < np.sqrt(2)
                or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                or abs(q*q + rep*rep - p["rms_distance"]**2) >= TOL):
            raise ValueError("Invalid AP perturbation")
        energy = sum(b["target"] for b in r["energy"]["AP"].values())/r["support"]
        if abs(2*(energy-p["mean_dot"])-p["rms_distance"]**2) >= TOL:
            raise ValueError("AP dot product differs from matched energy")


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
            raise ValueError("Changed AP verification or support")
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
        raise ValueError("Changed AP verification summary")


def audit():
    from . import allocation_design as design, warp_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS or design.CODES != (*ADJUSTED, "APbase")):
        raise ValueError("Different AP widths or diagnostics")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    stats = design.diagnostics(fold)
    np.testing.assert_array_equal(codes["APbase"].view(np.uint64),
                                  warp_design.load((0,), fold)["AL"].view(np.uint64))
    np.testing.assert_array_equal(stats[:, 0, 0, 0], warp_design.diagnostics(fold)[:, 0, 0, 0])
    np.testing.assert_array_equal(stats[:, 0, 0, 0] > 0, supported)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or (width and not np.array_equal(
                    x[:, :336].view(np.uint64), codes["APbase"].view(np.uint64)))):
            raise ValueError("Invalid AP observations, AL prefix or fallback")
    np.testing.assert_array_equal(codes["AP"][:, :528], codes["APq"])
    np.testing.assert_array_equal(codes["AP"][:, 528:], codes["APr"][:, 336:])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AP", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("allocation_verify", report)
    print("AP checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
