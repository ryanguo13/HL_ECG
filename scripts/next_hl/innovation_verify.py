"""Independent AO replay from grouped-fit voltages by explicit held-beat deletion."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design, warp_verify
from .alignment_verify import SAMPLE, TOL
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AO=672, AOshift=672, AOsort=672, AObase=336, AOq=528, AOr=480, AOoff=0)
CONTROLS = ("AOshift", "AOsort")
ADJUSTED = ("AO", *CONTROLS)
SIDES = ("Q", "R")
SLICES = (slice(336, 528), slice(528, 672))
IDENTITIES = ("registration", "beta", "equation", "prediction", "residual",
              "shift_prediction", "shift_residual", "reconstruction", "sort",
              "products", "energy", "statistics")
CHECKS = (*WIDTHS, "voltage_q", "voltage_r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "fallback", "norm", "target", "actual", "delta2",
              "prediction2", "residual2", "prediction_mv2", "residual_mv2")
ENERGY = ("beats", "eligible_beats", *STAT_NAMES[3:], "max_energy_error")


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AO shape")
    error = float(np.max(np.abs(x-y), initial=0.))
    if not error < TOL:
        raise ValueError(f"Independent AO replay failed: {error}")
    return error


def _predict(voltage, actual=None):
    """Explicitly omit each held beat and solve augmented least squares by SVD."""
    k, n, _ = voltage.shape
    d = voltage[:, 1:]-voltage[:, :-1]
    beta = np.empty((k, 6, 7))
    p, shifted = np.empty((2, k, n-1, 6))
    residual = 0.
    for i in range(k):
        training = d[np.arange(k) != i].reshape(-1, 12)
        for j, lead in enumerate(range(6, 12)):
            cols = [c for c in (0, 1, 6, 7, 8, 9, 10, 11) if c != lead]
            a, b = training[:, cols], training[:, lead]
            rho = np.sum(a*a)/700 + len(a)*.005**2
            augmented = np.vstack((a, np.eye(7)*np.sqrt(rho)))
            beta[i, j] = np.linalg.lstsq(augmented, np.r_[b, np.zeros(7)], rcond=None)[0]
            for solution in ((beta[i, j],) if actual is None else (beta[i, j], actual[i, j])):
                residual = max(residual, _error(a.T@(a@solution-b), -rho*solution))
            p[i, :, j] = d[i][:, cols] @ beta[i, j]
            shifted[i, :, j] = d[(i+1) % k][:, cols] @ beta[i, j]
    y = d[:, :, 6:]
    return (beta, p, y-p, shifted, y-shifted), residual


def _channel(values, scale, ordered=False):
    median = np.median(values, axis=0)
    rms = np.linalg.norm(median, axis=0)/np.sqrt(len(median))
    if ordered:
        median.sort(axis=0)
    return np.tanh(np.vstack((median, rms))/scale)


def _block(x, scales, inf, check):
    actual = inf._ao_predict(x) if inf is not None else None
    expected, equation = _predict(x, actual[0] if actual is not None else None)
    check("equation", equation, 0.)
    if actual is not None:
        keys = ("beta", "prediction", "residual", "shift_prediction", "shift_residual")
        for key, observed, reference in zip(keys, actual, expected, strict=True):
            check(key, observed, reference)
        for p, e in (actual[1:3], actual[3:5]):
            check("reconstruction", p+e, np.diff(x[:, :, 6:], axis=1))
    _, p, e, sp, se = expected
    rows, powers = [], []
    for i, (prediction, error) in enumerate(((p, e), (sp, se), (p, e))):
        check("reconstruction", prediction+error, x[:, 1:, 6:]-x[:, :-1, 6:])
        predicted = _channel(prediction, scales[0])
        innovation = _channel(error, scales[1], ordered=i == 2)
        rows.append(np.column_stack((predicted, innovation)))
        powers.append((np.sum(prediction**2), np.sum(error**2)))
    h = np.stack(rows)
    check("sort", h[0, :, :6], h[2, :, :6])
    check("sort", np.sort(h[0, :-1, 6:], axis=0), h[2, :-1, 6:])
    check("sort", h[0, -1], h[2, -1])
    norms = [np.sqrt(np.sum(v*v)) for v in h]
    fallback = min(norms[:2]) <= 1.e-10
    target = 0. if fallback else norms[0]**2/(2.+2.*norms[0]**2)
    codes = np.zeros_like(h)
    if not fallback:
        codes[[0, 2]] = h[[0, 2]]*np.sqrt(target)/norms[0]
        codes[1] = h[1]*np.sqrt(target)/norms[1]
    stats = []
    for code, norm, power in zip(codes, norms, powers, strict=True):
        energy = np.sum(code**2)
        check("energy", energy, target)
        stats.append([len(x), int(fallback), norm, target, energy, np.sum((code-codes[0])**2),
                      np.sum(code[:, :6]**2), np.sum(code[:, 6:]**2), *power])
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
        q, stats[:, 0] = _block(x, (.05, .01), inf, check)
        r, stats[:, 1] = _block(y, (.02, .005), inf, check)
        products = np.column_stack((q, r))
    if inf is not None:
        check("products", inf._ao_products(x, y), products)
    if diagnostic is not None:
        check("statistics", diagnostic, stats)
    result = {name: np.r_[base, added] for name, added in zip(ADJUSTED, products, strict=True)}
    result.update(AObase=base, AOq=np.r_[base, products[0, :192]],
                  AOr=np.r_[base, products[0, 192:]], AOoff=np.empty(0))
    return result, errors


def _selected(ids, beats, ac, fallback):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AO support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    special = ids[(beats[ids] < 5) | ~ac[ids] | fallback[ids].any(axis=1)]
    return direct, np.union1d(direct, special), special


def _controls(codes, valid):
    base = codes["AO"][valid, 336:]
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
    """Recompute block, channel and displacement energies on every grouped-fit row."""
    energy = {name: {} for name in ADJUSTED}
    for j, (side, sl) in enumerate(zip(SIDES, SLICES, strict=True)):
        s = stats[ids, :, j]
        k = s[:, 0, 0]
        main = codes["AO"][ids, sl]
        target = np.sum(main**2, axis=1)
        failed = (k > 0) & ((k < 5) | (np.min(s[:, :2, 2], axis=1) <= 1.e-10))
        if np.any(s[:, :, 1] != failed[:, None]):
            raise ValueError("Inconsistent AO fallback")
        m2 = s[:, 0, 2]**2
        _error(target, np.where(failed, 0., m2/(2*m2+2.)))
        _error(s[:, 0, 2], s[:, 2, 2])
        _error(s[:, 0, 6:], s[:, 2, 6:])
        original = main.reshape(len(ids), -1, 12)
        for i, name in enumerate(ADJUSTED):
            vectors = codes[name][ids, sl]
            if vectors[(k < 5) | failed].any():
                raise ValueError("Nonzero AO addition on fallback")
            rows = vectors.reshape(len(ids), -1, 12)
            if name == "AOsort":
                _error(original[:, :, :6], rows[:, :, :6])
                _error(original[:, -1], rows[:, -1])
                _error(np.sort(original[:, :-1, 6:], axis=1), rows[:, :-1, 6:])
            actual = np.sum(vectors**2, axis=1)
            d2 = np.sum((vectors-main)**2, axis=1)
            p2, e2 = (np.sum(v**2, axis=(1, 2)) for v in np.split(rows, 2, axis=2))
            _error(s[:, i, 3:8], np.column_stack((target, actual, d2, p2, e2)))
            energy[name][side] = dict(beats=int(k.sum()), eligible_beats=int(k[k >= 5].sum()),
                                      target=float(target.sum()), actual=float(actual.sum()),
                                      delta2=float(d2.sum()), prediction2=float(p2.sum()), residual2=float(e2.sum()),
                                      prediction_mv2=float(s[:, i, 8].sum()), residual_mv2=float(s[:, i, 9].sum()),
                                      max_energy_error=_error(actual, target))
    return energy


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import innovation_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    fallback = (beats[:, None] >= 5) & (stats[:, 0, :, 1] == 1)
    direct, sample, special = _selected(ids, beats, ac, fallback)
    extra = np.setdiff1d(ids[fallback[ids].any(axis=1) & ac[ids]], direct)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AO"))) as pkg:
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
        base = r["energy"]["AO"][side]
        for name in ADJUSTED:
            b = r["energy"][name][side]
            if (set(b) != set(ENERGY) or not all(np.isfinite(v) and v >= 0 for v in b.values())
                    or any(type(b[k]) is not int or b[k] != before["timing"][side][k] for k in ENERGY[:2])
                    or not 0 < b["target"] <= .5*(n-r[side.lower()+"_fallback"])+TOL
                    or abs(b["target"]-base["target"]) >= TOL
                    or abs(b["target"]-b["actual"]) >= TOL or b["max_energy_error"] >= TOL
                    or abs(b["prediction2"]+b["residual2"]-b["actual"]) >= TOL
                    or b["delta2"] > 4*b["target"]+TOL):
                raise ValueError("Inconsistent AO matched energy or perturbation")
            if name == "AOsort" and any(abs(b[k]-base[k]) >= TOL for k in STAT_NAMES[6:]):
                raise ValueError("AOsort changed prediction or residual energy")
            if name == "AO":
                if b["delta2"] or b["max_energy_error"]:
                    raise ValueError("Nonzero AO self difference")
            else:
                distance = r["perturbations"][name][side.lower()+"_rms_distance"]
                if not abs(b["delta2"]-distance**2*r["support"]) < TOL:
                    raise ValueError("AO distance differs from energy account")
    for name, p in r["perturbations"].items():
        q, rep = p["q_rms_distance"], p["r_rms_distance"]
        nq, nr = p["q_changed"], p["r_changed"]
        if (any(type(p[key]) is not int for key in ("q_changed", "r_changed", "changed"))
                or not 0 < nq <= p["changed"] <= n or not 0 < nr <= p["changed"] <= nq+nr
                or nq > n-r["q_fallback"] or nr > n-r["r_fallback"]
                or not 0 < q < np.sqrt(2) or not 0 < rep < np.sqrt(2)
                or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                or abs(q*q + rep*rep - p["rms_distance"]**2) >= TOL):
            raise ValueError("Invalid AO perturbation")
        energy = sum(b["target"] for b in r["energy"]["AO"].values())/r["support"]
        if abs(2*(energy-p["mean_dot"])-p["rms_distance"]**2) >= TOL:
            raise ValueError("AO dot product differs from matched energy")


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
            raise ValueError("Changed AO verification or support")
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
    return dict(**totals, energy=energy, max_error=max(maximum, worst))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AO verification summary")


def audit():
    from . import innovation_design as design, warp_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS or design.CODES != (*ADJUSTED, "AObase")):
        raise ValueError("Different AO widths or diagnostics")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    stats = design.diagnostics(fold)
    np.testing.assert_array_equal(codes["AObase"].view(np.uint64),
                                  warp_design.load((0,), fold)["AL"].view(np.uint64))
    np.testing.assert_array_equal(stats[:, 0, 0, 0], warp_design.diagnostics(fold)[:, 0, 0, 0])
    np.testing.assert_array_equal(stats[:, 0, 0, 0] > 0, supported)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or (width and not np.array_equal(
                    x[:, :336].view(np.uint64), codes["AObase"].view(np.uint64)))):
            raise ValueError("Invalid AO observations, AL prefix or fallback")
    np.testing.assert_array_equal(codes["AO"][:, :528], codes["AOq"])
    np.testing.assert_array_equal(codes["AO"][:, 528:], codes["AOr"][:, 336:])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AO", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("innovation_verify", report)
    print("AO checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
