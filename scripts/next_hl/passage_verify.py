"""Independent AQ replay from grouped-fit voltages by explicit held-beat deletion."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design, warp_verify
from .alignment_verify import SAMPLE, TOL
from .c_cube import publish
from .innovation_verify import _predict
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AQ=672, AQflat=672, AQshift=672, AQbase=336, AQq=528, AQr=480, AQoff=0)
CONTROLS = ("AQflat", "AQshift")
ADJUSTED = ("AQ", *CONTROLS)
SIDES = ("Q", "R")
SLICES = (slice(336, 528), slice(528, 672))
IDENTITIES = ("registration", "beta", "equation", "prediction", "median", "crossings",
              "step_bounds", "absolute", "signed", "travel", "channels", "cell_energy",
              "products", "energy", "statistics")
CHECKS = (*WIDTHS, "voltage_q", "voltage_r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "fallback", "norm", "target", "actual", "delta2",
              "return2", "net2", "prediction_norm", "net_norm", "absolute_error", "signed_error")
NEAR_ZERO = 1.e-8  # Descriptive check on non-fallback prediction and unscaled net channel.
ENERGY = ("beats", "eligible_beats", *STAT_NAMES[3:8], "near_zero_prediction", "near_zero_net",
          "max_absolute_error", "max_signed_error", "max_energy_error", "max_cell_error")


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AQ shape")
    error = float(np.max(np.abs(x-y), initial=0.))
    if not error < TOL:
        raise ValueError(f"Independent AQ replay failed: {error}")
    return error


def _with_rms(x):
    return np.vstack((x, np.linalg.norm(x, axis=0)/np.sqrt(len(x))))


def _travel(p, check):
    """Walk steps in endpoint-rank space and keep a list of visits to each band."""
    a = np.zeros_like(p)
    for j, steps in enumerate(p.T):
        x = [0.]
        for step in steps:
            x.append(x[-1]+step)
        levels = sorted(set(x))
        rank = {level: i for i, level in enumerate(levels)}
        visits = [([], []) for _ in levels[1:]]
        for i, (left, right) in enumerate(zip(x[:-1], x[1:], strict=True)):
            start, stop = rank[left], rank[right]
            for band in range(min(start, stop), max(start, stop)):
                visits[band][int(stop < start)].append(i)
        for band, (up, down) in enumerate(visits):
            balance = len(up)-len(down)
            # Net crossing is fixed by which side of the band the path ends on.
            check("crossings", balance, int(rank[x[-1]] > band)-int(rank[0.] > band))
            if balance:
                winners = up if balance > 0 else down
                a[winners, j] += (levels[band+1]-levels[band])/len(winners)
    check("step_bounds", a, np.clip(a, 0., np.abs(p)))
    end = p.sum(axis=0)
    unsigned = np.abs(a.sum(axis=0)-np.abs(end))
    signed = np.abs((np.sign(p)*a).sum(axis=0)-end)
    check("absolute", unsigned, np.zeros_like(end))
    check("signed", signed, np.zeros_like(end))
    return a, (unsigned.max(), signed.max())


def _channels(p, scale, check):
    """Use complex rotations to split signed voltage while preserving cell energy."""
    n = len(p)
    a, errors = _travel(p, check)
    length = np.sqrt(np.sum(p*p))
    if length <= 1.e-10:
        return np.zeros((3, n+1, 12)), 0., length, (0., 0.)
    f = np.zeros_like(p)
    g = np.zeros(p.shape[1])
    for j, steps in enumerate(p.T):
        nz = steps != 0
        if nz.any():
            f[nz, j] = a[nz, j]/np.abs(steps[nz])
            g[j] = abs(sum(steps))/sum(abs(steps))
    u = np.tanh(_with_rms(p)/scale)
    shifted = f[(np.arange(n)-n//2) % n]
    h = []
    for fraction in (f, np.broadcast_to(g, p.shape), shifted):
        rotation = np.exp(.5j*np.pi*np.clip(np.vstack((fraction, g)), 0., 1.))
        pair = u*rotation
        check("cell_energy", pair.real**2+pair.imag**2, u*u)
        h.append(np.column_stack((pair.real, pair.imag)))
    return np.stack(h), np.sqrt(np.sum(u*u)), length, errors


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
    h, norm, length, errors = _channels(p, scale, check)
    if inf is not None:
        a, residual = _travel(p, check)
        observed, difference = inf._aq_travel(p)
        check("travel", observed, a)
        check("travel", np.asarray(difference), np.asarray(residual))
        rows, magnitude, size, bounds = inf._aq_channels(p, scale)
        check("channels", rows, h)
        check("channels", magnitude, norm)
        check("channels", size, length)
        check("channels", np.asarray(bounds), np.asarray(errors))
    codes = h/np.sqrt(2.+2.*norm**2)
    target = norm**2/(2.+2.*norm**2)
    stats = []
    for raw, code in zip(h, codes, strict=True):
        total = np.sum(code**2)
        back, net = np.split(code, 2, axis=1)
        check("energy", total, target)
        stats.append([len(x), int(length <= 1.e-10), norm, target, total, np.sum((code-codes[0])**2),
                      np.sum(back**2), np.sum(net**2), length, np.linalg.norm(raw[:, 6:]), *errors])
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
        check("products", inf._aq_products(x, y), products)
    if diagnostic is not None:
        check("statistics", diagnostic, stats)
    result = {name: np.r_[base, added] for name, added in zip(ADJUSTED, products, strict=True)}
    result.update(AQbase=base, AQq=np.r_[base, products[0, :192]],
                  AQr=np.r_[base, products[0, 192:]], AQoff=np.empty(0))
    return result, errors


def _selected(ids, beats, ac, fallback):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AQ support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    special = ids[(beats[ids] < 5) | ~ac[ids] | fallback[ids].any(axis=1)]
    return direct, np.union1d(direct, special), special


def _controls(codes, valid):
    base = codes["AQ"][valid, 336:]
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
    """Check all rows for per-cell energy, direction, controls and fallback."""
    energy = {name: {} for name in ADJUSTED}
    for j, (side, sl) in enumerate(zip(SIDES, SLICES, strict=True)):
        s = stats[ids, :, j]
        k = s[:, 0, 0]
        main = codes["AQ"][ids, sl]
        target = np.sum(main**2, axis=1)
        failed = (k > 0) & ((k < 5) | (s[:, 0, 8] <= 1.e-10))
        active = (k >= 5) & ~failed
        if (np.any(s[:, :, 1] != failed[:, None]) or np.any(s[:, :, 10:] >= TOL)
                or not np.isfinite(s).all() or np.any(s < 0.) or s[k < 5, :, 2:].any()
                or s[failed, :, 2:8].any() or s[failed, :, 9:].any()):
            raise ValueError("Inconsistent AQ fallback, travel or statistics")
        m2 = s[:, 0, 2]**2
        _error(target, m2/(2*m2+2.))
        original = main.reshape(len(ids), -1, 12)
        x, y = np.split(original, 2, axis=2)
        reference = x*x+y*y
        for i, name in enumerate(ADJUSTED):
            vectors = codes[name][ids, sl]
            if vectors[~active].any():
                raise ValueError("Nonzero AQ addition on fallback")
            rows = vectors.reshape(len(ids), -1, 12)
            _error(s[:, i, :3], s[:, 0, :3])
            _error(s[:, i, 8], s[:, 0, 8])
            _error(s[:, i, 10:], s[:, 0, 10:])
            _error(original[:, -1], rows[:, -1])
            back, net = np.split(rows, 2, axis=2)
            cell_error = _error(back**2+net**2, reference)
            if np.any(back*net < 0.) or np.any(rows[:, -1] < 0.) or np.any(back*x+net*y < -TOL):
                raise ValueError("AQ channel sign drift")
            # Equal angles imply parallel vectors, even for very small steps.
            if name != "AQ":
                if name == "AQflat":
                    a, b = x[:, -1:], y[:, -1:]
                else:
                    shift = (x.shape[1]-1)//2
                    a, b = (np.roll(v[:, :-1], shift, axis=1) for v in (x, y))
                _error(a*net[:, :-1], b*back[:, :-1])
            actual = np.sum(vectors**2, axis=1)
            d2 = np.sum((vectors-main)**2, axis=1)
            back2, net2 = (np.sum(v**2, axis=(1, 2)) for v in (back, net))
            _error(s[:, i, 3:8], np.column_stack((target, actual, d2, back2, net2)))
            _error(s[:, i, 9]**2/(2.+2.*m2), net2)
            energy[name][side] = dict(
                beats=int(k.sum()), eligible_beats=int(k[k >= 5].sum()), target=float(target.sum()),
                actual=float(actual.sum()), delta2=float(d2.sum()), return2=float(back2.sum()),
                net2=float(net2.sum()), near_zero_prediction=int((s[active, i, 8] <= NEAR_ZERO).sum()),
                near_zero_net=int((s[active, i, 9] <= NEAR_ZERO).sum()),
                max_absolute_error=float(s[:, i, 10].max()), max_signed_error=float(s[:, i, 11].max()),
                max_energy_error=_error(actual, target), max_cell_error=cell_error)
    return energy


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import passage_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    fallback = (beats[:, None] >= 5) & (stats[:, 0, :, 1] == 1)
    direct, sample, special = _selected(ids, beats, ac, fallback)
    extra = np.setdiff1d(ids[fallback[ids].any(axis=1) & ac[ids]], direct)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AQ"))) as pkg:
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
        base = r["energy"]["AQ"][side]
        active = n-r[side.lower()+"_fallback"]
        for name in ADJUSTED:
            b = r["energy"][name][side]
            if (set(b) != set(ENERGY) or not all(np.isfinite(v) and v >= 0 for v in b.values())
                    or any(type(b[k]) is not int or b[k] != before["timing"][side][k] for k in ENERGY[:2])
                    or not 0 < b["target"] <= .5*active+TOL
                    or abs(b["target"]-b["actual"]) >= TOL
                    or any(b[k] >= TOL for k in ENERGY if k.endswith("_error"))
                    or any(type(b[k]) is not int or b[k] > active for k in ENERGY if k.startswith("near_zero_"))
                    or any(abs(b[k]-base[k]) >= TOL for k in (
                        "target", "actual", "near_zero_prediction", "max_absolute_error", "max_signed_error"))
                    or abs(b["return2"]+b["net2"]-b["actual"]) >= TOL
                    or b["delta2"] > 2*b["actual"]+TOL):
                raise ValueError("Inconsistent AQ energy, net travel or perturbation")
            if name == "AQ":
                if b["delta2"] or b["max_energy_error"] or b["max_cell_error"]:
                    raise ValueError("Nonzero AQ self difference")
            else:
                distance = r["perturbations"][name][side.lower()+"_rms_distance"]
                if not abs(b["delta2"]-distance**2*r["support"]) < TOL:
                    raise ValueError("AQ distance differs from energy account")
    for name, p in r["perturbations"].items():
        q, rep = p["q_rms_distance"], p["r_rms_distance"]
        nq, nr = p["q_changed"], p["r_changed"]
        if (any(type(p[key]) is not int for key in ("q_changed", "r_changed", "changed"))
                or not 0 < nq <= p["changed"] <= n or not 0 < nr <= p["changed"] <= nq+nr
                or nq > n-r["q_fallback"] or nr > n-r["r_fallback"]
                or not 0 < q < np.sqrt(2) or not 0 < rep < np.sqrt(2)
                or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                or abs(q*q + rep*rep - p["rms_distance"]**2) >= TOL):
            raise ValueError("Invalid AQ perturbation")
        energy = sum(b["target"] for b in r["energy"]["AQ"].values())/r["support"]
        if abs(2*(energy-p["mean_dot"])-p["rms_distance"]**2) >= TOL:
            raise ValueError("AQ dot product differs from matched energy")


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
            raise ValueError("Changed AQ verification or support")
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
        raise ValueError("Changed AQ verification summary")


def audit():
    from . import passage_design as design, warp_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS or design.CODES != (*ADJUSTED, "AQbase")):
        raise ValueError("Different AQ widths or diagnostics")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    stats = np.empty((len(fold), 3, 2, len(STAT_NAMES)))
    supported, codes = design._read(fold, codes=True, diagnostics=stats)
    np.testing.assert_array_equal(codes["AQbase"].view(np.uint64),
                                  warp_design.load((0,), fold)["AL"].view(np.uint64))
    np.testing.assert_array_equal(stats[:, 0, 0, 0], warp_design.diagnostics(fold)[:, 0, 0, 0])
    np.testing.assert_array_equal(stats[:, 0, 0, 0] > 0, supported)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or (width and not np.array_equal(
                    x[:, :336].view(np.uint64), codes["AQbase"].view(np.uint64)))):
            raise ValueError("Invalid AQ observations, AL prefix or fallback")
    np.testing.assert_array_equal(codes["AQ"][:, :528], codes["AQq"])
    np.testing.assert_array_equal(codes["AQ"][:, 528:], codes["AQr"][:, 336:])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AQ", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("passage_verify", report)
    print("AQ checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
