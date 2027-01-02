"""Independent AM replay from grouped-fit voltages and signed timing checks."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design, warp_verify
from .alignment_verify import SAMPLE, TOL
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AM=672, AMturn=672, AMabs=672, AMbase=336, AMq=528, AMr=480, AMoff=0)
CONTROLS = ("AMturn", "AMabs")
ADJUSTED = ("AM", *CONTROLS)
SIDES = ("Q", "R")
SLICES = (slice(336, 528), slice(528, 672))
IDENTITIES = ("registration", "position", "common", "products", "energy", "directions", "statistics")
CHECKS = (*WIDTHS, "voltage_q", "voltage_r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "fallback", "low", "norm", "target", "actual", "delta2",
              *(f"d{i}" for i in range(12)))
TIMING = ("beats", "eligible_beats", "low", "position2")
ENERGY = ("beats", "target", "actual", "delta2", "max_energy_error")


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AM shape")
    error = float(np.max(np.abs(x-y), initial=0.))
    if not error < TOL:
        raise ValueError(f"Independent AM replay failed: {error}")
    return error


def _positions(window):
    """Directly sum each interval's displacement from the common time center."""
    values = np.zeros((len(window), 12))
    low, residual = 0, 0.
    m = window.shape[1]-1
    intervals = np.linspace(.5/m, 1.-.5/m, m)
    for i, beat in enumerate(window):
        w = (beat[1:]-beat[:-1])**2
        row_mass = w.sum(axis=1)
        # Keep the specified sum over leads for the hard low-energy cutoff.
        lead_mass = w.sum(axis=0)
        total = lead_mass.sum()
        if total <= 1.e-12:
            low += 1
            continue
        center = intervals @ row_mass/total
        correction = (intervals-center) @ w
        residual = max(residual, abs(correction.sum()/total))
        values[i] = correction/(lead_mass+total/144+1.e-12)
    return np.median(values, axis=0), low, residual


def _block(h, d, low, k):
    """Evaluate products lead by lead, preserving the phase-major flat order."""
    directions = (d, d[np.arange(12)-6], abs(d))
    raw = [np.column_stack([h[:, l]*scale[l] for l in range(12)]).ravel() for scale in directions]
    lengths = [np.sqrt(v@v) for v in raw]
    fallback = min(lengths) <= 1.e-10
    m = lengths[0]
    target = 0. if fallback else m*m/(2*m*m+1./72.)
    codes = [np.zeros_like(v) if fallback else np.sqrt(target)/s*v
             for v, s in zip(raw, lengths, strict=True)]
    stats = [np.r_[k, int(fallback), low, s, target, v@v, (v-codes[0])@(v-codes[0]), direction]
             for v, s, direction in zip(codes, lengths, directions, strict=True)]
    return np.stack(codes), np.stack(stats)


def _reference(qrs, rep, diagnostic=None, inf=None):
    """Reuse AL's independent detector and least-squares replay, never extracted positions."""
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
        u = x/np.sqrt(.03+np.linalg.norm(x, axis=2, keepdims=True)**2)
        z = np.tanh(10.*y)
        v = z/np.sqrt(1.+np.linalg.norm(z, axis=2, keepdims=True)**2)
        pieces = []
        for j, (measured, window) in enumerate(((u, y[:, :6]), (v, x[:, 8:]))):
            d, low, residual = _positions(window)
            check("common", residual, 0.)
            if inf is not None:
                observed, count = inf._am_position(window)
                check("position", observed, d)
                check("position", count, low)
            h = np.median(measured, axis=0)
            block, stats[:, j] = _block(h, d, low, k)
            check("energy", stats[:, j, 4], stats[:, j, 5])
            check("directions", abs(block[0]), abs(block[2]))
            check("directions", stats[1, j, 7:], np.roll(d, 6))
            pieces.append(block)
        products = np.concatenate(pieces, axis=1)
    if inf is not None:
        check("products", inf._am_products(x, y), products)
    if diagnostic is not None:
        check("position", diagnostic[..., 7:], stats[..., 7:])
        check("statistics", diagnostic, stats)
    result = {name: np.r_[base, added] for name, added in zip(ADJUSTED, products, strict=True)}
    result.update(AMbase=base, AMq=np.r_[base, products[0, :192]],
                  AMr=np.r_[base, products[0, 192:]], AMoff=np.empty(0))
    return result, errors


def _selected(ids, beats, ac, fallback):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AM support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    special = ids[(beats[ids] < 5) | ~ac[ids] | fallback[ids].any(axis=1)]
    return direct, np.union1d(direct, special), special


def _controls(codes, valid):
    base = codes["AM"][valid, 336:]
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
    """Report lead positions for the opposite timing window used by each measured block."""
    timing, energy = {}, {name: {} for name in ADJUSTED}
    for j, (side, sl) in enumerate(zip(SIDES, SLICES, strict=True)):
        s = stats[ids, 0, j]
        k = s[:, 0]
        main = codes["AM"][ids, sl]
        target = np.sum(main**2, axis=1)
        # The diagnostics are not a source of truth for the fallback or scales.
        norms = stats[ids, :, j, 3]
        failed = (k > 0) & ((k < 5) | (np.min(norms, axis=1) <= 1.e-10))
        if np.any(stats[ids, :, j, 1] != failed[:, None]):
            raise ValueError("Inconsistent AM fallback")
        m2 = norms[:, 0]**2
        _error(target, np.where(failed, 0., m2/(2*m2+1./72.)))
        _error(np.abs(main), np.abs(codes["AMabs"][ids, sl]))
        _error(stats[ids, 1, j, 7:], s[:, 7:][:, np.arange(12)-6])
        _error(stats[ids, 2, j, 7:], abs(s[:, 7:]))
        fixed = (k < 5) | (s[:, 1] == 1)
        timing[side] = dict(beats=int(k.sum()), eligible_beats=int(k[k >= 5].sum()),
                            low=int(s[:, 2].sum()), position2=float(np.sum(s[:, 7:]**2)))
        for i, name in enumerate(ADJUSTED):
            vectors = codes[name][ids, sl]
            if vectors[fixed].any():
                raise ValueError("Nonzero AM addition on fallback")
            actual = np.sum(vectors**2, axis=1)
            d2 = np.sum((vectors-main)**2, axis=1)
            _error(stats[ids, i, j, 4:7], np.column_stack((target, actual, d2)))
            energy[name][side] = dict(beats=int(k.sum()), target=float(target.sum()),
                                      actual=float(actual.sum()), delta2=float(d2.sum()),
                                      max_energy_error=_error(actual, target))
    return timing, energy


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import clock_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    fallback = (beats[:, None] >= 5) & (stats[:, 0, :, 1] == 1)
    direct, sample, special = _selected(ids, beats, ac, fallback)
    extra = np.setdiff1d(ids[fallback[ids].any(axis=1) & ac[ids]], direct)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AM"))) as pkg:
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
    timing, energy = _diagnostics(stats, codes, ids)
    return dict(outer=i, support=len(valid), missing=len(ids)-len(valid), direct=len(direct),
                short=len(short), ac_missing=int((~ac[ids]).sum()),
                missing_both=int((~ac[ids] & ~supported[ids]).sum()),
                short_ac_missing=int((~ac[short]).sum()), direct_ac_missing=int((~ac[direct]).sum()),
                q_fallback=int(fallback[ids, 0].sum()), r_fallback=int(fallback[ids, 1].sum()),
                fallback=int(fallback[ids].any(axis=1).sum()), extra_fallback=len(extra),
                checked=len(sample), timing=timing, energy=energy, errors=errors,
                perturbations=_controls(codes, valid))


def _check_distances(r, before):
    n = r["support"]-r["short"]
    for side in SIDES:
        timing = r["timing"][side]
        if (set(timing) != set(TIMING) or any(type(timing[k]) is not int for k in TIMING[:3])
                or any(timing[k] != before["timing"][side][k] for k in TIMING[:2])
                or not 0 <= timing["low"] <= timing["eligible_beats"]
                or not 0. < timing["position2"] <= 12*n):
            raise ValueError("Changed AM timing coverage")
        base = r["energy"]["AM"][side]
        for name in ADJUSTED:
            b = r["energy"][name][side]
            if (set(b) != set(ENERGY) or not all(np.isfinite(v) and v >= 0 for v in b.values())
                    or type(b["beats"]) is not int or b["beats"] != timing["beats"]
                    or not 0 < b["target"] <= .5*(n-r[side.lower()+"_fallback"])+TOL
                    or abs(b["target"]-base["target"]) >= TOL
                    or abs(b["target"]-b["actual"]) >= TOL or b["max_energy_error"] >= TOL
                    or b["delta2"] > 4*b["target"]+TOL):
                raise ValueError("Inconsistent AM matched energy or perturbation")
            if name == "AM":
                if b["delta2"] or b["max_energy_error"]:
                    raise ValueError("Nonzero AM self difference")
            else:
                distance = r["perturbations"][name][side.lower()+"_rms_distance"]
                if not abs(b["delta2"]-distance**2*r["support"]) < TOL:
                    raise ValueError("AM distance differs from energy account")
    for name, p in r["perturbations"].items():
        q, rep = p["q_rms_distance"], p["r_rms_distance"]
        nq, nr = p["q_changed"], p["r_changed"]
        if (any(type(p[key]) is not int for key in ("q_changed", "r_changed", "changed"))
                or not 0 < nq <= p["changed"] <= n or not 0 < nr <= p["changed"] <= nq+nr
                or nq > n-r["q_fallback"] or nr > n-r["r_fallback"]
                or not 0 < q < np.sqrt(2) or not 0 < rep < np.sqrt(2)
                or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                or abs(q*q + rep*rep - p["rms_distance"]**2) >= TOL):
            raise ValueError("Invalid AM perturbation")
        energy = sum(b["target"] for b in r["energy"]["AM"].values())/r["support"]
        if abs(2*(energy-p["mean_dot"])-p["rms_distance"]**2) >= TOL:
            raise ValueError("AM dot product differs from matched energy")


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
                or set(r["timing"]) != set(SIDES)
                or set(r["perturbations"]) != set(CONTROLS) or set(r["energy"]) != set(ADJUSTED)
                or any(set(sides) != set(SIDES) for sides in r["energy"].values())):
            raise ValueError("Changed AM verification or support")
        _check_distances(r, before)
    totals = {k: sum(r[k] for r in rows) for k in counts}
    if totals["support"]+totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    timing = {side: {k: sum(r["timing"][side][k] for r in rows) for k in TIMING} for side in SIDES}
    energy = {}
    for name in ADJUSTED:
        energy[name] = {}
        for side in SIDES:
            pieces = [r["energy"][name][side] for r in rows]
            energy[name][side] = {k: (max if k.startswith("max_") else sum)(b[k] for b in pieces)
                                  for k in ENERGY}
    maximum = max(max(r["errors"].values()) for r in rows)
    worst = max(v for pair in energy.values() for b in pair.values() for k, v in b.items() if k.endswith("_error"))
    return dict(**totals, timing=timing, energy=energy, max_error=max(maximum, worst))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AM verification summary")


def audit():
    from . import clock_design as design, warp_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS or design.CODES != (*ADJUSTED, "AMbase")):
        raise ValueError("Different AM widths or diagnostics")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    stats = design.diagnostics(fold)
    np.testing.assert_array_equal(codes["AMbase"].view(np.uint64),
                                  warp_design.load((0,), fold)["AL"].view(np.uint64))
    np.testing.assert_array_equal(stats[:, 0, 0, 0], warp_design.diagnostics(fold)[:, 0, 0, 0])
    np.testing.assert_array_equal(stats[:, 0, 0, 0] > 0, supported)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or (width and not np.array_equal(
                    x[:, :336].view(np.uint64), codes["AMbase"].view(np.uint64)))):
            raise ValueError("Invalid AM observations, AL prefix or fallback")
    np.testing.assert_array_equal(codes["AM"][:, :528], codes["AMq"])
    np.testing.assert_array_equal(codes["AM"][:, 528:], codes["AMr"][:, 336:])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AM", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("clock_verify", report)
    print("AM checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
