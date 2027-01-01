"""Independent AL replay from grouped-fit voltages, with matched-distance controls."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design
from .alignment_verify import _detect, _phases, _qrs, SAMPLE, TOL
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AL=336, ALshift=336, ALflip=336, ALsame=336, ALq=192, ALr=144, ALoff=0)
CONTROLS = ("ALshift", "ALflip", "ALsame")
ADJUSTED = ("AL", "ALshift", "ALflip")
SIDES = ("Q", "R")
SLICES = (slice(0, 192), slice(192, None))
IDENTITIES = ("orthogonal", "equation", "offsets", "joint_shift", "interpolation", "centered",
              "same_phase", "direction", "energy", "delta", "statistics")
CHECKS = (*WIDTHS, "voltage_q", "voltage_r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "fallback", "edge0", "edge1", "target", "actual", "delta2",
              "offset0_sq", "offset1_sq", "abs0", "abs1")
TIMING = ("beats", "eligible_beats", "edge0", "edge1", "offset0_sq", "offset1_sq", "abs0", "abs1")
ENERGY = ("beats", "target", "actual", "delta2", "max_energy_error", "max_delta_error")


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AL shape")
    error = float(np.max(np.abs(x-y), initial=0.))
    if not error < TOL:
        raise ValueError(f"Independent AL replay failed: {error}")
    return error


def _beats(wave):
    """Use AF's independent detector and boundaries, retaining unnormalized voltages."""
    x = np.asarray(wave, dtype=np.float64, order="C")
    ok, centers = _detect(x)
    trace = uniform_filter1d(np.where(ok[:, None], x, 0.), 3, axis=1)
    last = np.median(np.diff(centers)) if len(centers) > 1 else 500.
    qs, rs, peaks = [], [], []
    for i, c in enumerate(centers):
        beat = trace[:, c-80:c+81]
        baseline = beat[:, 25:41].mean(1)
        segment = _qrs(beat-baseline[:, None], ok.sum())
        if segment is None:
            continue
        qrs, off = segment
        following = i+1 < len(centers)
        rr = centers[i+1]-c if following else last
        anchor = c-80 + off
        start, stop = anchor+10, anchor+min(200, int(11*rr/20))
        if following:
            stop = min(stop, centers[i+1]-60)
        if stop >= 5000 or stop-start < 30:
            continue
        qs.append(_phases(qrs, 16))
        rs.append(_phases(trace[:, start:stop+1], 12)-baseline)
        peak = np.take_along_axis(qrs, np.abs(qrs).argmax(1)[:, None], axis=1)
        peaks.append(np.tanh(peak[:, 0]/.3))
    return (np.array(qs).reshape(-1, 16, 12), np.array(rs).reshape(-1, 12, 12),
            np.array(peaks).reshape(-1, 12))


def _offsets(x):
    """Solve the augmented least-squares problem directly, then check its normal equations."""
    k, n, _ = x.shape
    zero = np.zeros((k, 2))
    if k < 5:
        return zero, 0., 0.
    y = x-x.mean(axis=1, keepdims=True)
    h = np.median(y, axis=0)
    h -= h.mean(axis=0)
    energy = np.sum(h*h)
    if energy <= 1.e-12:
        return zero, 0., 0.
    g = np.gradient(h, axis=0)
    t = np.arange(n)[:, None]/(n-1)
    columns = []
    for weight in (1.-t, t):
        v = weight*g
        v -= v.mean(axis=0)
        columns.append((v-h*(np.sum(v*h)/energy)).ravel())
    d = np.column_stack(columns)
    rhs = (y-h).reshape(k, -1).T
    rho = np.sum(d*d)/144+1.e-12
    a = np.vstack([d, np.sqrt(rho)*np.eye(2)])
    b = np.vstack([rhs, zero.T])
    solution = np.linalg.lstsq(a, b, rcond=None)[0]
    equation = _error((d.T@d+rho*np.eye(2))@solution, d.T@rhs)
    orthogonal = _error(h.ravel()@d, np.zeros(2))
    return np.clip(solution.T-np.median(solution, axis=1), -1., 1.), orthogonal, equation


def _interpolate(x, offsets):
    """Piecewise linear per lead, using constant endpoint extension."""
    n = x.shape[1]
    indices = np.arange(n)
    out = np.empty_like(x)
    for i, (a, b) in enumerate(offsets):
        at = indices-np.linspace(a, b, n)
        for lead in range(12):
            out[i, :, lead] = np.interp(at, indices, x[i, :, lead])
    return out


def _matched(s, registered, shifted):
    """Project onto s directly. Reflect the candidate in this line for ALflip."""
    same = (s, s, s)
    length, vnorm, wnorm = map(np.linalg.norm, (s, registered, shifted))
    if min(length, vnorm, wnorm) <= 1.e-10:
        return same, True
    v, w = registered/vnorm, shifted/wnorm
    parallel = s*((v@s)/(s@s))
    q = w-s*((w@s)/(s@s))
    pnorm, qnorm = np.linalg.norm(v-parallel), np.linalg.norm(q)
    if min(pnorm, qnorm) <= 1.e-10:
        return same, True
    return (length*v, length*(parallel+q*(pnorm/qnorm)), length*(2*parallel-v)), False


def _reference(qrs, rep, diagnostic=None, inf=None):
    """Check both time maps and both block directions independently of the extractor."""
    errors = dict.fromkeys(IDENTITIES, 0.)
    k = len(qrs)

    def check(key, x, y):
        errors[key] = max(errors[key], _error(x, y))

    if not k:
        if diagnostic is not None:
            check("statistics", diagnostic, np.zeros((3, 2, len(STAT_NAMES))))
        return {name: np.zeros(n) for name, n in WIDTHS.items()}, errors

    offsets = []
    for x in (qrs, rep):
        e, ortho, equation = _offsets(x)
        offsets.append(e)
        check("orthogonal", ortho, 0.)
        check("equation", equation, 0.)
        check("offsets", np.median(e, axis=0), np.zeros(2))
        if k >= 5 and inf is not None:
            check("offsets", e, inf._al_offsets(x))
    joint = np.column_stack(offsets)
    donor = np.roll(joint, -(k//2), axis=0)
    check("joint_shift", donor, joint[(np.arange(k)+k//2) % k])
    check("joint_shift", np.array(sorted(map(tuple, joint))), np.array(sorted(map(tuple, donor))))

    def pool(y, x):
        c = (y-y.mean(1, keepdims=True))/np.sqrt(y.shape[1])
        w = (c @ x.swapaxes(1, 2)) @ x/x.shape[1]
        check("centered", w.sum(1), np.zeros((k, 12)))
        check("same_phase", w, c @ (x.swapaxes(1, 2) @ x/x.shape[1]))
        return np.median(w, axis=0).ravel()

    def medians(raw_q, raw_r):
        u = raw_q/np.sqrt(.03+np.sum(raw_q**2, axis=2, keepdims=True))
        r = np.tanh(raw_r/.1)
        b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
        return pool(u, b), pool(b, u)

    original = medians(qrs, rep)
    warped = []
    if k >= 5:
        for timing in (joint, donor):
            values = []
            for x, e in zip((qrs, rep), np.split(timing, 2, axis=1), strict=True):
                value = _interpolate(x, e)
                if inf is not None:
                    check("interpolation", value, inf._al_interpolate(x, e))
                values.append(value)
            warped.append(medians(*values))

    def block(index):
        h, e = original[index], offsets[index]
        s = h/np.sqrt(2*(h@h)+1/72)
        adjusted, fallback = ((s, s, s), True) if k < 5 else _matched(s, warped[0][index], warped[1][index])
        target, delta = s@s, np.sum((adjusted[0]-s)**2)
        check("direction", adjusted[0]+adjusted[2], 2*(adjusted[0]@s)*s/(s@s) if target else 2*s)
        for j, code in enumerate(adjusted):
            actual, delta2 = code@code, np.sum((code-s)**2)
            check("energy", actual, target)
            check("delta", delta2, delta)
            check("direction", code@s, adjusted[0]@s)
            if diagnostic is not None:
                row = np.r_[k, int(fallback), (abs(e) == 1.).sum(0), target, actual, delta2,
                            (e*e).sum(0), abs(e).sum(0)]
                check("statistics", diagnostic[j, index], row)
        return (*adjusted, s)

    q, r = block(0), block(1)
    out = {name: np.r_[x, y] for name, x, y in zip((*ADJUSTED, "ALsame"), q, r, strict=True)}
    out.update(ALq=q[0], ALr=r[0], ALoff=np.empty(0))
    return out, errors


def _selected(ids, beats, ac, fallback):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AL support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    special = ids[(beats[ids] < 5) | ~ac[ids] | fallback[ids].any(axis=1)]
    return direct, np.union1d(direct, special), special


def _controls(codes, valid):
    base = codes["AL"][valid]
    results = {}
    for name in CONTROLS:
        other = codes[name][valid]
        diff = base-other
        row = dict(mean_dot=float(np.mean(np.sum(base*other, axis=1))))
        for prefix, block in (("", diff), ("q_", diff[:, :192]), ("r_", diff[:, 192:])):
            size = np.sum(block*block, axis=1)
            row[prefix+"changed"] = int((size > TOL**2).sum())
            row[prefix+"rms_distance"] = float(np.sqrt(size.mean()))
        results[name] = row
    return results


def _diagnostics(stats, codes, ids):
    """Reconcile all records with the stored code, separately for each block."""
    timing, energy = {}, {name: {} for name in ADJUSTED}
    for j, (side, sl) in enumerate(zip(SIDES, SLICES, strict=True)):
        s = stats[ids, 0, j]
        k = s[:, 0]
        same = codes["ALsame"][ids, sl]
        target = np.sum(same*same, axis=1)
        delta = np.sum((codes["AL"][ids, sl]-same)**2, axis=1)
        fixed = (k < 5) | (s[:, 1] == 1)
        timing[side] = dict(beats=int(k.sum()), eligible_beats=int(k[k >= 5].sum()),
                            edge0=int(s[:, 2].sum()), edge1=int(s[:, 3].sum()),
                            offset0_sq=float(s[:, 7].sum()), offset1_sq=float(s[:, 8].sum()),
                            abs0=float(s[:, 9].sum()), abs1=float(s[:, 10].sum()))
        for i, name in enumerate(ADJUSTED):
            vectors = codes[name][ids, sl]
            np.testing.assert_array_equal(vectors[fixed], same[fixed])
            actual = np.sum(vectors**2, axis=1)
            d2 = np.sum((vectors-same)**2, axis=1)
            _error(stats[ids, i, j, 4:7], np.column_stack((target, actual, d2)))
            energy[name][side] = dict(beats=int(k.sum()), target=float(target.sum()),
                                      actual=float(actual.sum()), delta2=float(d2.sum()),
                                      max_energy_error=_error(actual, target),
                                      max_delta_error=_error(d2, delta))
    return timing, energy


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import warp_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    fallback = (beats[:, None] >= 5) & (stats[:, 0, :, 1] == 1)
    direct, sample, special = _selected(ids, beats, ac, fallback)
    extra = np.setdiff1d(ids[fallback[ids].any(axis=1) & ac[ids]], direct)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AL"))) as pkg:
        for j in sample:
            qrs, rep, q = _beats(waves[j])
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


def _check_timing(r, before):
    for side in SIDES:
        t = r["timing"][side]
        k = t["eligible_beats"]
        if (set(t) != set(TIMING) or any(type(t[key]) is not int for key in TIMING[:4])
                or not all(np.isfinite(v) and v >= 0 for v in t.values())
                or t["beats"] != before["energy"]["AK"][side]["beats"]
                or k < 5*(r["support"]-r["short"])
                or not r["short"] <= t["beats"]-k <= 4*r["short"]):
            raise ValueError("Changed AL beat counts")
        for j in "01":
            edge, square, absolute = t["edge"+j], t["offset"+j+"_sq"], t["abs"+j]
            if (not edge <= square <= absolute <= k
                    or absolute**2 > k*square + TOL):
                raise ValueError("Invalid AL endpoint distribution")
    if r["timing"]["Q"]["eligible_beats"] != r["timing"]["R"]["eligible_beats"]:
        raise ValueError("AL timing blocks cover different beats")


def _check_distances(r, before):
    n = r["support"]-r["short"]
    for name in ADJUSTED:
        for side in SIDES:
            b = r["energy"][name][side]
            base = r["energy"]["AL"][side]
            old = before["energy"]["AK"][side]
            distance = r["perturbations"]["ALsame"][side.lower()+"_rms_distance"]
            if (set(b) != set(ENERGY) or not all(np.isfinite(v) and v >= 0 for v in b.values())
                    or type(b["beats"]) is not int or b["beats"] != old["beats"]
                    or abs(b["target"]-old["target"]) >= TOL
                    or abs(b["target"]-b["actual"]) >= TOL
                    or not 0 < b["delta2"] <= 4*b["target"]+TOL
                    or abs(b["delta2"]-base["delta2"]) >= TOL
                    or abs(b["delta2"]-distance**2*r["support"]) >= TOL
                    or max(b["max_energy_error"], b["max_delta_error"]) >= TOL):
                raise ValueError("Inconsistent AL matched energy or perturbation")
    for name, p in r["perturbations"].items():
        q, rep = p["q_rms_distance"], p["r_rms_distance"]
        nq, nr = p["q_changed"], p["r_changed"]
        if (any(type(p[key]) is not int for key in ("q_changed", "r_changed", "changed"))
                or not 0 < nq <= p["changed"] <= n or not 0 < nr <= p["changed"] <= nq+nr
                or nq > n-r["q_fallback"] or nr > n-r["r_fallback"]
                or not 0 < q < np.sqrt(2) or not 0 < rep < np.sqrt(2)
                or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                or abs(q*q + rep*rep - p["rms_distance"]**2) >= TOL):
            raise ValueError("Invalid AL perturbation")
        energy = sum(b["target"] for b in r["energy"]["AL"].values())/r["support"]
        if abs(2*(energy-p["mean_dot"])-p["rms_distance"]**2) >= TOL:
            raise ValueError("AL dot product differs from matched energy")
        if name != "ALsame":
            for prefix in ("q_", "r_"):
                key = prefix+"rms_distance"
                if p[key] > 2*r["perturbations"]["ALsame"][key]+TOL:
                    raise ValueError("AL control exceeds twice the common perturbation")


def _summary(rows):
    prior = _read("scatter_verify")["folds"]
    fixed = ("support", "missing", "direct", "ac_missing", "missing_both",
             "short", "short_ac_missing", "direct_ac_missing")
    counts = (*fixed, "q_fallback", "r_fallback", "fallback", "extra_fallback", "checked")
    for i, r, before in zip(FOLDS, rows, prior, strict=True):
        n = r["support"]-r["short"]
        q, rep, both = r["q_fallback"], r["r_fallback"], r["fallback"]
        if (r["outer"] != i or any(r[k] != before[k] for k in fixed) or r["direct"] != SAMPLE
                or any(type(r[k]) is not int or r[k] < 0 for k in counts)
                or not max(q, rep) <= both <= min(n, q+rep)
                or not 0 <= both-r["extra_fallback"] <= before["checked"]-r["short"]-r["missing"]
                or r["checked"] != before["checked"]+r["extra_fallback"]
                or r["checked"] > r["support"]+r["missing"]
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or r["errors"]["joint_shift"] or set(r["timing"]) != set(SIDES)
                or set(r["perturbations"]) != set(CONTROLS) or set(r["energy"]) != set(ADJUSTED)
                or any(set(sides) != set(SIDES) for sides in r["energy"].values())):
            raise ValueError("Changed AL verification or support")
        _check_timing(r, before)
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
        raise ValueError("Changed AL verification summary")


def audit():
    from . import warp_design as design, transfer_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS or design.CODES != (*ADJUSTED, "ALsame")):
        raise ValueError("Different AL widths or diagnostics")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    stats = design.diagnostics(fold)
    np.testing.assert_array_equal(codes["ALsame"].view(np.uint64),
                                  transfer_design.load((0,), fold)["AG"].view(np.uint64))
    np.testing.assert_array_equal(stats[:, 0, 0, 0] > 0, supported)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or any(np.any(np.sum(t*t, axis=1) > .5+TOL)
                                             for t in ((x[:, :192], x[:, 192:]) if width == 336 else (x,)))):
            raise ValueError("Invalid AL observation, block energy or fallback")
    np.testing.assert_array_equal(codes["AL"][:, :192], codes["ALq"])
    np.testing.assert_array_equal(codes["AL"][:, 192:], codes["ALr"])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AL", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("warp_verify", report)
    print("AL checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
