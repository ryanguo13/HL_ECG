"""Independent grouped-fit AF replay, from raw beat detection to pooled blocks."""

from itertools import combinations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS

WIDTHS = dict(AF=1248, AFturn=1248, AFqrank=1248, AFrrank=1248, AFdot=192, AFwedge=1056, AFoff=0)
CONTROLS = ("AFturn", "AFqrank", "AFrrank")
IDENTITIES = ("dot_mean", "area", "turn", "qrank", "rrank", "shrink")
CHECKS = (*WIDTHS, "u", "r", "q", "Irel", *IDENTITIES, "cpu")
SAMPLE = 32
TOL = 2e-10


def _error(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Unexpected AF shape")
    err = float(np.max(np.abs(x-y), initial=0.))
    if not err < TOL:
        raise ValueError(f"Independent AF replay failed: {err}")
    return err


def _detect(wave):
    """A's trimmed slope power and local centroids, using sorted order statistics."""
    ok = (np.abs(wave).max(1) <= 8.) & (np.ptp(wave, axis=1) >= .025)
    x = np.where(ok[:, None], wave, 0.)
    v = np.abs(x[:, 8::2] - x[:, :-8:2])
    ref = np.sort(v, axis=1)[:, -12]
    noise = np.mean(np.abs(x[:, 1::4] - x[:, ::4]), axis=1)
    ok &= (noise < .06) & (ref > 4*noise) & (ref > .018)
    if ok.sum() < 2:
        return ok, np.empty(0, int)
    power = np.minimum(v * (ok / np.maximum(ref, .05))[:, None], 1.5)**2
    pooled = (power.sum(0)-power.max(0)) / (ok.sum()-1)
    smooth = uniform_filter1d(pooled, 11)
    floor = max(0., np.median(smooth))
    cutoff = max(.012, 4*floor, np.sort(smooth)[-40]/10)
    peaks = find_peaks(smooth, height=cutoff, distance=65, prominence=.5*cutoff)[0]
    keep = peaks[(peaks >= 56) & (peaks < len(pooled)-56)]
    centers = []
    for p in keep:
        weights = np.maximum(pooled[p-15:p+16]-floor, 0.)
        offset = np.sum(weights*np.arange(-15, 16)) / max(weights.sum(), 1e-12)
        centers.append(2*p + 4 + round(2*offset))
    return ok, np.asarray(centers, int)


def _qrs(beat, good):
    """Select the connected above-threshold run containing the strongest central slope."""
    diff = beat[:, 23:144]-beat[:, 17:138]
    scale = np.maximum(.07, np.abs(diff[:, 30:91]).max(1))
    power = np.minimum((diff/scale[:, None])**2, 2.25)
    amp = np.sqrt(np.maximum(0., uniform_filter1d(power.sum(0)/good, 5)))
    peak = 40 + amp[40:81].argmax()
    cutoff = max(.025, .1*amp[peak], 2.2*np.median(amp[:15]))
    active = np.flatnonzero(amp > cutoff)
    for run in np.split(active, np.flatnonzero(np.diff(active) > 10)+1):
        if peak in run:
            on, off = run[0]+22, run[-1]+19
            if 13 <= off-on <= 110 and on <= 80 < off:
                return beat[:, on:off], off
    return None


def _phases(x, count):
    at = np.linspace(0., x.shape[1]-1, count)
    return np.stack([np.interp(at, np.arange(len(lead)), lead) for lead in x], axis=1)


def _beats(wave):
    """Use the full smoothed trace and all detected RR intervals, even for rejected beats."""
    x = np.asarray(wave, dtype=np.float64, order="C")
    ok, centers = _detect(x)
    trace = uniform_filter1d(np.where(ok[:, None], x, 0.), 3, axis=1)
    last = np.median(np.diff(centers)) if len(centers) > 1 else 500.
    us, rs, qs = [], [], []
    for j, c in enumerate(centers):
        beat = trace[:, c-80:c+81]
        baseline = beat[:, 25:41].mean(1)
        segment = _qrs(beat-baseline[:, None], ok.sum())
        if segment is None:
            continue
        qrs, off = segment
        follow = j+1 < len(centers)
        rr = centers[j+1]-c if follow else last
        anchor = c-80 + off
        start, stop = anchor+10, anchor+min(200, int(11*rr/20))
        if follow:
            stop = min(stop, centers[j+1]-60)
        if stop >= 5000 or stop-start < 30:
            continue
        v = _phases(qrs, 16)
        us.append(v / np.sqrt(np.sum(v*v, axis=1, keepdims=True) + 12*.05**2))
        rs.append(np.tanh((_phases(trace[:, start:stop+1], 12)-baseline)/.1))
        peak = np.take_along_axis(qrs, np.abs(qrs).argmax(1)[:, None], axis=1)
        qs.append(np.tanh(peak[:, 0]/.3))
    return np.array(us).reshape(-1, 16, 12), np.array(rs).reshape(-1, 12, 12), np.array(qs).reshape(-1, 12)


def _rank(v):
    """Stable order on whole vectors. Equal lengths retain the original phase order."""
    energy = np.sum(v*v, axis=2)
    order = np.array([sorted(range(len(e)), key=e.__getitem__) for e in energy])
    return np.arange(len(v))[:, None], order


def _reference(u, r):
    """Direct dot products and skew matrices. Recompute each control before pooling."""
    errors = dict.fromkeys(IDENTITIES, 0.)
    if not len(u):
        return {k: np.zeros(n) for k, n in WIDTHS.items()}, errors

    def check(key, x, y):
        errors[key] = max(errors[key], _error(x, y))

    def shrink(v):
        pooled = np.median(v, axis=0).ravel()
        energy = np.dot(pooled, pooled)
        z = pooled / np.sqrt(2*(energy + 1/144))
        check("shrink", np.dot(z, z), 72*energy/(1 + 144*energy))
        return z

    b = r / np.sqrt(1 + np.sum(r*r, axis=2, keepdims=True))
    q_order, r_order = _rank(u), _rank(b)
    turned = np.concatenate((b[:, :, 6:], b[:, :, :6]), axis=2)
    check("turn", np.linalg.norm(turned, axis=2), np.linalg.norm(b, axis=2))
    i, j = zip(*combinations(range(12), 2), strict=True)
    expected = {}
    for name, x, y in (("AF", u, b), ("AFturn", u, turned),
                       ("AFqrank", u[q_order], b), ("AFrrank", u, b[r_order])):
        m = y.mean(1)
        d = np.sum(x[:, :, None, :] * y[:, None, :, :], axis=3) / np.sqrt(192.)
        outer = np.einsum("bti,bj->btij", x, m)
        w = (outer-outer.swapaxes(2, 3))[:, :, i, j] / 4
        dot = np.trace(outer, axis1=2, axis2=3)
        rhs = np.sum(x*x, axis=2)*np.sum(m*m, axis=1)[:, None]
        check("dot_mean", d.mean(2)*np.sqrt(192.), dot)
        check("area", dot**2 + 16*np.sum(w*w, axis=2), rhs)
        if name == "AF":
            d0, w0, rhs0 = d, w, rhs
        elif name == "AFturn":
            check("turn", rhs, rhs0)
        else:
            key = name[2:]
            qsort = key == "qrank"
            check(key, d, d0[q_order] if qsort else d0.swapaxes(1, 2)[r_order].swapaxes(1, 2))
            check(key, w, w0[q_order] if qsort else w0)
            for v, original in ((d, d0), (w, w0)):
                check(key, np.sum(v*v, axis=(1, 2)), np.sum(original**2, axis=(1, 2)))
        expected[name] = np.r_[shrink(d), shrink(w)]
    expected.update(AFdot=expected["AF"][:192], AFwedge=expected["AF"][192:], AFoff=np.empty(0))
    return expected, errors


def _controls(codes, valid):
    """Account for actual changes separately in D and W after medians and shrinkage."""
    base = codes["AF"][valid]
    results = {}
    for name in CONTROLS:
        other = codes[name][valid]
        diff = base-other
        row = dict(mean_dot=float(np.mean(np.sum(base*other, axis=1))))
        for prefix, block in (("", diff), ("dot_", diff[:, :192]), ("wedge_", diff[:, 192:])):
            size = np.sum(block*block, axis=1)
            row[prefix+"changed"] = int((size > TOL**2).sum())
            row[prefix+"rms_distance"] = float(np.sqrt(size.mean()))
        results[name] = row
    return results


def _selected(ids, supported, ac):
    valid = ids[supported[ids]]
    if len(valid) < SAMPLE:
        raise ValueError("Insufficient AF support")
    direct = valid[np.linspace(0, len(valid)-1, SAMPLE, dtype=int)]
    fallback = ids[~supported[ids] | ~ac[ids]]
    return valid, np.union1d(direct, fallback), fallback


def _fold(i, ids, waves, dictionary, codes, old, supported, ac):
    from . import alignment_design as design

    valid, sample, fallback = _selected(ids, supported, ac)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AF"))) as pkg:
        for j in sample:
            u, r, q = _beats(waves[j])
            if bool(len(u)) != supported[j]:
                raise ValueError("Different I beat support")
            actual = pkg.inference._af_beats(waves[j])
            for key, x, y in zip(("u", "r", "q"), (u, r, q), actual, strict=True):
                errors[key] = max(errors[key], _error(x, y))
            suffix = (np.r_[np.median(r, axis=0).ravel(), np.median(r*q[:, None], axis=0).ravel()]
                      if len(q) else np.zeros(288))
            errors["Irel"] = max(errors["Irel"], _error(suffix, old[j, -288:]))
            expected, identities = _reference(u, r)
            for key, value in identities.items():
                errors[key] = max(errors[key], value)
            for key, value in expected.items():
                errors[key] = max(errors[key], _error(value, codes[key][j]))
    for name, width in WIDTHS.items():
        with _modules(_compile("inference.py", design.source(name))) as pkg:
            for j in fallback:
                vector = pkg.inference.features(waves[j], dictionary)
                if (vector.shape != (4310 + width,) or not np.isfinite(vector).all()
                        or (not ac[j] and vector[1895:3671].any())
                        or (not supported[j] and vector[3671:-639].any())):
                    raise ValueError("Inconsistent CPU fallback")
                errors["cpu"] = max(errors["cpu"], _error(vector[3671:-639], codes[name][j]),
                                    _error(vector[-639:], old[j]))
    return dict(outer=i, support=len(valid), missing=len(ids)-len(valid), direct=SAMPLE,
                ac_missing=int((~ac[ids]).sum()), missing_both=int((~ac[ids] & ~supported[ids]).sum()),
                checked=len(sample), errors=errors, perturbations=_controls(codes, valid))


def _summary(rows):
    prior = _read("orientation_verify")["folds"]
    counts = ("support", "missing", "direct", "ac_missing", "missing_both", "checked")
    for i, r, before in zip(FOLDS, rows, prior, strict=True):
        if (r["outer"] != i or any(r[k] != before[k] for k in counts) or r["direct"] != SAMPLE
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["perturbations"]) != set(CONTROLS)):
            raise ValueError("Changed AF verification or support")
        for name, p in r["perturbations"].items():
            nd, nw = p["dot_changed"], p["wedge_changed"]
            d, w = p["dot_rms_distance"], p["wedge_rms_distance"]
            if (not 0 < nd <= p["changed"] <= r["support"] or not 0 <= nw <= p["changed"]
                    or not 0 < d < np.sqrt(2) or not 0 <= w < np.sqrt(2)
                    or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                    or abs(d*d + w*w - p["rms_distance"]**2) >= TOL
                    or (name == "AFrrank" and (nw or w or nd != p["changed"]))
                    or (name != "AFrrank" and (not nw or not w))):
                raise ValueError("Invalid AF perturbation")
    totals = {k: sum(r[k] for r in rows) for k in counts}
    if totals["support"] + totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    return dict(**totals, max_error=max(max(r["errors"].values()) for r in rows))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AF verification summary")


def audit():
    from . import alignment_design as design

    if tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}:
        raise ValueError("Different AF widths")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or any(np.any(np.sum(t*t, axis=1) > .5+TOL)
                                             for t in ((x[:, :192], x[:, 192:]) if width == 1248 else (x,)))):
            raise ValueError("Invalid AF observation, block energy or fallback")
    np.testing.assert_array_equal(codes["AF"][:, :192], codes["AFdot"])
    np.testing.assert_array_equal(codes["AF"][:, 192:], codes["AFwedge"])
    np.testing.assert_array_equal(codes["AFrrank"][:, 192:], codes["AFwedge"])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac)
        rows.append(row)
        print("AF", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("alignment_verify", report)
