"""Independent grouped-fit replay of AE using direct lead outer products."""

from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth
from . import blocks, nested, observe, occupancy_design, orientation_design as design
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AE=1584, AEamp=1584, AEsort=1584, AEpool=1584, AEsym=792, AEskew=792, AEoff=0)
CONTROLS = ("AEamp", "AEsort", "AEpool")
CHECKS = (*WIDTHS, "r", "q", "Irel", "energy", "amplitude", "sorted", "cpu")
SAMPLE = 32
TOL = 2e-10


def _error(x, y):
    if x.shape != y.shape:
        raise ValueError("Unexpected AE shape")
    err = float(np.max(abs(x-y), initial=0.))
    if not err < TOL:
        raise ValueError(f"AE independent replay failed: {err}")
    return err


def _beats(wave):
    """Use A's original detector and bounds, reconstruct I's sampling one beat at a time."""
    x = np.asarray(wave, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    peaks, phases = [], []
    if centers.size:
        trace = _a_smooth(np.where(ok[:, None], x, 0.), 3, axis=1)
        beats = np.stack([trace[:, c-80:c+81] for c in centers])
        baseline = beats[:, :, 25:41].mean(2)
        beats -= baseline[:, :, None]
        bounds = _a_bounds(beats, ok)
        last_rr = np.median(np.diff(centers)) if len(centers) > 1 else 500.
        for j, (center, (on, off)) in enumerate(zip(centers, bounds, strict=True)):
            if on < 0:
                continue
            following = j+1 < len(centers)
            rr = centers[j+1] - center if following else last_rr
            anchor = center-80+off
            start = anchor + 10
            stop = anchor + min(200, int(11*rr/20))
            if following:
                stop = min(stop, centers[j+1]-60)
            if stop >= 5000 or stop-start < 30:
                continue
            qrs = beats[j, :, on:off]
            peak = qrs[np.arange(12), np.argmax(abs(qrs), axis=1)]
            ticks = np.arange(stop-start+1)
            at = np.linspace(0., stop-start, 12)
            v = np.stack([np.interp(at, ticks, lead) for lead in trace[:, start:stop+1]], axis=1)
            peaks.append(np.tanh(peak/.3))
            phases.append(np.tanh((v-baseline[j])/.1))
    return np.asarray(peaks).reshape(-1, 12), np.asarray(phases).reshape(-1, 12, 12)


def _reference(q, r):
    """Form 12 by 12 arrays before selecting off-diagonal elements, including controls."""
    checks = dict(energy=0., amplitude=0., sorted=0.)
    if not len(q):
        return {k: np.zeros(n) for k, n in WIDTHS.items()}, checks
    a, b = (x / np.sqrt(1. + np.linalg.norm(x, axis=-1, keepdims=True)**2) for x in (q, r))
    i, j = zip(*combinations(range(12), 2), strict=True)
    sorted_b = np.take_along_axis(b, np.argsort(b, axis=1), axis=1)
    checks["sorted"] = _error(sorted_b, np.sort(b, axis=1))
    expected = {}
    for name, left, right in (("AE", a, b), ("AEamp", abs(a), b), ("AEsort", a, sorted_b),
                              ("AEpool", np.median(a, axis=0)[None], np.median(b, axis=0)[None])):
        outer = np.einsum("ki,kpj->kpij", left, right)
        reverse = outer.swapaxes(2, 3)
        s = ((outer + reverse)/np.sqrt(24.))[:, :, i, j]
        d = ((outer - reverse)/np.sqrt(24.))[:, :, i, j]
        energy = np.sum(outer[:, :, ~np.eye(12, dtype=bool)]**2, axis=(1, 2))/12
        checks["energy"] = max(checks["energy"], _error(energy, (s*s + d*d).sum((1, 2))))
        if name == "AE":
            magnitude, baseline = abs(outer), energy
        elif name != "AEpool":
            checks["energy"] = max(checks["energy"], _error(energy, baseline))
            if name == "AEamp":
                checks["amplitude"] = _error(abs(outer), magnitude)
            else:
                checks["sorted"] = max(checks["sorted"], _error(np.sort(outer, axis=1), np.sort(
                    np.einsum("ki,kpj->kpij", a, b), axis=1)))
        joined = np.column_stack((s.reshape(len(left), -1), d.reshape(len(left), -1)))
        expected[name] = np.median(joined, axis=0)
    expected.update(AEsym=expected["AE"][:792], AEskew=expected["AE"][792:], AEoff=np.empty(0))
    return expected, checks


def _controls(codes, selected):
    """Full held-out support. Count changes after medians, independently for each control."""
    result = {}
    a = codes["AE"][selected]
    for name in CONTROLS:
        b = codes[name][selected]
        delta = np.linalg.norm(a-b, axis=1)
        result[name] = dict(changed=int((delta > TOL).sum()),
                            rms_distance=float(np.sqrt(np.mean(delta**2))),
                            mean_dot=float(np.mean(np.sum(a*b, axis=1))))
    return result


def _selected(ids, supported, ac):
    valid = ids[supported[ids]]
    if len(valid) < SAMPLE:
        raise ValueError("Insufficient supported AE observations")
    direct = valid[np.linspace(0, len(valid)-1, SAMPLE, dtype=int)]
    fallback = ids[~supported[ids] | ~ac[ids]]
    return valid, np.union1d(direct, fallback), fallback


def _fold(i, ids, waves, dictionary, codes, old, supported, ac):
    valid, sample, fallback = _selected(ids, supported, ac)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AE"))) as pkg:
        for j in sample:
            q, r = _beats(waves[j])
            if bool(len(q)) != supported[j]:
                raise ValueError("Changed I beat support")
            stored_r, stored_q = pkg.inference._ae_beats(waves[j])
            errors["q"] = max(errors["q"], _error(q, stored_q))
            errors["r"] = max(errors["r"], _error(r, stored_r))
            suffix = (np.r_[np.median(r, axis=0).ravel(), np.median(r*q[:, None], axis=0).ravel()]
                      if len(q) else np.zeros(288))
            errors["Irel"] = max(errors["Irel"], _error(suffix, old[j, -288:]))
            expected, checks = _reference(q, r)
            for k, value in checks.items():
                errors[k] = max(errors[k], value)
            for k, value in expected.items():
                errors[k] = max(errors[k], _error(value, codes[k][j]))
    for name, width in WIDTHS.items():
        with _modules(_compile("inference.py", design.source(name))) as pkg:
            for j in fallback:
                vector = pkg.inference.features(waves[j], dictionary)
                if (vector.shape != (4310 + width,) or not np.isfinite(vector).all()
                        or (not ac[j] and vector[1895:3671].any())
                        or (not supported[j] and vector[3671:-639].any())):
                    raise ValueError("CPU fallback changed")
                errors["cpu"] = max(errors["cpu"], _error(vector[3671:-639], codes[name][j]),
                                    _error(vector[-639:], old[j]))
    return dict(outer=i, support=len(valid), missing=len(ids)-len(valid), direct=SAMPLE,
                ac_missing=int((~ac[ids]).sum()), missing_both=int((~ac[ids] & ~supported[ids]).sum()),
                checked=len(sample), errors=errors, perturbations=_controls(codes, valid))


def _summary(rows):
    ref = _read("cross_verify")["folds"]
    for i, r, before in zip(FOLDS, rows, ref, strict=True):
        n = r["support"] + r["missing"]
        missing = r["missing"] + r["ac_missing"] - r["missing_both"]
        if (r["outer"] != i or n != before["support"] + before["missing"]
                or r["ac_missing"] != before["missing"] or not 0 <= r["missing_both"] <= min(
                    r["ac_missing"], r["missing"]) or r["direct"] != SAMPLE or r["support"] < SAMPLE
                or not max(missing, SAMPLE+r["missing"]) <= r["checked"] <= min(n, missing+SAMPLE)
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["perturbations"]) != set(CONTROLS)):
            raise ValueError("Invalid AE verification or support")
        for p in r["perturbations"].values():
            if (not 0 < p["changed"] <= r["support"] or not 0 < p["rms_distance"] < 4
                    or not abs(p["mean_dot"]) < 4):
                raise ValueError("Invalid AE perturbation")
    totals = {k: sum(r[k] for r in rows) for k in ("support", "missing", "direct", "ac_missing",
                                                   "missing_both", "checked")}
    if totals["support"] + totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    return dict(**totals, max_error=max(max(r["errors"].values()) for r in rows))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AE verification summary")


def audit():
    if tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}:
        raise ValueError("Changed AE widths")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    # No statistics or dictionaries enter AE itself. The single set of codes is shared.
    supported, codes = design.support(fold), design.load((0,), fold)
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any()):
            raise ValueError("Invalid AE fallback or data")
    np.testing.assert_array_equal(codes["AE"][:, :792], codes["AEsym"])
    np.testing.assert_array_equal(codes["AE"][:, 792:], codes["AEskew"])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac)
        rows.append(row)
        print("AE", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("orientation_verify", report)
