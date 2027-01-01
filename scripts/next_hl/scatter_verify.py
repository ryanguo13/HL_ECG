"""Independent grouped-fit replay of AK using full coordinate-space scatter matrices."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design
from .alignment_verify import _beats, _error, SAMPLE, TOL
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AK=336, AKshift=336, AKdiag=336, AKsame=336, AKq=192, AKr=144, AKoff=0)
CONTROLS = ("AKshift", "AKdiag", "AKsame")
ADJUSTED = ("AK", "AKshift", "AKdiag")
IDENTITIES = ("centered", "same_phase", "clip", "shift_marginals", "diagonal", "trace",
              "attenuation", "bounds", "equation", "shrink", "energy", "statistics")
CHECKS = (*WIDTHS, "u", "r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "trace", "center2", "adjusted2", "target", "actual", "delta2",
              "marginal_error", "diagonal_error", "trace_error", "equation_error")


def _reference(u, r, diagnostic=None):
    """Rebuild W by temporal dot products, then solve in 192 and 144 dimensions."""
    errors = dict.fromkeys(IDENTITIES, 0.)
    k = len(u)

    def check(key, x, y):
        errors[key] = max(errors[key], _error(x, y))

    if not k:
        if diagnostic is not None:
            check("statistics", diagnostic, np.zeros((3, 2, len(STAT_NAMES))))
        return {name: np.zeros(n) for name, n in WIDTHS.items()}, errors

    def block(y, x, side):
        n, m = y.shape[1], x.shape[1]
        c = (y-y.mean(1, keepdims=True))/np.sqrt(n)
        w = (c @ x.swapaxes(1, 2)) @ x/m
        check("centered", w.sum(1), np.zeros((k, 12)))
        check("same_phase", w, c @ (x.swapaxes(1, 2) @ x/m))
        flat = w.reshape(k, -1)
        h = np.median(flat, axis=0)
        e = h @ h
        same = h/np.sqrt(2*e+1/72)
        target = same @ same
        check("shrink", target, e/(2*e+1/72))
        d = len(h)
        trace = 0.
        if k >= 5:
            lengths = np.linalg.norm(flat-h, axis=1)
            radius = np.median(lengths)
            l = np.stack([v if t <= radius else v*(radius/t)
                          for v, t in zip(flat-h, lengths, strict=True)])/np.sqrt(k)
            check("clip", np.linalg.norm(l, axis=1)*np.sqrt(k), np.minimum(lengths, radius))
            shift = np.empty_like(l)
            for col in range(d):
                i, j = divmod(col, 12)
                shift[:, col] = np.roll(l[:, col], -(i*(7+i)+j*(5+3*i+2*j)))
            check("shift_marginals", np.sort(shift, axis=0), np.sort(l, axis=0))
            scatter = l.T @ l
            trace = np.trace(scatter)
            check("trace", trace, np.mean(np.minimum(lengths, radius)**2))
            matrices = (scatter, shift.T @ shift, np.diag(scatter.diagonal()))
        codes = []
        for index in range(3):
            if k < 5:
                a, code = h, same
            else:
                s = matrices[index]
                check("diagonal", s.diagonal(), scatter.diagonal())
                check("trace", np.trace(s), trace)
                rho = np.trace(s)+1/144
                system = np.eye(d)+s/rho
                a = np.linalg.solve(system, h)
                check("equation", system @ a, h)
                eigenvalues = np.linalg.eigvalsh(s)
                gain = rho/(rho+eigenvalues)
                check("attenuation", gain, np.clip(gain, .5, 1.))
                check("bounds", np.linalg.norm(a), np.clip(np.linalg.norm(a), np.sqrt(e)/2, np.sqrt(e)))
                code = a*np.linalg.norm(same)/np.linalg.norm(a) if e else np.zeros(d)
            check("energy", code @ code, target)
            codes.append(code)
            if diagnostic is not None:
                expected = np.array([k, trace, e, a @ a, target, code @ code, (code-same) @ (code-same),
                                     0., 0., 0., 0.])
                check("statistics", expected, diagnostic[index, side])
        return [*codes, same]

    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    qrs, rep = block(u, b, 0), block(b, u, 1)
    out = {name: np.r_[x, y] for name, x, y in zip((*ADJUSTED, "AKsame"), qrs, rep, strict=True)}
    out.update(AKq=qrs[0], AKr=rep[0], AKoff=np.empty(0))
    return out, errors


def _selected(ids, beats, ac):
    eligible = ids[beats[ids] >= 5]
    if len(eligible) < SAMPLE:
        raise ValueError("Insufficient AK support")
    direct = eligible[np.linspace(0, len(eligible)-1, SAMPLE, dtype=int)]
    fallback = ids[(beats[ids] < 5) | ~ac[ids]]
    return direct, np.union1d(direct, fallback), fallback


def _energy_summary(stats):
    result = {}
    for i, name in enumerate(ADJUSTED):
        result[name] = {}
        for j, side in enumerate(("Q", "R")):
            s = stats[:, i, j]
            eligible = (s[:, 0] >= 5) & (s[:, 2] > 0)
            ratio = np.sqrt(s[eligible, 3]/s[eligible, 2])
            values = [*s[:, :7].sum(0), *s[:, 7:].max(0)]
            row = {k: int(v) if k == "beats" else float(v)
                   for k, v in zip(STAT_NAMES, values, strict=True)}
            row.update(min_ratio=float(ratio.min(initial=1.)), max_ratio=float(ratio.max(initial=0.)),
                       max_energy_error=float(abs(s[:, 4]-s[:, 5]).max()))
            result[name][side] = row
    return result


def _controls(codes, valid):
    base = codes["AK"][valid]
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


def _fold(i, ids, waves, dictionary, codes, old, supported, ac, stats):
    from . import scatter_design as design

    beats = stats[:, 0, 0, 0].astype(int)
    valid = ids[supported[ids]]
    short = valid[beats[valid] < 5]
    direct, sample, fallback = _selected(ids, beats, ac)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AK"))) as pkg:
        for j in sample:
            u, r, q = _beats(waves[j])
            if len(u) != beats[j] or bool(len(u)) != supported[j]:
                raise ValueError("Different I beat support")
            actual = pkg.inference._ak_beats(waves[j])
            for key, x, y in zip(("u", "r", "q"), (u, r, q), actual, strict=True):
                errors[key] = max(errors[key], _error(x, y))
            suffix = (np.r_[np.median(r, axis=0).ravel(), np.median(r*q[:, None], axis=0).ravel()]
                      if len(q) else np.zeros(288))
            errors["Irel"] = max(errors["Irel"], _error(suffix, old[j, -288:]))
            expected, identities = _reference(u, r, stats[j])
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
    return dict(outer=i, support=len(valid), missing=len(ids)-len(valid), direct=len(direct),
                short=len(short), ac_missing=int((~ac[ids]).sum()),
                missing_both=int((~ac[ids] & ~supported[ids]).sum()),
                short_ac_missing=int((~ac[short]).sum()), direct_ac_missing=int((~ac[direct]).sum()),
                checked=len(sample), energy=_energy_summary(stats[ids]), errors=errors,
                perturbations=_controls(codes, valid))


def _energy_totals(rows):
    out = {}
    fields = (*STAT_NAMES, "min_ratio", "max_ratio", "max_energy_error")
    moments = _read("ag_moments")["folds"]
    for name in ADJUSTED:
        out[name] = {}
        for side in ("Q", "R"):
            pieces = [r["energy"][name][side] for r in rows]
            total = {}
            for r, b, old in zip(rows, pieces, moments, strict=True):
                baseline = r["energy"]["AK"][side]
                if (set(b) != set(fields) or not all(np.isfinite(x) and x >= 0 for x in b.values())
                        or b["beats"] != old["beats"] or b["beats"] < 5*(r["support"]-r["short"])+r["short"]
                        or any(b[key] != baseline[key] for key in ("trace", "center2", "target"))
                        or not .5-TOL < b["min_ratio"] <= b["max_ratio"] < 1.+TOL
                        or not .25*b["center2"]-TOL < b["adjusted2"] < b["center2"]+TOL
                        or not 0 < b["target"] < .5*r["support"]+TOL
                        or abs(b["target"]-b["actual"]) >= TOL
                        or not 0 < b["delta2"] <= 4*b["target"]+TOL
                        or b["marginal_error"] or max(v for k, v in b.items() if k.endswith("_error")) >= TOL):
                    raise ValueError("Inconsistent AK scatter or energy")
                if name == "AK":
                    rms = r["perturbations"]["AKsame"][side.lower()+"_rms_distance"]
                    if abs(b["delta2"]-rms**2*r["support"]) >= TOL:
                        raise ValueError("AK perturbation and energy differ")
            for key in fields:
                reduce = min if key == "min_ratio" else max if key.endswith("_error") or key == "max_ratio" else sum
                total[key] = reduce(b[key] for b in pieces)
            out[name][side] = total
    return out


def _summary(rows):
    prior = _read("transfer_verify")["folds"]
    fixed = ("support", "missing", "direct", "ac_missing", "missing_both")
    counts = (*fixed, "short", "short_ac_missing", "direct_ac_missing", "checked")
    for i, r, before in zip(FOLDS, rows, prior, strict=True):
        n = r["support"]-r["short"]
        if (r["outer"] != i or any(r[k] != before[k] for k in fixed) or r["direct"] != SAMPLE
                or any(type(r[k]) is not int or r[k] < 0 for k in counts)
                or n < SAMPLE or r["short_ac_missing"] > r["short"] or r["direct_ac_missing"] > SAMPLE
                or r["missing_both"]+r["short_ac_missing"]+r["direct_ac_missing"] > r["ac_missing"]
                or r["checked"] != (SAMPLE+r["missing"]+r["short"]+r["ac_missing"]
                                    -r["missing_both"]-r["short_ac_missing"]-r["direct_ac_missing"])
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["perturbations"]) != set(CONTROLS) or set(r["energy"]) != set(ADJUSTED)
                or any(set(sides) != {"Q", "R"} for sides in r["energy"].values())):
            raise ValueError("Changed AK verification or support")
        for p in r["perturbations"].values():
            nd, nw = p["q_changed"], p["r_changed"]
            d, w = p["q_rms_distance"], p["r_rms_distance"]
            if (not 0 < nd <= p["changed"] <= n or not 0 < nw <= p["changed"] <= nd+nw
                    or not 0 < d < np.sqrt(2) or not 0 < w < np.sqrt(2)
                    or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                    or abs(d*d + w*w - p["rms_distance"]**2) >= TOL):
                raise ValueError("Invalid AK perturbation")
            energy = sum(b["target"] for b in r["energy"]["AK"].values())/r["support"]
            if abs(2*(energy-p["mean_dot"])-p["rms_distance"]**2) >= TOL:
                raise ValueError("AK dot product differs from matched energy")
    totals = {k: sum(r[k] for r in rows) for k in counts}
    if totals["support"]+totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    energy = _energy_totals(rows)
    maximum = max(max(r["errors"].values()) for r in rows)
    worst = max(v for sides in energy.values() for b in sides.values() for k, v in b.items() if k.endswith("_error"))
    return dict(**totals, energy=energy, max_error=max(maximum, worst))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AK verification summary")


def audit():
    from . import scatter_design as design, transfer_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS):
        raise ValueError("Different AK widths")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    stats = design.diagnostics(fold)
    np.testing.assert_array_equal(codes["AKsame"].view(np.uint64),
                                  transfer_design.load((0,), fold)["AG"].view(np.uint64))
    beats = stats[:, 0, 0, 0]
    np.testing.assert_array_equal(beats > 0, supported)
    for name in ADJUSTED:
        np.testing.assert_array_equal(codes[name][beats < 5], codes["AKsame"][beats < 5])
        for sl in (slice(0, 192), slice(192, None)):
            _error(np.sum(codes[name][:, sl]**2, axis=1), np.sum(codes["AKsame"][:, sl]**2, axis=1))
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or any(np.any(np.sum(t*t, axis=1) > .5+TOL)
                                             for t in ((x[:, :192], x[:, 192:]) if width == 336 else (x,)))):
            raise ValueError("Invalid AK observation, block energy or fallback")
    np.testing.assert_array_equal(codes["AK"][:, :192], codes["AKq"])
    np.testing.assert_array_equal(codes["AK"][:, 192:], codes["AKr"])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AK", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("scatter_verify", report)
    print("AK checked", report["summary"]["checked"], "maximum error", report["summary"]["max_error"])
