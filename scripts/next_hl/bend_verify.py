"""Independent grouped-fit check of AI with explicit transverse matrices and temporal inner products."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design
from .alignment_verify import _beats, _error, _selected, SAMPLE, TOL
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AI=336, AIshift=336, AIsym=336, AIsame=336, AIq=192, AIr=144, AIoff=0)
CONTROLS = ("AIshift", "AIsym", "AIsame")
ORDERED = ("AI", "AIshift", "AIsym")
IDENTITIES = ("projection", "centered", "symmetric", "same_phase", "lag_symmetric",
              "reverse", "parallel", "shift_axes", "shift_steps", "cross_term",
              "regular_energy", "attenuated_energy", "gain", "shrink", "statistics")
CHECKS = (*WIDTHS, "u", "r", "q", "Irel", *IDENTITIES, "cpu")
STAT_NAMES = ("beats", "gain_cap", "tiny", "target", "target_hit", "actual", "sum_abs_error",
              "max_error", "max_regular_error", "max_gain", "max_rule_error")


def _projectors(axis):
    """Explicit regularized transverse maps. This path is independent of the deployed formula."""
    norm = np.sum(axis**2, axis=2)[..., None, None]
    return (norm*np.eye(12)-axis[..., :, None]*axis[..., None, :])/(norm+1/144)


def _geometry(x, check):
    """Compute S via AH's lag, and G via a difference of sum/difference powers."""
    n = x.shape[1]
    if n not in (12, 16):
        raise ValueError("Unexpected AI segment length")
    mu = x.mean(1, keepdims=True)
    z = x-mu
    edge = np.eye(n, k=1)
    edge[0, 0] = edge[-1, -1] = .5
    lag = mu.swapaxes(1, 2) @ mu + (z.swapaxes(1, 2) @ edge) @ z/n
    s = (lag+lag.swapaxes(1, 2))/2
    step = x[:, 1:]-x[:, :-1]
    moment = x.swapaxes(1, 2) @ x/n
    check("lag_symmetric", s, moment-step.swapaxes(1, 2) @ step/(2*n))
    check("same_phase", moment, mu.swapaxes(1, 2) @ mu+z.swapaxes(1, 2) @ z/n)
    phase = np.arange(n-2)
    shifted = (phase+(n-2)//2) % (n-2)
    if not np.array_equal(shifted[shifted], phase) or np.any(shifted == phase):
        raise ValueError("AI shift must be a fixed-point-free involution")
    maps = _projectors(x[:, 1:-1])
    matrices, pairs = [], []
    for index in (phase, shifted):
        axis = x[:, index+1]
        p = _projectors(axis)
        check("shift_axes", p[:, index], maps)
        # Only projectors move. Each incoming and outgoing vector uses its original edge.
        before = x[:, 1:-1]-x[:, :-2]
        after = x[:, 2:]-x[:, 1:-1]
        check("shift_steps", before, step[:, :-1])
        check("shift_steps", after, step[:, 1:])
        a, b = ((d[..., None, :] @ p).squeeze(-2) for d in (before, after))
        for v in (a, b):
            check("parallel", (v*axis).sum(2), np.zeros(v.shape[:2]))
        check("parallel", axis[..., None, :] @ p, np.zeros_like(axis[..., None, :]))
        plus, minus = a+b, a-b
        add = (plus.swapaxes(1, 2) @ plus-minus.swapaxes(1, 2) @ minus)/(8*n)
        exact = (a.swapaxes(1, 2) @ b+b.swapaxes(1, 2) @ a)/(4*n)
        check("cross_term", add, exact)
        matrices.append(s+add)
        pairs.append((a, b))
    matrices.append(s)
    for m in matrices:
        check("symmetric", m, m.swapaxes(1, 2))
    return matrices, pairs


def _reference(u, r, diagnostic=None):
    """Reconstruct the two projections with independently ordered temporal dot products."""
    errors = dict.fromkeys(IDENTITIES, 0.)
    if not len(u):
        return {k: np.zeros(n) for k, n in WIDTHS.items()}, errors

    def check(key, x, y):
        errors[key] = max(errors[key], _error(x, y))

    def pool(block):
        check("centered", block.sum(1), np.zeros((len(u), 12)))
        med = np.median(block, axis=0).reshape(-1)
        e = med @ med
        code = med / np.sqrt(2*e+1/72)
        check("shrink", code @ code, e/(2*e+1/72))
        return code

    def contrast(y, x, side):
        n = x.shape[1]
        c = (y-y.mean(axis=1, keepdims=True))/np.sqrt(y.shape[1])
        w = (c @ x.swapaxes(1, 2)) @ x/n
        nw = np.linalg.norm(w, axis=(1, 2))
        matrices, pairs = _geometry(x, check)
        reverse, back = _geometry(x[:, ::-1], check)
        for (a, b), (ra, rb) in zip(pairs, back, strict=True):
            check("reverse", ra, -b[:, ::-1])
            check("reverse", rb, -a[:, ::-1])
        codes = []
        for i, mat in enumerate(matrices):
            check("reverse", mat, reverse[i])
            # Temporal dots apply the additions without multiplying by the completed G.
            v = c @ matrices[-1]
            if i < 2:
                a, b = pairs[i]
                v = v+((c @ a.swapaxes(1, 2)) @ b+(c @ b.swapaxes(1, 2)) @ a)/(4*n)
            check("projection", v, c @ mat)
            nv = np.linalg.norm(v, axis=(1, 2))
            denom = np.maximum(np.maximum(nv, nw/12), 1e-12)
            gain = nw/denom
            check("gain", gain, np.clip(gain, 0., 12.))
            result = v*gain[:, None, None]
            actual = np.sum(result**2, axis=(1, 2))
            hit = denom > nv
            err = abs(actual-nw**2)
            check("regular_energy", actual[~hit], nw[~hit]**2)
            check("attenuated_energy", actual, (nw*(nv/denom))**2)
            if diagnostic is not None:
                expected = np.array([len(w), np.sum(hit & (nw/12 >= 1e-12)),
                                     np.sum(hit & (nw/12 < 1e-12)), np.sum(nw**2), np.sum(nw[hit]**2),
                                     np.sum(actual), err.sum(), err.max(), err[~hit].max(initial=0.),
                                     gain.max(), np.max(abs(actual-(gain*nv)**2))])
                check("statistics", expected, diagnostic[i, side])
            codes.append(pool(result))
        return [*codes, pool(w)]

    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    qrs, rep = contrast(u, b, 0), contrast(b, u, 1)
    out = {name: np.r_[x, y] for name, x, y in zip((*ORDERED, "AIsame"), qrs, rep, strict=True)}
    out.update(AIq=qrs[0], AIr=rep[0], AIoff=np.empty(0))
    return out, errors


def _energy_summary(stats):
    """The first seven fields add over strips. The final four are maxima."""
    out = {}
    for i, name in enumerate(ORDERED):
        out[name] = {}
        for j, side in enumerate(("Q", "R")):
            s = stats[:, i, j]
            values = [*s[:, :7].sum(0), *s[:, 7:].max(0)]
            row = {k: int(v) if h < 3 else float(v)
                   for h, (k, v) in enumerate(zip(STAT_NAMES, values, strict=True))}
            row["hits"] = row["gain_cap"]+row["tiny"]
            row["strips"] = int(np.any(s[:, 1:3] > 0, axis=1).sum())
            row["target_fraction"] = row["target_hit"]/row["target"] if row["target"] else 0.
            out[name][side] = row
    return out


def _controls(codes, valid):
    """Account for actual changes separately in Q and R after medians and shrinkage."""
    base = codes["AI"][valid]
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
    from . import bend_design as design

    valid, sample, fallback = _selected(ids, supported, ac)
    errors = dict.fromkeys(CHECKS, 0.)
    hit = ids[np.any(stats[ids, :, :, 1:3] > 0, axis=(1, 2, 3))]
    extra = np.setdiff1d(hit, sample)
    with _modules(_compile("inference.py", design.source("AI"))) as pkg:
        for j in np.r_[sample, extra]:
            u, r, q = _beats(waves[j])
            if bool(len(u)) != supported[j]:
                raise ValueError("Different I beat support")
            actual = pkg.inference._ai_beats(waves[j])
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
    return dict(outer=i, support=len(valid), missing=len(ids)-len(valid), direct=SAMPLE,
                ac_missing=int((~ac[ids]).sum()), missing_both=int((~ac[ids] & ~supported[ids]).sum()),
                checked=len(sample), extra_checked=len(extra), hit_strips=len(hit),
                energy=_energy_summary(stats[ids]), errors=errors, perturbations=_controls(codes, valid))


def _energy_totals(rows):
    out = {}
    for name in ORDERED:
        out[name] = {}
        for side in ("Q", "R"):
            blocks = [r["energy"][name][side] for r in rows]
            for r, d in zip(rows, blocks, strict=True):
                if (set(d) != set(STAT_NAMES) | {"strips", "hits", "target_fraction"}
                        or not all(np.isfinite(x) and x >= 0 for x in d.values())
                        or d["beats"] < r["support"] or d["hits"] != d["gain_cap"]+d["tiny"]
                        or not d["strips"] <= d["hits"] <= d["beats"] or d["strips"] > r["hit_strips"]
                        or not d["target"] > 0 or d["target_hit"] > d["target"]+TOL
                        or d["target_fraction"] != d["target_hit"]/d["target"]
                        or d["max_gain"] > 12+TOL or d["max_regular_error"] >= TOL or d["max_rule_error"] >= TOL
                        or d["max_error"] > d["sum_abs_error"]+TOL
                        or abs(d["target"]-d["actual"]-d["sum_abs_error"]) >= TOL
                        or d["sum_abs_error"] > d["target_hit"]+TOL
                        or (not d["hits"] and (d["target_hit"] or d["max_error"] >= TOL))
                        or (d["hits"] > 0 and not d["strips"])):
                    raise ValueError("Inconsistent AI attenuation or energy")
            total = {k: (max if k.startswith("max_") else sum)(b[k] for b in blocks)
                     for k in (*STAT_NAMES, "hits", "strips")}
            total["target_fraction"] = total["target_hit"]/total["target"]
            out[name][side] = total
    for r, before in zip(rows, _read("ag_moments")["folds"], strict=True):
        for side in ("Q", "R"):
            for name in ORDERED:
                b = r["energy"][name][side]
                if (b["beats"] != before["beats"]
                        or abs(b["target"]/b["beats"]-before[side]["energy"][0][0]) >= TOL):
                    raise ValueError("AI target energy differs from AG")
    return out


def _summary(rows):
    prior = _read("transfer_verify")["folds"]
    counts = ("support", "missing", "direct", "ac_missing", "missing_both", "checked")
    for i, r, before in zip(FOLDS, rows, prior, strict=True):
        if (r["outer"] != i or any(r[k] != before[k] for k in counts) or r["direct"] != SAMPLE
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["perturbations"]) != set(CONTROLS)
                or not 0 <= r["extra_checked"] <= r["hit_strips"] <= r["support"]
                or set(r["energy"]) != set(ORDERED)):
            raise ValueError("Changed AI verification or support")
        for name, p in r["perturbations"].items():
            nd, nw = p["q_changed"], p["r_changed"]
            d, w = p["q_rms_distance"], p["r_rms_distance"]
            if (not 0 < nd <= p["changed"] <= r["support"] or not 0 <= nw <= p["changed"]
                    or not 0 < d < np.sqrt(2) or not 0 <= w < np.sqrt(2)
                    or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                    or abs(d*d + w*w - p["rms_distance"]**2) >= TOL
                    or not nd or not nw or max(nd, nw) > p["changed"]):
                raise ValueError("Invalid AI perturbation")
    totals = {k: sum(r[k] for r in rows) for k in counts}
    if totals["support"] + totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    extra = sum(r["extra_checked"] for r in rows)
    return dict(**totals, extra_checked=extra, total_checked=totals["checked"]+extra,
                hit_strips=sum(r["hit_strips"] for r in rows), energy=_energy_totals(rows),
                max_error=max(max(r["errors"].values()) for r in rows))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AI verification summary")


def audit():
    from . import bend_design as design, transfer_design

    if (tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}
            or STAT_NAMES != design.STATS):
        raise ValueError("Different AI widths")
    nested.verify_inputs()
    _, fold = observe.index()
    waves, dictionaries = observe.raw_data(), observe.dictionaries()
    counts, _ = occupancy_design.support(fold)
    ac = (counts >= 200) & (counts < 980)
    supported, codes = design.support(fold), design.load((0,), fold)
    stats = design.diagnostics(fold)
    np.testing.assert_array_equal(codes["AIsame"].view(np.uint64),
                                  transfer_design.load((0,), fold)["AG"].view(np.uint64))
    old = blocks.load_blocks(["I"])["Irel"]
    for k, width in WIDTHS.items():
        x = codes[k]
        if (x.shape != (len(fold), width) or x.dtype != np.float64 or not np.isfinite(x).all()
                or x[~supported].any() or any(np.any(np.sum(t*t, axis=1) > .5+TOL)
                                             for t in ((x[:, :192], x[:, 192:]) if width == 336 else (x,)))):
            raise ValueError("Invalid AI observation, block energy or fallback")
    np.testing.assert_array_equal(codes["AI"][:, :192], codes["AIq"])
    np.testing.assert_array_equal(codes["AI"][:, 192:], codes["AIr"])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac, stats)
        rows.append(row)
        print("AI", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("bend_verify", report)
    for name, sides in report["summary"]["energy"].items():
        for side, row in sides.items():
            print(name, side, "attenuated", row["hits"], "/", row["beats"],
                  "target fraction", row["target_fraction"], "max energy error", row["max_error"])
