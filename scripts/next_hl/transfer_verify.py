"""Independent grouped-fit check of AG through pairwise temporal inner products."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import blocks, nested, observe, occupancy_design
from .alignment_verify import _beats, _error, _rank, _selected, SAMPLE, TOL
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AG=336, AGturn=336, AGiso=336, AGrank=336, AGq=192, AGr=144, AGoff=0)
CONTROLS = ("AGturn", "AGiso", "AGrank")
IDENTITIES = ("projection", "centered", "spectrum", "iso_energy", "rank_energy", "shrink")
CHECKS = (*WIDTHS, "u", "r", "q", "Irel", *IDENTITIES, "cpu")


def _reference(u, r):
    """Use time-by-time inner products. Never import the candidate equations."""
    errors = dict.fromkeys(IDENTITIES, 0.)
    if not len(u):
        return {k: np.zeros(n) for k, n in WIDTHS.items()}, errors

    def check(key, x, y):
        errors[key] = max(errors[key], _error(x, y))

    def pool(data):
        m = np.median(data, axis=0).reshape(-1)
        e = m @ m
        z = m / np.sqrt(2*e + 1/72)
        check("shrink", z @ z, e / (2*e + 1/72))
        return z

    def energy(x):
        return (x*x).sum((1, 2))

    def contrast(x, other):
        n, p = x.shape[1], other.shape[1]
        centered = ((np.eye(n) - np.ones((n, n))/n) @ x) / np.sqrt(n)
        def direct(y):
            return (centered @ y.transpose(0, 2, 1)) @ y / p
        def moment(y):
            return y.transpose(0, 2, 1) @ y / p
        turned = other[:, :, np.r_[6:12, :6]]
        base, control = direct(other), direct(turned)
        check("projection", base, centered @ moment(other))
        check("projection", control, centered @ moment(turned))
        check("spectrum", np.linalg.eigvalsh(moment(other)), np.linalg.eigvalsh(moment(turned)))
        ranked = base[_rank(x)]
        scale = np.sqrt(energy(centered))
        ratio = np.divide(np.sqrt(energy(base)), scale, out=np.zeros_like(scale), where=scale > 0)
        iso = centered * ratio[:, None, None]
        check("iso_energy", energy(base), energy(iso))
        check("rank_energy", energy(base), energy(ranked))
        for block in (base, control, iso, ranked):
            check("centered", block.sum(axis=1), np.zeros((len(u), 12)))
        return [pool(block) for block in (base, control, iso, ranked)]

    b = r / np.sqrt(1 + np.sum(r*r, axis=2, keepdims=True))
    qrs, rep = contrast(u, b), contrast(b, u)
    out = {name: np.r_[a, b_] for name, a, b_ in zip(("AG", *CONTROLS), qrs, rep, strict=True)}
    out.update(AGq=qrs[0], AGr=rep[0], AGoff=np.empty(0))
    return out, errors


def _controls(codes, valid):
    """Account for actual changes separately in Q and R after medians and shrinkage."""
    base = codes["AG"][valid]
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


def _fold(i, ids, waves, dictionary, codes, old, supported, ac):
    from . import transfer_design as design

    valid, sample, fallback = _selected(ids, supported, ac)
    errors = dict.fromkeys(CHECKS, 0.)
    with _modules(_compile("inference.py", design.source("AG"))) as pkg:
        for j in sample:
            u, r, q = _beats(waves[j])
            if bool(len(u)) != supported[j]:
                raise ValueError("Different I beat support")
            actual = pkg.inference._ag_beats(waves[j])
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
    prior = _read("alignment_verify")["folds"]
    counts = ("support", "missing", "direct", "ac_missing", "missing_both", "checked")
    for i, r, before in zip(FOLDS, rows, prior, strict=True):
        if (r["outer"] != i or any(r[k] != before[k] for k in counts) or r["direct"] != SAMPLE
                or set(r["errors"]) != set(CHECKS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["perturbations"]) != set(CONTROLS)):
            raise ValueError("Changed AG verification or support")
        for name, p in r["perturbations"].items():
            nd, nw = p["q_changed"], p["r_changed"]
            d, w = p["q_rms_distance"], p["r_rms_distance"]
            if (not 0 < nd <= p["changed"] <= r["support"] or not 0 <= nw <= p["changed"]
                    or not 0 < d < np.sqrt(2) or not 0 <= w < np.sqrt(2)
                    or not 0 < p["rms_distance"] < 2 or not abs(p["mean_dot"]) < 1
                    or abs(d*d + w*w - p["rms_distance"]**2) >= TOL
                    or not nd or not nw or max(nd, nw) > p["changed"]):
                raise ValueError("Invalid AG perturbation")
    totals = {k: sum(r[k] for r in rows) for k in counts}
    if totals["support"] + totals["missing"] != 17072 or totals["ac_missing"] != 26:
        raise ValueError("Changed grouped fit or AC coverage")
    return dict(**totals, max_error=max(max(r["errors"].values()) for r in rows))


def check_public(verification):
    if (verification["split"] != "fit" or verification["widths"] != WIDTHS
            or verification["summary"] != _summary(verification["folds"])):
        raise ValueError("Changed AG verification summary")


def audit():
    from . import transfer_design as design

    if tuple(WIDTHS) != design.NAMES or WIDTHS != {k: design.width(k) for k in design.NAMES}:
        raise ValueError("Different AG widths")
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
                                             for t in ((x[:, :192], x[:, 192:]) if width == 336 else (x,)))):
            raise ValueError("Invalid AG observation, block energy or fallback")
    np.testing.assert_array_equal(codes["AG"][:, :192], codes["AGq"])
    np.testing.assert_array_equal(codes["AG"][:, 192:], codes["AGr"])
    rows = []
    for i in FOLDS:
        row = _fold(i, np.flatnonzero(fold == i), waves, dictionaries[str(i)], codes, old, supported, ac)
        rows.append(row)
        print("AG", i, row["support"], row["missing"], max(row["errors"].values()), flush=True)
    return dict(split="fit", widths=WIDTHS, folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    check_public(report)
    publish("transfer_verify", report)
