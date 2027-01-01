"""Independent AD audit from full grouped-fit descriptors and 16-by-16 matrices."""

from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import fisher_repeat, nested, observe, occupancy_design
from .c_cube import publish
from .cross_verify import _g
from .order_ledger import _read
from .split import FOLDS


WIDTHS = dict(AD=1536, ADshift=1536, ADdup=1536, ADmean=960, ADcov=960, ADnoD=1152, ADoff=0)
SAMPLE, TOL = 32, 2e-10
MASS = ("zero", "tiny_positive", "below_one")
CHECKS = ("sum_error", "center_error", "duplicate_error")


def _moments(q, u, prior):
    """Full outer products, explicit posterior weighting and an independent beat permutation."""
    n = len(q)
    if (not 80 <= n <= 384 or n % 16 or q.shape != (n, 24) or u.shape != (n, 24, 16)
            or not np.isfinite(u).all() or not np.isfinite(q).all() or np.any(q < 0)
            or not np.allclose(q.sum(1), 1., atol=TOL, rtol=0)):
        raise ValueError("Invalid AD support or posterior")
    mass, peak = q.sum(0), q.max(0)
    active = peak > 0
    weights = np.zeros((24, n))
    weights[active] = q[:, active].T / peak[active, None]
    weights[active] /= weights[active].sum(1, keepdims=True)
    mean = np.einsum("kt,tkj->kj", weights, u)
    centered = u-mean
    residual = centered * np.sqrt(q[..., None])
    perm = np.roll(np.arange(n).reshape(-1, 16), 8, axis=1).ravel()
    moved = residual[perm]
    if (not np.array_equal(moved[perm], residual)
            or not np.array_equal(perm//16, np.arange(n)//16)):
        raise ValueError("Changed weighted marginals or beat boundaries")

    # Direct AC moment and independent expansion, before the coordinates are selected.
    full = np.einsum("tk,tki,tkj->kij", q, u, u) / n
    a = np.einsum("k,ki,kj->kij", mass/n, mean, mean)
    b = np.einsum("tk,tki,tkj->kij", q, centered, centered) / n
    delay = np.einsum("tki,tkj->kij", residual, moved) / n
    back = a / (1. + mass[:, None, None])
    l, w, shift = mass[:, None, None]*back, b+back, delay+back
    identity = max(float(np.max(abs(z-full))) for z in (a+b, l+w))
    center_error = float(np.max(abs(np.einsum("kt,tkj->kj", weights, centered))))
    if (not max(identity, center_error) < TOL
            or any(x[~active].any() for x in (mean, full, l, w, shift))):
        raise ValueError("Invalid AD reconstruction or zero-mass fallback")
    diagonal = (q[:, :, None] * (u*u-1)).mean(0)
    d0 = _g(diagonal, prior).reshape(24, 16)
    d = (d0-d0.mean(1, keepdims=True)).ravel()
    i, j = zip(*((i, j) for i, j in combinations(range(16), 2) if i//4 == j//4))
    first, second, shifted, dup = (_g(x[:, i, j], prior)/np.sqrt(2.) for x in (l, w, shift, full))
    blocks = dict(AD=np.r_[d, first, second], ADshift=np.r_[d, first, shifted],
                  ADdup=np.r_[d, dup, dup], ADmean=np.r_[d, first], ADcov=np.r_[d, second],
                  ADnoD=np.r_[first, second], ADoff=np.empty(0))
    stats = dict(sum_error=identity, center_error=center_error, zero=int((~active).sum()),
                 tiny_positive=int((active & (mass < np.finfo(float).eps)).sum()),
                 below_one=int((mass < 1).sum()))
    return blocks, stats


def _direct(inf, wave, dictionary, ticks):
    windows = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
    if len(windows) < 5 or windows.size == 980:
        if ticks not in (0, 980):
            raise ValueError("Different missing window count")
        return None
    if windows.size != ticks or len(np.unique(windows)) != ticks:
        raise ValueError("Changed complete windows")
    patches = inf.sample_descriptors(wave, inf.CENTERS)
    z = inf.whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    prior, mu, var = (dictionary[k] for k in ("gmm_priors", "gmm_means", "gmm_vars"))
    q = inf.posterior(z, prior, mu, var)
    take = windows[:, :16].ravel()
    return _moments(q[take], (z[take, None]-mu)/np.sqrt(var), prior)


def _controls(codes, valid, ac):
    """Check every outer row against the original AC, then measure the V perturbation."""
    full, dup, shifted = (codes[k] for k in ("AD", "ADdup", "ADshift"))
    if (not np.array_equal(dup[:, :384], full[:, :384])
            or not np.array_equal(dup[:, 384:960], dup[:, 960:])
            or not np.array_equal(shifted[:, :960], full[:, :960])
            or not np.array_equal(codes["ADmean"], full[:, :960])
            or not np.array_equal(codes["ADcov"], np.column_stack((full[:, :384], full[:, 960:])))
            or not np.array_equal(codes["ADnoD"], full[:, 384:])
            or not np.allclose(full[:, :384].reshape(-1, 24, 16).sum(2), 0., atol=TOL, rtol=0)):
        raise ValueError("Changed AD deletions, shift or duplicate columns")
    reconstructed = np.column_stack((dup[:, :384], np.sqrt(2.)*dup[:, 384:960]))
    error = float(np.max(abs(reconstructed-ac)))
    if not error < TOL:
        raise ValueError("ADdup did not reproduce AC")
    a, b = full[valid, 960:], shifted[valid, 960:]
    diff = np.linalg.norm(a-b, axis=1)
    return dict(duplicate_error=error, changed=int((diff > TOL).sum()),
                rms_distance=float(np.sqrt(np.mean(diff**2))), mean_dot=float(np.mean((a*b).sum(1))))


def validate(rows):
    if [r["outer"] for r in rows] != list(FOLDS):
        raise ValueError("Incomplete AD folds")
    for r in rows:
        if (r["direct"] != SAMPLE or r["support"] < SAMPLE or r["missing"] < 0
                or set(r["errors"]) != set(WIDTHS) or r["errors"]["ADoff"] != 0.
                or any(not 0 <= x < TOL for x in r["errors"].values())
                or any(not 0 <= r[k] < TOL for k in CHECKS)):
            raise ValueError("Invalid AD verification")
        if (not 0 < r["changed"] <= r["support"] or not 0 < r["rms_distance"] <= 1.+TOL
                or not abs(r["mean_dot"]) <= .25+TOL):
            raise ValueError("Invalid AD perturbation")
        if (any(type(r[k]) is not int or r[k] < 0 for k in MASS)
                or not r["zero"]+r["tiny_positive"] <= r["below_one"] <= SAMPLE*24):
            raise ValueError("Invalid AD component support")
    totals = {k: sum(r[k] for r in rows) for k in ("support", "direct", "missing", "changed", *MASS)}
    if (totals["support"], totals["direct"], totals["missing"]) != (17046, 160, 26):
        raise ValueError("Different AD support")
    return dict(**totals, **{k: max(r[k] for r in rows) for k in CHECKS},
                max_error=max(max(r["errors"].values()) for r in rows))


def check_public(report):
    rows = report["folds"]
    if report["summary"] != validate(rows):
        raise ValueError("Changed AD summary")
    for row, old in zip(rows, _read("cross_verify")["folds"], strict=True):
        if any(row[k] != old[k] for k in ("outer", "support", "missing", "direct")):
            raise ValueError("AD and AC sample counts differ")


def audit():
    from . import conditional_design as design, cross_design
    if tuple(design.NAMES) != tuple(WIDTHS) or {k: design.width(k) for k in WIDTHS} != WIDTHS:
        raise ValueError("Changed AD arms")
    nested.verify_inputs()
    observe.verify_raw()
    _, fold = observe.index()
    ticks, _ = occupancy_design.support(fold)
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    rows = []
    for i in FOLDS:
        ids, codes = design.read((i,), fold, outer_only=True)
        old_ids, old = cross_design.read((i,), fold, outer_only=True)
        if not np.array_equal(ids, np.flatnonzero(fold == i)) or not np.array_equal(ids, old_ids):
            raise ValueError("Changed AD holdout")
        supported = (ticks[ids] >= 200) & (ticks[ids] < 980)
        valid, missing = np.flatnonzero(supported), np.flatnonzero(~supported)
        metrics = _controls(codes, valid, old["AC"])
        del old
        selected = valid[np.linspace(0, len(valid)-1, SAMPLE, dtype=int)]
        if len(np.unique(selected)) != SAMPLE:
            raise ValueError("Repeated AD strip")
        errors = dict.fromkeys(WIDTHS, 0.)
        d, stats = dictionaries[str(i)], []
        with observe.package() as pkg:
            for j in np.r_[selected, missing]:
                result = _direct(pkg.inference, raw[ids[j]], d, ticks[ids[j]])
                if supported[j] != (result is not None):
                    raise ValueError("Wrong AD support")
                if result is None:
                    continue
                expected, checks = result
                stats.append(checks)
                for name, value in expected.items():
                    err = float(np.max(abs(codes[name][j]-value), initial=0.))
                    if not err < TOL:
                        raise ValueError(f"{name} failed independent replay: {err}")
                    errors[name] = max(errors[name], err)
        for name, width in WIDTHS.items():
            block = codes[name]
            if block.shape != (len(ids), width) or not np.isfinite(block).all() or block[missing].any():
                raise ValueError("Invalid AD holdout block")
            with _modules(_compile("inference.py", design.source(name))) as pkg:
                for j in missing:
                    vector = pkg.inference.features(raw[ids[j]], d)
                    if vector.shape != (3350+width,) or vector[1895:2711+width].any():
                        raise ValueError("Single-record AD fallback failed")
        metrics.update({k: sum(s[k] for s in stats) for k in MASS})
        metrics.update({k: max(s[k] for s in stats) for k in ("sum_error", "center_error")})
        rows.append(dict(outer=i, support=len(valid), missing=len(missing), direct=len(stats),
                         errors=errors, **metrics))
        print(i, len(valid), len(missing), max(errors.values()), flush=True)
        del codes
    report = dict(folds=rows, summary=validate(rows))
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("conditional_verify", audit())
