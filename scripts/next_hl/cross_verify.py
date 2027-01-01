"""Independent grouped-fit AC audit using full 16-by-16 matrices on sampled strips."""

from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from . import fisher_repeat, nested, observe, occupancy_design
from .c_cube import publish
from .split import FOLDS

WIDTHS = dict(AC=960, ACshift=960, ACabs=960, ACrms=960, ACraw=960,
              ACdiag=384, ACcross=576, ACoff=0)
MATCHED = ("ACshift", "ACabs", "ACrms")
SAMPLE, TOL = 32, 2e-10


def _g(matrix, prior):
    x = matrix.ravel() / np.sqrt(np.repeat(prior, matrix.shape[1]))
    x /= np.sqrt(abs(x) + 1 / 980)
    return x / (np.sqrt(2.) * max(np.linalg.norm(x), 1e-12))


def _moments(q, u, prior):
    """Check weighted margins before normalization, including the half-window control."""
    n = len(q)
    if n < 80 or n % 16 or q.shape != (n, 24) or u.shape != (n, 24, 16):
        raise ValueError("Invalid AC sampling")
    perm = np.roll(np.arange(n).reshape(-1, 16), 8, axis=1).ravel()
    v = (np.sqrt(q)[..., None] * u).transpose(1, 0, 2)
    shifted = v[:, perm]
    if not np.array_equal(shifted[:, perm], v) or np.any(perm // 16 != np.arange(n) // 16):
        raise ValueError("Changed weighted marginals or beat boundaries")
    gram = np.einsum("tk,tki,tkj->kij", q, u, u) / n
    delay = np.einsum("kti,ktj->kij", v, shifted) / n
    amplitude = np.einsum("tk,tki,tkj->kij", q, abs(u), abs(u)) / n
    energy = gram.diagonal(axis1=1, axis2=2)
    bound = np.sqrt(energy[:, :, None] * energy[:, None, :])
    if (np.any(abs(gram) > amplitude + TOL) or np.any(amplitude > bound + TOL)
            or np.any(abs(delay) > bound + TOL)):
        raise ValueError("Invalid weighted cross moments")
    # Compute D0 directly, independently of the Gram's diagonal.
    s = (q[:, :, None] * (u*u - 1)).mean(0)
    np.testing.assert_allclose(s, energy - q.mean(0)[:, None], atol=TOL, rtol=0)
    d0 = _g(s, prior).reshape(24, 16)
    d = (d0 - d0.mean(1, keepdims=True)).ravel()
    i, j = zip(*((a, b) for a, b in combinations(range(16), 2) if a // 4 == b // 4))
    c, shift, mag, rms = (_g(arr[:, i, j], prior) for arr in (gram, delay, amplitude, bound))
    return dict(AC=np.r_[d, c], ACshift=np.r_[d, shift], ACabs=np.r_[d, mag], ACrms=np.r_[d, rms],
                ACraw=np.r_[d0.ravel(), c], ACdiag=d, ACcross=c, ACoff=np.empty(0))


def _direct(inf, wave, dictionary, ticks):
    windows = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
    if len(windows) < 5 or windows.size == 980:
        if ticks not in (0, 980):
            raise ValueError("Different missing window count")
        return None
    if windows.size != ticks or len(np.unique(windows)) != ticks:
        raise ValueError("Different complete windows")
    desc = inf.sample_descriptors(wave, inf.CENTERS)
    z = inf.whiten(desc, dictionary["pca_mean"], dictionary["pca_whitening"])
    prior = dictionary["gmm_priors"]
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    full = inf.posterior(z, prior, mu, var)
    keep = windows[:, :16].ravel()
    return _moments(full[keep], (z[keep, None] - mu) / np.sqrt(var), prior)


def _controls(codes, valid):
    d, c = codes["ACdiag"], codes["ACcross"]
    if (not np.array_equal(codes["AC"], np.column_stack((d, c)))
            or not np.array_equal(codes["ACraw"][:, 384:], c)
            or any(not np.array_equal(codes[name][:, :384], d) for name in MATCHED)
            or not np.allclose(d.reshape(len(d), 24, 16).sum(2), 0, atol=TOL, rtol=0)):
        raise ValueError("Invalid AC block deletion or centering")
    result = {}
    for name in MATCHED:
        a, b = c[valid], codes[name][valid, 384:]
        diff = np.linalg.norm(a - b, axis=1)
        result[name] = dict(changed=int((diff > TOL).sum()),
                            rms_distance=float(np.sqrt(np.mean(diff**2))),
                            mean_dot=float(np.mean((a*b).sum(1))))
    return result


def validate(rows):
    if [r["outer"] for r in rows] != list(FOLDS):
        raise ValueError("Incomplete AC folds")
    for r in rows:
        if (r["direct"] != SAMPLE or r["support"] < SAMPLE or r["missing"] < 0 or
                set(r["errors"]) != set(WIDTHS) or not all(0 <= x < TOL for x in r["errors"].values())
                or set(r["cross"]) != set(MATCHED)):
            raise ValueError("Invalid AC verification")
        for m in r["cross"].values():
            if not (0 < m["changed"] <= r["support"] and 0 < m["rms_distance"] <= np.sqrt(2) + TOL
                    and abs(m["mean_dot"]) <= .5 + TOL):
                raise ValueError("Invalid AC perturbation")
    totals = {k: sum(r[k] for r in rows) for k in ("support", "direct", "missing")}
    if totals != dict(support=17046, direct=160, missing=26):
        raise ValueError("Different AC support")
    return dict(**totals, max_error=max(max(r["errors"].values()) for r in rows))


def audit():
    from . import cross_design as design
    if tuple(design.NAMES) != tuple(WIDTHS) or {k: design.width(k) for k in WIDTHS} != WIDTHS:
        raise ValueError("Changed AC arms")
    nested.verify_inputs()
    observe.verify_raw()
    _, fold = observe.index()
    ticks, _ = occupancy_design.support(fold)
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    rows = []
    for i in FOLDS:
        ids, codes = design.read((i,), fold, outer_only=True)
        if not np.array_equal(ids, np.flatnonzero(fold == i)):
            raise ValueError("Changed AC holdout")
        supported = (ticks[ids] >= 200) & (ticks[ids] < 980)
        valid, missing = np.flatnonzero(supported), np.flatnonzero(~supported)
        selected = valid[np.linspace(0, len(valid)-1, SAMPLE, dtype=int)]
        if len(np.unique(selected)) != SAMPLE:
            raise ValueError("Repeated AC strip")
        errors = dict.fromkeys(WIDTHS, 0.)
        d = dictionaries[str(i)]
        with observe.package() as pkg:
            for j in np.r_[selected, missing]:
                expected = _direct(pkg.inference, raw[ids[j]], d, ticks[ids[j]])
                if supported[j] != (expected is not None):
                    raise ValueError("Wrong AC support")
                if expected is not None:
                    for name, value in expected.items():
                        err = float(np.max(abs(codes[name][j] - value), initial=0.))
                        if not err < TOL:
                            raise ValueError(f"{name} failed independent replay: {err}")
                        errors[name] = max(errors[name], err)
        for name, width in WIDTHS.items():
            block = codes[name]
            if block.shape != (len(ids), width) or not np.isfinite(block).all() or block[missing].any():
                raise ValueError("Invalid AC holdout block")
            with _modules(_compile("inference.py", design.source(name))) as pkg:
                for j in missing:
                    vector = pkg.inference.features(raw[ids[j]], d)
                    if vector.shape != (3350+width,) or vector[1895:2711+width].any():
                        raise ValueError("Single-record AC fallback failed")
        rows.append(dict(outer=i, support=len(valid), missing=len(missing), direct=SAMPLE,
                         errors=errors, cross=_controls(codes, valid)))
        print(i, len(valid), len(missing), max(errors.values()), flush=True)
    return dict(folds=rows, summary=validate(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("cross_verify", audit())
