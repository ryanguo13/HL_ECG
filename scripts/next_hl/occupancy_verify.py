"""Independent direct tensors and sampling checks for P on outer held-out fit waves."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import energy_mass, fisher_repeat, nested, observe
from .c_cube import publish
from .occupancy import NAMES
from .split import FOLDS

SAMPLE = 32
TOL = 2e-10


def _code(x, prior):
    return energy_mass.normalize(x[None], prior).ravel()


def _direct(z, q, d, selected):
    """Use explicit per-tick residuals, independent of any expanded products."""
    prior = d["gmm_priors"]
    u = (z[:, None] - d["gmm_means"]) / np.sqrt(d["gmm_vars"])
    square = u * u
    local, full, shifted = (energy_mass._moments(q[ids], square[ids])
                            for ids in (selected, slice(None), (selected + 40) % len(z)))

    def split(triple):
        return [_code(x, prior) / np.sqrt(2) for x in triple[1:]]

    a, b = split(local)
    full_a, full_b = split(full)
    first = np.einsum("tk,tkd->kd", q, u) / len(z)
    joint = _code(np.vstack((first, full[2] / np.sqrt(2))), np.tile(prior, 2))
    return dict(P=np.r_[a, b], Pwhole=np.r_[full_a, full_b],
                Pshift=np.concatenate(split(shifted)), Pmix=_code(local[0], prior),
                Pmass=a, Pscatter=b, PfullS=full_b, Pecho=joint[384:],
                Pwide=np.r_[np.repeat(a / 4, 16), b], Pzero=np.empty(0))


def _wave(inf, wave, d, ticks, overlap):
    selected = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1]).ravel()
    shifted = (selected + 40) % 980
    if (len(selected) != ticks or len(np.unique(selected)) != ticks or ticks < 200
            or len(np.intersect1d(selected, shifted)) != overlap):
        raise ValueError("Changed selected or shifted support")
    z = inf.whiten(inf.sample_descriptors(wave, inf.CENTERS), d["pca_mean"], d["pca_whitening"])
    q = inf.posterior(z, d["gmm_priors"], d["gmm_means"], d["gmm_vars"])
    return _direct(z, q, d, selected)


def _support(ticks, overlap):
    if (ticks.ndim != 1 or ticks.shape != overlap.shape or ticks.dtype.kind not in "iu"
            or overlap.dtype.kind not in "iu" or not np.all((ticks == 0) | (ticks >= 200))
            or np.any(ticks % 40) or np.any(ticks > 980) or not np.any(ticks)
            or np.any(overlap < 0) or np.any(overlap > ticks)):
        raise ValueError("Invalid overlap counts")
    keep = ticks > 0
    rates = overlap[keep] / ticks[keep]
    return dict(n=len(ticks), supported=int(keep.sum()), ticks=int(ticks.sum()),
                common_ticks=int(overlap.sum()), fraction=float(overlap.sum() / ticks.sum()),
                rate_p10_p50_p90=np.quantile(rates, [.1, .5, .9]).tolist())


def audit():
    from . import occupancy_design as design
    observe.verify_raw()
    nested.verify_inputs()
    _, fold = observe.index()
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    ticks, overlap = design.support(fold)
    total = _support(ticks, overlap)
    if tuple(design.NAMES) != NAMES or ticks.shape != fold.shape:
        raise ValueError("Different arm set or fit index")
    reports = []
    with observe.package() as package:
        for i in FOLDS:
            ids = np.flatnonzero(fold == i)
            valid = ids[ticks[ids] > 0]
            rows = valid[np.linspace(0, len(valid) - 1, SAMPLE, dtype=int)]
            if len(np.unique(rows)) != SAMPLE:
                raise ValueError("Insufficient supported rows")
            codes = design.load((i,), fold)
            for k in NAMES:
                if np.any(codes[k][ticks == 0]):
                    raise ValueError("Unexpected code on unsupported strip: " + k)
            errors = dict.fromkeys(NAMES, 0.)
            for j in rows:
                expected = _wave(package.inference, raw[j], dictionaries[str(i)], ticks[j], overlap[j])
                for k in NAMES:
                    diff = np.abs(expected[k] - codes[k][j]).max(initial=0.)
                    if not diff <= TOL:
                        raise ValueError("Direct observation replay failed for " + k)
                    errors[k] = max(errors[k], float(diff))
            reports.append(dict(outer=i, **_support(ticks[ids], overlap[ids]), max_abs_error=errors))
            del codes
            print("P direct replay", i, max(errors.values()), flush=True)
    return dict(split="fit", sample_per_supported_fold=SAMPLE, tolerance=TOL, unsupported_exact_zero=True,
                folds=reports, pooled=total, max_abs_error={k: max(r["max_abs_error"][k] for r in reports)
                                                          for k in NAMES})


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    publish("occupancy_verify", report)
    print(report["pooled"])
