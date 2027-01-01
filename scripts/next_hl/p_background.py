"""Audit P windows and their complements against direct grouped-fit waveform sums."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import fisher_repeat, nested, observe, p_shards
from .c_cube import publish
from .energy_mass import normalize
from .split import FOLDS, PUBLIC
from .trajectory_pairs import _sum_counts

TOL = 2e-10
REGIONS = ("window", "full", "shift", "background", "shift_background")
COMPARISONS = ((0, 3), (0, 1), (3, 1), (2, 4), (2, 1), (4, 1))


def _means(q, u2, mask, shifted):
    """Reduce each region directly. The full reduction never uses a regional sum."""
    n = len(q)
    if (q.ndim != 2 or u2.shape[:2] != q.shape or mask.shape != (n,) or shifted.shape != (n,)
            or mask.dtype != bool or shifted.dtype != bool or mask.sum() != shifted.sum()):
        raise ValueError("Invalid grid shapes or shifted support")
    weights = np.stack((mask, np.ones(n, bool), shifted, ~mask, ~shifted)).astype(float)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1)
    residual = q[..., None] * (u2 - 1.)
    return weights @ q, (weights @ residual.reshape(n, -1)).reshape(len(weights), *u2.shape[1:])


def _strip(inf, wave, d, mask):
    slots = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
    selected = slots.ravel() if len(slots) >= 5 else np.empty(0, int)
    if not np.array_equal(np.flatnonzero(mask), selected):
        raise ValueError("F3 windows disagree with P mask")
    shifted = np.zeros_like(mask)
    shifted[(selected + 40) % len(mask)] = True
    patches = inf.sample_descriptors(wave, inf.CENTERS)
    z = inf.whiten(patches, d["pca_mean"], d["pca_whitening"])
    prior, mu, var = d["gmm_priors"], d["gmm_means"], d["gmm_vars"]
    # Explicit Gaussian distances rather than the original quadratic expansion.
    u2 = np.square((z[:, None, :] - mu) / np.sqrt(var))
    logp = np.log(prior) - .5 * (np.log(var).sum(1) + u2.sum(2))
    q = np.exp(logp - logp.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return (*_means(q, u2, mask, shifted), int(mask[shifted].sum()))


def _check(strips, q, s, common):
    ticks = strips.ticks
    size = strips.mask.shape[1]
    valid = ticks > 0
    if (not np.array_equal(common, (strips.mask & np.roll(strips.mask, 40, axis=1)).sum(1))
            or np.any(strips.Q[~valid]) or np.any(strips.S[~valid])
            or np.any(q < 0) or np.any(s + q[..., None] < -TOL)):
        raise ValueError("Invalid overlap, unsupported cache row or posterior moment")
    present = np.column_stack((valid, np.ones(len(q), bool), valid, ticks < size, ticks < size))
    error = {"unit_mass": float(np.max(np.abs(q.sum(2) - present)))}
    for name, block, stored in (("Q", q, strips.Q), ("S", s, strips.S)):
        for j in range(3):
            gap = block[valid, j] - stored[valid, j]
            error[name + "_cache_" + REGIONS[j]] = float(np.max(np.abs(gap), initial=0.))
    for j, b in ((0, 3), (2, 4)):
        derived = p_shards.background(strips, j)
        both = valid & (ticks < size)
        for name, block, cached in zip(("Q", "S"), (q, s), derived, strict=True):
            n = ticks.reshape((-1,) + (1,) * (block.ndim - 2))
            mixture = (n * block[:, j] + (size - n) * block[:, b]) / size
            error[name + "_mixture_" + REGIONS[j]] = float(np.max(np.abs(mixture - block[:, 1])))
            gap = block[both, b] - cached[both]
            error[name + "_derived_" + REGIONS[b]] = float(np.max(np.abs(gap), initial=0.))
    if not all(v <= TOL for v in error.values()):
        raise ValueError(f"Direct moment check failed {error}")
    return error


def _pair_sums(a, b):
    """All same-dictionary unordered pairs via sums centered within this fold."""
    n = len(a)
    x, y = a - a.mean(0), b - b.mean(0)
    return dict(aa=float(n * np.sum(x * x)), ab=float(n * np.sum(x * y)),
                bb=float(n * np.sum(y * y)))


def _profiles(ticks, common, q, s, prior, size):
    """Only records with two nonempty regions enter any profile or pair."""
    used = (ticks > 0) & (ticks < size)
    n, q, s = ticks[used], q[used], s[used]
    if len(n) < 2:
        raise ValueError("Too few supported rows")
    values = dict(coverage=n / size, ticks=n, background_ticks=size - n, overlap=common[used] / n)
    counts = q * np.column_stack((n, np.full_like(n, size), n, size - n, size - n))[..., None]
    for j, region in enumerate(REGIONS):
        values[region + "_effective"] = 1 / np.square(q[:, j]).sum(1)
        for limit in (1, 5):
            low = counts[:, j] < limit
            values[f"{region}_fraction_lt{limit}"] = low.mean(1)
            values[f"{region}_mass_lt{limit}"] = (q[:, j] * low).sum(1)
    for a, b in ((0, 3), (2, 4)):
        values[REGIONS[a] + "_both_ge1"] = (np.minimum(counts[:, a], counts[:, b]) >= 1).sum(1)
        values[REGIONS[a] + "_TV"] = .5 * np.abs(q[:, a] - q[:, b]).sum(1)
    sums = {}
    for tag, raw in (("Q", q), ("S", s)):
        codes = [normalize(x, prior).reshape(len(n), -1) for x in raw.swapaxes(0, 1)]
        for a, b in COMPARISONS:
            key = f"{tag}_{REGIONS[a]}_vs_{REGIONS[b]}"
            x, y = codes[a], codes[b]
            scale = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            if np.any(scale <= 0):
                raise ValueError("Undefined regional cosine")
            values[key] = (x * y).sum(1) / scale
            sums[key] = _pair_sums(x, y)
        for a, b in ((0, 3), (2, 4)):
            # Heterogeneity lost by averaging, before any prior scaling or power.
            x, y, full = [raw[:, j].reshape(len(n), -1) for j in (a, b, 1)]
            f = n / size
            avg = f * (x * x).sum(1) + (1 - f) * (y * y).sum(1)
            gap = f * (1 - f) * np.square(x - y).sum(1)
            np.testing.assert_allclose(avg - gap, (full * full).sum(1), atol=1e-12, rtol=1e-11)
            values[f"{tag}_{REGIONS[a]}_gap_share"] = gap / avg
    return values, sums


def _fold(i):
    _, fold = observe.index()
    strips = p_shards.read((i,), fold, outer_only=True)
    d = observe.dictionaries()[observe.token((i,))]
    if (not np.array_equal(strips.ids, np.flatnonzero(fold == i))
            or not np.array_equal(strips.prior, d["gmm_priors"])):
        raise ValueError("Held-out rows or dictionary mismatch")
    raw = observe.raw_data()
    n = len(strips.ids)
    q, s, common = np.empty((n, 5, 24)), np.empty((n, 5, 24, 16)), np.empty(n, int)
    with threadpool_limits(1), observe.package() as mod:
        mod.inference.check_dictionary(d)
        for j, row in enumerate(strips.ids):
            q[j], s[j], common[j] = _strip(mod.inference, raw[row], d, strips.mask[j])
        errors = _check(strips, q, s, common)
        ticks, size = strips.ticks, strips.mask.shape[1]
        values, sums = _profiles(ticks, common, q, s, strips.prior, size)
    count = len(values["ticks"])
    support = dict(n=n, supported=int((ticks > 0).sum()), empty_complement=int((ticks == size).sum()),
                   ticks=int(ticks.sum()), common_ticks=int(common.sum()), zero_overlap=int(
                       ((ticks > 0) & (common == 0)).sum()), pairs=count * (count - 1) // 2)
    ref = json.loads((PUBLIC / "occupancy_verify.json").read_bytes())["folds"][i]
    if ref["outer"] != i or any(ref[k] != support[k] for k in ("n", "supported", "ticks", "common_ticks")):
        raise ValueError("Published P support changed")
    print("Direct fit audit", i, support, max(errors.values()), flush=True)
    return i, support, errors, values, sums


def _summary(support, errors, values, sums):
    stats = {k: dict(mean=float(v.mean()), quantiles=np.quantile(v, [.1, .5, .9]).tolist())
             for k, v in values.items()}
    alignment = {k: float(v["ab"] / np.sqrt(v["aa"] * v["bb"])) for k, v in sums.items()}
    return dict(**support, overlap_rate=support["common_ticks"] / support["ticks"],
                errors=errors, stats=stats, pair_alignment=alignment)


def analyze(rows):
    reports, support, errors, values, sums = [], [], [], [], []
    for i, (outer, count, err, profile, pairs) in zip(FOLDS, rows, strict=True):
        if i != outer:
            raise ValueError("Different held-out fold order")
        reports.append(dict(outer=i, **_summary(count, err, profile, pairs)))
        support.append(count)
        errors.append(err)
        values.append(profile)
        sums.append(pairs)
    total = _summary(_sum_counts(support), {k: max(r[k] for r in errors) for k in errors[0]},
                     {k: np.concatenate([r[k] for r in values]) for k in values[0]}, _sum_counts(sums))
    return dict(split="fit", tolerance=TOL, quantile_levels=[.1, .5, .9], folds=reports, pooled=total,
                definitions=dict(
                    support="Direct F3 windows, full 980 ticks, cyclic +40 shift and both complements. "
                            "Cached unsupported rows must be all zero. Profiles require both sides.",
                    counts="Effective components = 1/sum(Q^2). Thresholds use region size times Q. "
                           "fraction and mass are shares of components and posterior respectively.",
                    distances="TV is half the L1 difference in Q. Cosines and pair alignment use P's "
                              "independent block normalization. Pair differences are within-fold only.",
                    gap_share="f(1-f) times squared distance between raw regional means divided by "
                              "the size-weighted mean of squared norms, f = window fraction."))


if __name__ == "__main__":
    with threadpool_limits(1):
        nested.verify_inputs()
        with ProcessPoolExecutor(max_workers=3) as pool:
            report = analyze(pool.map(_fold, FOLDS))
    publish("p_background", report)
