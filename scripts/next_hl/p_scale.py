"""Information lost under P's separate power normalizations, grouped fit only."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import observe, p_shards
from .c_cube import publish
from .energy_mass import normalize
from .split import FOLDS


def _invert(x, prior):
    """Undo signed power and prior weighting. The remaining divisor is per strip."""
    root = np.sqrt(prior if x.ndim == 2 else prior[:, None])
    scale = (np.abs(x) / root).reshape(len(x), -1).sum(1)
    if not np.all(scale > 1e-24):
        raise ValueError("Cannot recover direction below normalization floor")
    code = normalize(x, prior)
    direction = code * np.abs(code) * root
    np.testing.assert_allclose(direction.reshape(len(x), -1) * scale[:, None],
                               x.reshape(len(x), -1), atol=1e-12, rtol=0)
    return direction, scale


def _profile(r):
    n = r.ticks
    ok = (n > 0) & (n < r.mask.shape[1])
    qb, sb = p_shards.background(r)
    prop = n[ok] / r.mask.shape[1]
    errors = {}
    for key, q in (("local", r.Q[ok, 0]), ("background", qb[ok]), ("full", r.Q[ok, 1])):
        direction, _ = _invert(q, r.prior)
        recovered = direction / direction.sum(1, keepdims=True)
        errors[key] = float(np.max(np.abs(q - recovered)))
    a, sa = _invert(r.S[ok, 0], r.prior)
    b, sb_scale = _invert(sb[ok], r.prior)
    actual = r.S[ok, 1]
    t = prop[:, None, None]
    restored = t * a * sa[:, None, None] + (1 - t) * b * sb_scale[:, None, None]
    errors["restored_S"] = float(np.max(np.abs(actual - restored)))
    if max(errors.values()) > 2e-10:
        raise ValueError("P inverse mismatch")
    # Compare only reconstructions of existing full-strip S. No new design or fit.
    full = normalize(actual, r.prior)

    def cosine(x):
        return (normalize(x, r.prior) * full).sum((1, 2))

    return errors, dict(coverage=prop, local_scale=sa, background_scale=sb_scale,
                        scale_ratio=sa / sb_scale, equal_scale=cosine(t * a + (1 - t) * b),
                        equal_ticks=cosine(r.S[ok, 0] + sb[ok]), local_alone=cosine(a))


def _stats(values):
    return {k: np.quantile(v, [.1, .5, .9]).tolist() for k, v in values.items()}


def audit():
    _, fold = observe.index()
    summaries, profiles = [], []
    for i in FOLDS:
        r = p_shards.read((i,), fold, outer_only=True)
        errors, values = _profile(r)
        profiles.append(values)
        summaries.append(dict(outer=i, n=len(values["coverage"]), max_error=errors, quantiles=_stats(values)))
    return dict(split="fit", levels=[.1, .5, .9], folds=summaries,
                pooled=_stats({k: np.concatenate([v[k] for v in profiles]) for k in profiles[0]}))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    publish("p_scale", report)
    print(report["pooled"])
