"""Independent direct additions for V on supported and unsupported grouped-fit rows."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_v.features import _v_relative
from . import enrichment_design as design, nested, observe, p_background, p_shards
from .c_cube import publish
from .occupancy_verify import SAMPLE, TOL, _support
from .split import FOLDS, PUBLIC


def _expected(q, s, n, prior):
    """Unbatched reference on direct means, including independently summed complements."""
    if n < 200 or n >= 980:
        return {k: np.zeros(design.width(k)) for k in design.NAMES}

    def encode(raw, smooth=True):
        x = (raw.reshape(len(prior), -1) / np.sqrt(prior[:, None])).ravel()
        z = x / np.sqrt(abs(x) + 1 / 980) if smooth else np.sign(x) * np.sqrt(abs(x))
        return z / max(np.linalg.norm(z), 1e-12) / np.sqrt(2)

    def contrasts(a, b):
        qa, qb = q[a], q[b]
        r = (qa - qb) / np.sqrt(qa + qb + 1 / n + 1 / (980 - n))
        # Compute separately scaled products. Neither expression divides by occupancy.
        left, right = np.sqrt(qa + 1 / n), np.sqrt(qb + 1 / (980 - n))
        d = (qb / right)[:, None] * (s[a] / left[:, None])
        d -= (qa / left)[:, None] * (s[b] / right[:, None])
        return encode(r), encode(d)

    f = np.r_[encode(q[1], False), encode(s[1], False)]
    r, d = contrasts(0, 3)
    return dict(V=np.r_[f, r, d], Vshift=np.concatenate((f, *contrasts(2, 4))),
                Vraw=np.r_[f, encode(q[0] - q[3]), encode(s[0] - s[3])],
                Vcat=np.r_[encode(q[0]), encode(s[0]), encode(q[3]), encode(s[3])],
                Vdup=np.r_[f, f], Vfull=f, VnoR=np.r_[f, d], VnoD=np.r_[f, r])


def _boundaries():
    """Exercise impossible empty-complement and very small posterior cases explicitly."""
    ticks = np.array([0, 160, 980, 200])
    q = np.zeros((len(ticks), 3, 24))
    q[:, 0, :4] = [0., 1e-25, .25, .75]
    q[:, 2, :4] = [.25, 0., .5, .25]
    q[:, 1] = (200 * q[:, 0] + 780 * q[:, 2]) / 980
    s = np.zeros((*q.shape, 16))
    s[:, 0] = q[:, 0, :, None] * .5
    s[:, 2] = -q[:, 2, :, None] * .5
    s[:, 1] = (200 * s[:, 0] + 780 * s[:, 2]) / 980
    # The shifted grid must have a consistent independent complement.
    q[:, 2] = q[:, 0]
    s[:, 2] = s[:, 0]
    mask = np.arange(980) < ticks[:, None]
    strips = p_shards.Strips(np.arange(len(ticks)), mask, q, s, np.full(24, 1 / 24))
    codes = design.encode(strips)
    if any(x[:3].any() or not np.isfinite(x[3]).all() for x in codes.values()):
        raise ValueError("Empty/insufficient support or tiny occupancy fallback failed")
    qa = np.array([[0., 1e-25, .5, .5]])
    qb = np.array([[.5, .5, 0., 0.]])
    r, d = _v_relative(qa, qa[..., None], qb, -qb[..., None], 200., 780.)
    expected = 2e-25 * .5 / np.sqrt((1e-25 + 1 / 200) * (.5 + 1 / 780))
    if (not np.isfinite(r).all() or d[0, [0, 2, 3]].any()
            or not np.isclose(d[0, 1, 0], expected, atol=0, rtol=1e-14)):
        raise ValueError("Unstable sparse relative moment")
    return dict(empty_complement_exact_zero=True, fewer_than_five_exact_zero=True,
                zero_mass_D_exact_zero=True, small_mass_finite=True)


def audit():
    boundary = _boundaries()
    nested.verify_inputs()
    _, fold = observe.index()
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    ref = json.loads((PUBLIC / "occupancy_verify.json").read_bytes())
    ticks, overlap = np.zeros((2, len(fold)), int)
    reports = []
    for i in FOLDS:
        strips = p_shards.read((i,), fold, outer_only=True)
        ids, count = strips.ids, strips.ticks
        moved = (strips.mask & np.roll(strips.mask, 40, axis=1)).sum(1)
        ticks[ids], overlap[ids] = count, moved
        support = _support(count, moved)
        if any(ref["folds"][i][k] != v for k, v in support.items()):
            raise ValueError("P support or shift overlap drift")
        valid = np.flatnonzero(count >= 200)
        selected = valid[np.linspace(0, len(valid) - 1, SAMPLE, dtype=int)]
        if len(np.unique(selected)) != SAMPLE:
            raise ValueError("Insufficient supported validation rows")
        unsupported = np.flatnonzero(count == 0)
        codes = design.encode(strips)
        if any(x[unsupported].any() for x in codes.values()):
            raise ValueError("Nonzero V observations on unsupported rows")
        d = dictionaries[observe.token((i,))]
        errors = dict.fromkeys(design.NAMES, 0.)
        with observe.package() as mod:
            for row in np.r_[selected, unsupported]:
                q, s, common = p_background._strip(mod.inference, raw[ids[row]], d, strips.mask[row])
                if common != moved[row]:
                    raise ValueError("Unexpected shifted intersection")
                expected = _expected(q, s, int(count[row]), d["gmm_priors"])
                for name, x in expected.items():
                    diff = float(np.max(np.abs(codes[name][row] - x)))
                    if not diff <= TOL:
                        raise ValueError(f"Direct V code mismatch {name} {diff}")
                    errors[name] = max(errors[name], diff)
        reports.append(dict(outer=i, **support, max_abs_error=errors))
        del codes
        print("V direct replay", i, max(errors.values()), flush=True)
    total = _support(ticks, overlap)
    if total != ref["pooled"]:
        raise ValueError("Different P and V pooled support")
    return dict(split="fit", sample_per_supported_fold=SAMPLE, tolerance=TOL, unsupported_exact_zero=True,
                boundaries=boundary, folds=reports, pooled=total,
                max_abs_error={k: max(r["max_abs_error"][k] for r in reports) for k in design.NAMES})


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
    publish("enrichment_verify", result)
