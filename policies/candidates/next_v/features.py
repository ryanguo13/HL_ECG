"""Within-strip enrichment and conditional scatter from the P sampling grids."""

import numpy as np


def _v_smooth(raw, prior):
    x = raw / np.sqrt(prior if raw.ndim == 2 else prior[:, None])
    code = (x / np.sqrt(np.abs(x) + 1. / 980.)).reshape(len(x), -1)
    length = np.sqrt(np.sum(code * code, axis=1, keepdims=True))
    return code / np.maximum(length, 1e-12) / np.sqrt(2.)


def _v_relative(qa, sa, qb, sb, na, nb):
    r = (qa - qb) / np.sqrt(qa + qb + 1. / na + 1. / nb)
    denom = np.sqrt((qa + 1. / na) * (qb + 1. / nb))
    d = (qb[..., None] * sa - qa[..., None] * sb) / denom[..., None]
    d[(qa == 0.) | (qb == 0.)] = 0.
    return r, d


def _v_background(qa, sa, qf, sf, na, nb):
    qb = (980 * qf - na * qa) / nb
    sb = (980 * sf - na[..., None] * sa) / nb[..., None]
    if (not np.isfinite(qb).all() or not np.isfinite(sb).all() or np.any(qb < -2e-10)
            or np.any(sb + qb[..., None] < -2e-10)):
        raise ValueError("Invalid complementary posterior or energy")
    np.maximum(qb, 0., out=qb)
    np.maximum(sb, -qb[..., None], out=sb)
    return qb, sb


def _v_blocks(names, q, s, ticks, prior, power):
    valid = (ticks >= 200) & (ticks < 980)
    if not valid.all():
        q, s = q.copy(), s.copy()
        q[~valid], s[~valid] = 0., 0.
    na = np.where(valid, ticks, 200)[:, None]
    nb = 980 - na
    qf, sf = q[:, 1], s[:, 1]
    out = {}
    if any(k != "Vcat" for k in names):
        full = np.column_stack((power(qf, prior), power(sf, prior))) / np.sqrt(2.)
        if "Vfull" in names:
            out["Vfull"] = full
        if "Vdup" in names:
            out["Vdup"] = np.column_stack((full, full))
    for grid in (0, 2):
        if grid == 2 and "Vshift" not in names:
            continue
        if grid == 0 and not any(k in names for k in ("V", "VnoR", "VnoD", "Vcat", "Vraw")):
            continue
        qa, sa = q[:, grid], s[:, grid]
        qb, sb = _v_background(qa, sa, qf, sf, na, nb)
        if grid == 0:
            if "Vcat" in names:
                out["Vcat"] = np.column_stack([_v_smooth(x, prior) for x in (qa, sa, qb, sb)])
            if "Vraw" in names:
                out["Vraw"] = np.column_stack((full, _v_smooth(qa - qb, prior), _v_smooth(sa - sb, prior)))
            if not any(k in names for k in ("V", "VnoR", "VnoD")):
                continue
        r, d = _v_relative(qa, sa, qb, sb, na, nb)
        a, b = _v_smooth(r, prior), _v_smooth(d, prior)
        key = "Vshift" if grid == 2 else "V"
        if key in names:
            out[key] = np.column_stack((full, a, b))
        if grid == 0:
            if "VnoR" in names:
                out["VnoR"] = np.column_stack((full, b))
            if "VnoD" in names:
                out["VnoD"] = np.column_stack((full, a))
    for x in out.values():
        x[~valid] = 0.
    return out


def _v_features(name, x, patches, dictionary):
    slots = [_p_slots(_f3_anchors(np.asarray(row, dtype=np.float64, order="C"))[1]) for row in x]
    ticks = np.array([len(idx) for idx in slots])
    grids = (1,) if name in ("Vfull", "Vdup") else (1, 2) if name == "Vshift" else (0, 1)
    parts = [_p_project(p, idx, dictionary, grids) for p, idx in zip(patches, slots)]
    q, s, _ = (np.stack(values) for values in zip(*parts))
    return _v_blocks((name,), q, s, ticks, dictionary["gmm_priors"], _p_power)[name]
