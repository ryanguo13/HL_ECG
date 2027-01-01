"""Descriptive replay of fit outer rows. No labels, model fitting or per-row files."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_o.features import _o_normalize
from . import coherence_design as design, coherence_moments, fisher_repeat, observe
from .c_cube import publish
from .split import FOLDS, MANIFEST, PRIVATE


TOL = 2e-10


@dataclass(frozen=True)
class FoldMass:
    """Unscaled means for one held-out fold in original fit order."""

    outer: int
    ids: np.ndarray
    beats: np.ndarray
    prior: np.ndarray
    M: np.ndarray
    Q: np.ndarray
    S: np.ndarray
    M_full: np.ndarray
    Q_full: np.ndarray
    S_full: np.ndarray
    joint_second_norm: np.ndarray
    errors: dict

    @property
    def valid(self):
        return self.beats >= 5


def normalize(x, prior):
    """O power and row L2, independently for one (rows, components[, axes]) block."""
    x, prior = np.asarray(x, dtype=float), np.asarray(prior, dtype=float)
    if (x.ndim not in (2, 3) or prior.shape != (x.shape[1],) or not np.isfinite(x).all()
            or not np.isfinite(prior).all() or np.any(prior <= 0)):
        raise ValueError("Invalid block or prior")
    scaled = x / np.sqrt(prior if x.ndim == 2 else prior[:, None])
    power = np.sign(scaled) * np.sqrt(np.abs(scaled))
    return power / np.maximum(np.sqrt(np.sum(power**2, axis=tuple(range(1, x.ndim)), keepdims=True)), 1e-12)


def _moments(q, square):
    """Accumulate the two second moments independently, including the -1 per tick."""
    if not len(q):
        return np.zeros(square.shape[1:]), np.zeros(q.shape[1]), np.zeros(square.shape[1:])
    m = np.einsum("tk,tkd->kd", q, square) / len(q)
    s = np.einsum("tk,tkd->kd", q, square - 1.) / len(q)
    return m, q.mean(0), s


def _strip(inf, wave, d):
    slots = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
    take = slots.ravel() if len(slots) >= 5 else np.empty(0, dtype=int)
    patches = inf.sample_descriptors(wave, inf.CENTERS)
    z = inf.whiten(patches, d["pca_mean"], d["pca_whitening"])
    p, mu, var = d["gmm_priors"], d["gmm_means"], d["gmm_vars"]
    # Direct Gaussian distances, independent of the quadratic expansions in F1/O.
    residual = (z[:, None, :] - mu) / np.sqrt(var)
    square = np.square(residual)
    logp = np.log(p) - .5 * (np.log(var).sum(1) + square.sum(2))
    q = np.exp(logp - logp.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    q_error = np.max(np.abs(q - inf.posterior(z, p, mu, var)))
    full = _moments(q, square)
    local = _moments(q[take], square[take])
    first = np.einsum("tk,tkd->kd", q, residual) / len(q)
    joint = np.concatenate((first, full[2] / np.sqrt(2.)))
    code = normalize(joint[None], np.tile(p, 2)).ravel()
    return len(slots), local, full, code, q_error


def _assignment():
    with np.load(PRIVATE / "index.npz", allow_pickle=False) as index:
        fold = index["fold"]
    split = json.loads(MANIFEST.read_bytes())
    if (fold.dtype != np.uint8 or fold.shape != (split["n"],) or set(fold) != set(FOLDS)
            or sha256(fold.tobytes()).hexdigest() != split["assignment_u8_sha256"]):
        raise ValueError("Changed fit assignment")
    return fold


def _fisher(outer, fold, base):
    lock = json.loads((observe.OBS / "manifest.json").read_bytes())
    if lock["inputs"] != base:
        raise ValueError("Changed F1 inputs")
    pieces = []
    for key, ids in observe.chunks(fold):
        if fold[ids[0]] != outer:
            continue
        path = observe.OBS / (key + ".npz")
        if not np.all(fold[ids] == outer) or observe.digest(path) != lock["hashes"][key]:
            raise ValueError("Wrong held-out F1 shard")
        with np.load(path, allow_pickle=False) as data:
            code = data[observe.token((outer,))]
        if code.shape != (len(ids), 768) or code.dtype != np.float64:
            raise ValueError("Invalid F1 layout")
        pieces.append(code)
    return np.concatenate(pieces)


def _check(local, full, valid, stored, prior, joint, fisher, q_error):
    m, q, s = local
    mf, qf, sf = full
    if (any(np.any(v[~valid]) for v in local) or np.any(stored[~valid])
            or any(np.any(x < 0) for x in (m, q, mf, qf, stored))):
        raise ValueError("Invalid support or negative energy/mass")
    def gap(a, b):
        return float(np.max(np.abs(a - b)))
    errors = dict(posterior=float(q_error), Q_sum=gap(q.sum(1), valid), Q_full_sum=gap(qf.sum(1), 1),
                  identity=gap(m, s + q[..., None]), identity_full=gap(mf, sf + qf[..., None]),
                  stored_M=gap(m, stored), joint_F1=gap(joint, fisher),
                  Oenergy=gap(normalize(m, prior).reshape(len(m), -1), _o_normalize(stored[:, None], prior)))
    if not all(np.isfinite(x) and x <= TOL for x in errors.values()):
        raise ValueError(f"Mass or Fisher replay mismatch {errors}")
    return errors


def fold_mass(outer):
    """Rebuild only the held-out rows, using their outer training dictionary."""
    if type(outer) is not int or outer not in FOLDS:
        raise ValueError("Expected one fit outer fold")
    fold = _assignment()
    lock = json.loads((design.CACHE / "manifest.json").read_bytes())
    if lock["inputs"] != design._inputs():
        raise ValueError("Changed O inputs")
    base = lock["inputs"]["base"]
    stat = observe.RAW.stat()
    design._verified_raw(observe.RAW, stat.st_size, stat.st_mtime_ns, base["raw"])
    records = json.loads((observe.DIC / "manifest.json").read_bytes())
    ids, d, cached, _ = coherence_moments._held(outer, fold, lock, {r["held"]: r for r in records})
    fisher = _fisher(outer, fold, base)
    raw = observe.raw_data()
    beats = np.empty(len(ids), dtype=int)
    local, full = [(np.empty((len(ids), 24, 16)), np.empty((len(ids), 24)), np.empty((len(ids), 24, 16)))
                   for _ in range(2)]
    joint = np.empty_like(fisher)
    q_error = np.empty(len(ids))
    with threadpool_limits(1), observe.package() as mod:
        mod.inference.check_dictionary(d)
        for j, i in enumerate(ids):
            beats[j], a, b, joint[j], q_error[j] = _strip(mod.inference, raw[i], d)
            for data, value in zip(local + full, a + b, strict=True):
                data[j] = value
    prior = d["gmm_priors"]
    errors = _check(local, full, beats >= 5, cached[:, 0], prior, joint, fisher, q_error.max())
    return FoldMass(outer, ids, beats, prior, *local, *full, np.linalg.norm(fisher[:, 384:], axis=1), errors)


def _common(x):
    """Coordinate along the unit all-ones vector in each component."""
    return x.sum(2) / np.sqrt(x.shape[2])


def _pair_sums(m, q, s):
    """Sum squared distances over all unordered pairs, never materializing pairs."""
    n, _, axes = m.shape
    def ss(x):
        return float(n * np.sum(np.square(x - x.mean(0))))
    cm, cs = _common(m), _common(s)
    adjustment = cm - q
    cross = 2 * n * np.sum((q - q.mean(0)) * (adjustment - adjustment.mean(0)))
    values = dict(M=ss(m), M_common=ss(cm), M_axis=ss(m - cm[..., None] / np.sqrt(axes)),
                  Q=ss(q), adjustment=ss(adjustment), cross=float(cross),
                  S=ss(s), S_common=ss(cs), S_axis=ss(s - cs[..., None] / np.sqrt(axes)))
    for key, parts in (("M", ("M_common", "M_axis")), ("S", ("S_common", "S_axis")),
                       ("M_common", ("Q", "adjustment", "cross"))):
        if not np.isclose(values[key], sum(values[k] for k in parts), rtol=1e-11, atol=1e-12):
            raise ValueError("Incomplete pair decomposition")
    return values


def _profiles(r):
    keep = r.valid
    prior = r.prior
    m, q, s, mf, qf, sf = [normalize(x[keep], prior) for x in (r.M, r.Q, r.S, r.M_full, r.Q_full, r.S_full)]
    def dot(a, b):
        return np.sum((a * b).reshape(len(a), -1), axis=1)
    def cosine(a, b):
        denom = np.sqrt(dot(a, a) * dot(b, b))
        return np.divide(dot(a, b), denom, out=np.full(len(a), np.nan), where=denom > 0)
    cm, cs = _common(m), _common(s)
    values = dict(beats=r.beats[keep], Q_total_variation=.5 * np.abs(r.Q[keep] - r.Q_full[keep]).sum(1),
                  Q_effective=1 / np.square(r.Q[keep]).sum(1),
                  Q_full_effective=1 / np.square(r.Q_full[keep]).sum(1),
                  joint_second_norm=r.joint_second_norm[keep],
                  cosine_Q_full=cosine(q, qf), cosine_M_full=cosine(m, mf), cosine_S_full=cosine(s, sf),
                  cosine_M_Q=cosine(m, np.broadcast_to(q[..., None], m.shape)),
                  M_common_norm2=dot(cm, cm), S_common_norm2=dot(cs, cs))
    pair_sums = dict(raw=_pair_sums(r.M[keep], r.Q[keep] * np.sqrt(m.shape[2]), r.S[keep]),
                     normalized=_pair_sums(m, q, s))
    return values, pair_sums


def _distance_summary(sums, pairs):
    def ratio(num, den):
        return num / den if den > 0 else None
    return dict(mean_squared={k: ratio(v, pairs) for k, v in sums.items()},
                M_share={k: ratio(sums[k], sums["M"]) for k in ("M_common", "M_axis", "Q", "adjustment", "cross")},
                S_axis_share=ratio(sums["S_axis"], sums["S"]),
                common_Q_alignment=ratio(sums["Q"] + .5 * sums["cross"], np.sqrt(sums["M_common"] * sums["Q"])))


def _summary(n, values, sums, pairs, errors):
    quantiles = {}
    for name, data in values.items():
        defined = data[np.isfinite(data)]
        quantiles[name] = np.quantile(defined, [.1, .5, .9]).tolist() if len(defined) else None
    return dict(n=n, valid=len(values["beats"]), pairs=pairs, errors=errors, quantiles=quantiles,
                undefined={k: int(np.sum(~np.isfinite(v))) for k, v in values.items() if not np.isfinite(v).all()},
                distances={k: _distance_summary(v, pairs) for k, v in sums.items()})


def audit(rows=None):
    """Optionally consume previously replayed folds in sequence, without any cache writes."""
    fold = _assignment()
    reports, stats, totals = [], [], []
    if rows is None:
        rows = map(fold_mass, FOLDS)
    for outer, r in zip(FOLDS, rows, strict=True):
        if r.outer != outer or not np.array_equal(r.ids, np.flatnonzero(fold == outer)):
            raise ValueError("Wrong outer validation order")
        values, sums = _profiles(r)
        n = len(values["beats"])
        reports.append(dict(outer=outer, **_summary(len(r.ids), values, sums, n * (n - 1) // 2, r.errors)))
        stats.append(values)
        totals.append(sums)
    pooled = _summary(len(fold), {k: np.concatenate([v[k] for v in stats]) for k in stats[0]},
                      {mode: {k: sum(v[mode][k] for v in totals) for k in totals[0][mode]} for mode in totals[0]},
                      sum(v["pairs"] for v in reports), {k: max(v["errors"][k] for v in reports) for k in r.errors})
    return dict(split="fit", rows="Each outer held-out strip once, own training dictionary",
                support="At least five complete 40-bin windows, no cross-fold pairs",
                quantile_levels=[.1, .5, .9], tolerance=TOL, folds=reports, pooled=pooled)


if __name__ == "__main__":
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=3) as pool:
        result = audit(pool.map(fold_mass, FOLDS))
    publish("energy_mass", result)
    print(result["pooled"])
