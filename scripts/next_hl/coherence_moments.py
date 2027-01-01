"""Check O on outer held-out fit rows only. No targets, heads or predictions."""

from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_o.features import _o_normalize
from . import coherence_design as design, fisher_repeat, observe
from .c_cube import publish
from .split import FOLDS, MANIFEST, PRIVATE


PAIRS = ("O", "Oskip", "Oshift")
BLOCKS = {"O": [1, 2], "Oskip": [3, 4], "Oshift": [5, 6],
          "Ocommon": [1], "Odiff": [2], "Oenergy": [0]}
SAMPLE = 32
TOL = 2e-10


def _explicit(z, q, mu, var):
    """Direct tensors and modular indexing, independent of the fast expansion."""
    a = (np.sqrt(q[:, :, None]) * (z[:, None, :] - mu) / np.sqrt(var)).reshape(-1, 40, 24, 16)
    rows, ticks = np.arange(len(a))[:, None], np.arange(40)
    parts = [(a*a).mean(axis=(0, 1))]
    for step, offset in ((1, 0), (2, 0), (1, 20)):
        b = a[(rows + step) % len(a), (ticks + offset) % 40]
        parts.extend(((a*b).mean(axis=(0, 1)), .5 * np.square(a-b).mean(axis=(0, 1))))
    return np.stack(parts)


def _rebuild(inf, wave, dictionary):
    slots = fisher_repeat.windows(inf._f3_anchors(wave.astype(float))[1])
    if len(slots) < 5:
        return np.zeros((7, 24, 16))
    patches = inf.sample_descriptors(wave, inf.CENTERS[slots.ravel()])
    z = inf.whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    q = inf.posterior(z, dictionary["gmm_priors"], mu, var)
    return _explicit(z, q, mu, var)


def _replay_errors(stored, rebuilt, priors):
    errors = {}
    for name, idx in (("M", [0]), ("C", [1, 3, 5]), ("R", [2, 4, 6])):
        errors[name] = float(np.max(np.abs(stored[:, idx] - rebuilt[:, idx])))
    for name, idx in BLOCKS.items():
        expected = []
        for row in rebuilt:
            x = (row[idx] / np.sqrt(priors[:, None])).ravel()
            power = np.copysign(np.sqrt(np.abs(x)), x)
            expected.append(power / max(np.linalg.norm(power), 1e-12))
        actual = _o_normalize(np.take(stored, design.DESIGN[name], axis=1), priors)
        errors[name] = float(np.max(np.abs(actual - expected)))
    if not all(np.isfinite(v) and v <= TOL for v in errors.values()):
        raise ValueError("Independent O moment or code replay failed")
    return errors


def _measure(a, priors):
    """Zero-energy strips have no defined ratio or cosine. Keep them in counts."""
    if (a.dtype != np.float64 or a.shape[1:] != (7, 24, 16)
            or not np.isfinite(a).all() or np.any(a[:, ::2] < 0)):
        raise ValueError("Invalid or negative M/R")
    m, c, r = a[:, :1], a[:, 1::2], a[:, 2::2]
    gap = float(np.max(np.abs(m - (c + r))))
    if gap > TOL or np.any(np.abs(c) > m + TOL):
        raise ValueError("Invalid O moment decomposition")
    energy = m.sum(axis=(1, 2, 3))
    valid = energy > 0
    if np.any(a[~valid]):
        raise ValueError("Nonzero moments without energy")
    values = np.empty((len(a), 5))
    values.fill(np.nan)
    values[valid, :3] = c[valid].sum(axis=(2, 3)) / energy[valid, None]
    if valid.any():
        codes = []
        for name in PAIRS:
            code = _o_normalize(np.take(a[valid], design.DESIGN[name], axis=1), priors)
            codes.append(code / np.linalg.norm(code, axis=1, keepdims=True))
        for j, control in enumerate(codes[1:], 3):
            values[valid, j] = np.sum(codes[0] * control, axis=1)
    if not np.isfinite(values[valid]).all():
        raise ValueError("Undefined supported ratios or cosines")
    return values, gap


def _summary(values):
    data = values[np.isfinite(values[:, 0])]
    def quantiles(v):
        return None if not len(v) else [float(x) for x in np.quantile(v, [.1, .5, .9])]
    return dict(n=len(values), supported=len(data), zero_energy=len(values)-len(data),
                sum_C_over_sum_M={k: quantiles(data[:, j]) for j, k in enumerate(PAIRS)},
                cosine_with_O={k: quantiles(data[:, j]) for j, k in enumerate(PAIRS[1:], 3)},
                abs_ratio_gap_vs_O={k: quantiles(np.abs(data[:, j] - data[:, 0]))
                                    for j, k in enumerate(PAIRS[1:], 1)})


def _held(outer, fold, lock, dictionaries):
    token = observe.token((outer,))
    train = observe.training_indices(fold, (outer,))
    stamp = sha256(train.astype("<i8").tobytes()).hexdigest()
    record = dictionaries[token]
    path = observe.DIC / (token + ".npz")
    if (stamp != record["indices_sha256"] or stamp != lock["training"][token]
            or len(train) != record["n"] or observe.digest(path) != record["dictionary_sha256"]):
        raise ValueError("Changed outer training rows or dictionary")
    with np.load(path, allow_pickle=False) as archive:
        dictionary = dict(archive)
    parts, rows = [], []
    for key, ids in observe.chunks(fold):
        if fold[ids[0]] != outer:
            continue
        path = design.CACHE / token / (key + ".npz")
        if not np.all(fold[ids] == outer) or observe.digest(path) != lock["hashes"][key][token]:
            raise ValueError("Wrong held-out shard or digest")
        with np.load(path, allow_pickle=False) as shard:
            a = shard["moments"]
            if not np.array_equal(ids, shard["rows"]) or a.shape != (len(ids), 7, 24, 16) or a.dtype != np.float64:
                raise ValueError("Wrong held-out shard layout")
            rows.append(ids)
            parts.append(a)
    held = np.flatnonzero(fold == outer)
    if not np.array_equal(np.concatenate(rows), held):
        raise ValueError("Incomplete or reordered held-out rows")
    return held, dictionary, np.concatenate(parts), len(parts)


def audit():
    lock = json.loads((design.CACHE / "manifest.json").read_bytes())
    if lock["inputs"] != design._inputs() or observe.digest(observe.RAW) != lock["inputs"]["base"]["raw"]:
        raise ValueError("O extraction source or fit waveforms changed")
    with np.load(PRIVATE / "index.npz", allow_pickle=False) as index:
        fold = index["fold"]
    split = json.loads(MANIFEST.read_bytes())
    if (fold.dtype != np.uint8 or fold.shape != (split["n"],) or set(fold) != set(FOLDS)
            or sha256(fold.tobytes()).hexdigest() != split["assignment_u8_sha256"]):
        raise ValueError("Changed group assignment")
    records = json.loads((observe.DIC / "manifest.json").read_bytes())
    dictionaries = {row["held"]: row for row in records}
    raw = observe.raw_data()
    stats, summaries = [], []
    for outer in FOLDS:
        held, d, a, count = _held(outer, fold, lock, dictionaries)
        values, gap = _measure(a, d["gmm_priors"])
        selected = np.linspace(0, len(held)-1, SAMPLE, dtype=int)
        with observe.package() as mod:
            rebuilt = np.stack([_rebuild(mod.inference, raw[i], d) for i in held[selected]])
        errors = _replay_errors(a[selected], rebuilt, d["gmm_priors"])
        summaries.append(dict(outer=outer, verified_shards=count, **_summary(values),
                              max_abs_decomposition_error=gap, replay_n=len(selected),
                              replay_max_abs_error=errors))
        stats.append(values)
    pooled = _summary(np.vstack(stats))
    pooled.update(verified_shards=sum(s["verified_shards"] for s in summaries),
                  max_abs_decomposition_error=max(s["max_abs_decomposition_error"] for s in summaries),
                  replay_n=sum(s["replay_n"] for s in summaries),
                  replay_max_abs_error={k: max(s["replay_max_abs_error"][k] for s in summaries) for k in errors})
    return dict(split="fit", rows="Each strip once with its outer held-out dictionary",
                support="Strictly positive sum(M), zero-energy rows excluded from ratios and cosines",
                quantiles=[.1, .5, .9], nonnegative_M_and_R=True, tolerance=TOL,
                replay="32 equally spaced held-out rows per fold, including endpoints",
                folds=summaries, pooled=pooled)


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    publish("coherence_moments", report)
    print(report["pooled"])
