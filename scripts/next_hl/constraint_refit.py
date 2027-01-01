"""Select on five held-out fit groups and refit the qualified K pair on all fit rows."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules, _npy, _numeric_arrays, _pack, _predict, _unpack
from harness.metrics import SUPERCLASS_NAMES
from . import blocks, c_cube, constraint, deploy, masked_ridge, nested, observe
from .split import FOLDS, PRIVATE, PUBLIC

ARMS = {"K": "Irel", "Kpruned": "Iwave"}
DIRECTORY = PRIVATE / "constraint_refit"
REPORT = PUBLIC / "constraint_refit.json"
N = 17072
T_WIDTH = 1895


def _error(a, b, key):
    if a.shape != b.shape:
        raise ValueError("Shape mismatch for " + key)
    error = float(np.max(np.abs(a - b)))
    if not np.isfinite(error) or error > deploy.TOL:
        raise ValueError(f"Refit verification failed for {key}: {error}")
    return error


def _digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f8")).hexdigest()


def _grid(name, i, x, z):
    """Reconstruct every grid score from its own left-out rows and saved head."""
    with np.load(nested.GRID / name / f"{i}.npz", allow_pickle=False) as data:
        scores, w, b = data[f"v{i}"], data["coef"], data["bias"]
    mask, _ = constraint.specification(name)
    n = len(constraint.GRID)
    if (w.shape != (n, x.shape[1] + len(mask), 5) or b.shape != (n, 5)
            or np.any(w[:, x.shape[1]:][:, ~mask])):
        raise ValueError("Invalid grid head or forbidden coefficient")
    raw = np.column_stack((x, z)) @ np.hstack(w)
    replay = raw.reshape(len(x), n, 5).transpose(1, 0, 2) + b[:, None, :]
    return scores, _error(scores, replay, "held-out grid")


def _choose(paths, targets):
    """Equal weights across folds, then stronger lambda and larger multiplier."""
    if len(paths) != len(FOLDS):
        raise ValueError("Expected all five fit groups")
    by_fold = np.stack([nested.auc_path(s, y) for s, y in zip(paths, targets, strict=True)])
    means = by_fold.mean(0)
    if means.shape != (len(constraint.GRID),) or not np.isfinite(means).all():
        raise ValueError("Invalid fit grid")
    best = max(range(len(means)), key=lambda j: (means[j], *constraint.GRID[j]))
    raw, y = np.vstack([s[best] for s in paths]), np.vstack(targets)
    with observe.package() as mod:
        slope, offset = mod.training._calibrate(raw, y)
    if not np.isfinite([slope, offset]).all() or np.any(slope <= 0.):
        raise ValueError("Invalid fit calibration")
    return dict(best=best, chosen=list(constraint.GRID[best]), grid_macro_auroc=means.tolist(),
                fold_grid_macro_auroc=by_fold.tolist(), calibration_scores_sha256=_digest(raw)), slope, offset


def _selection(y, fold, additions):
    paths = {name: [] for name in ARMS}
    errors = dict.fromkeys(ARMS, 0.)
    targets = []
    for i in FOLDS:
        valid = fold == i
        targets.append(y[valid])
        x = nested.t_matrix((i,), fold)[valid]
        for name, z in additions.items():
            scores, error = _grid(name, i, x, z[valid])
            paths[name].append(scores)
            errors[name] = max(errors[name], error)
    result = {}
    for name in ARMS:
        row, slope, offset = _choose(paths[name], targets)
        result[name] = dict(row, max_grid_error=errors[name]), slope, offset
    return result


def _dictionary(raw):
    # Refit on the full input and verify the original deterministic subsample.
    sample = np.linspace(0, len(raw) - 1, min(512, len(raw)), dtype=int)
    with threadpool_limits(1), observe.package() as mod:
        dictionary = mod.training.fit_dictionary(raw)
        repeated = mod.training.fit_dictionary(raw[sample])
    if dictionary.keys() != repeated.keys() or any(
            not np.array_equal(v, repeated[k]) for k, v in dictionary.items()):
        raise ValueError("Full fit dictionary does not reproduce")
    return dictionary


def _chunk(job):
    key, ids, dictionary = job
    waveforms = observe.raw_data()[ids]
    with threadpool_limits(1), observe.package() as mod:
        rows = mod.inference.features_batch(waveforms, dictionary)
    # Only non-Fisher columns are invariant across train partitions.
    with np.load(observe.OBS / (key + ".npz"), allow_pickle=False) as data:
        if not np.array_equal(np.column_stack((rows[:, :583], rows[:, 1351:])), data["fixed"]):
            raise ValueError("Full fit and fold-local fixed measurements differ")
    return ids, rows


def _matrix(fold, dictionary):
    x = np.empty((len(fold), T_WIDTH))
    seen = np.zeros(len(fold), dtype=bool)
    jobs = [(key, ids, dictionary) for key, ids in observe.chunks(fold)]
    with ProcessPoolExecutor(4) as pool:
        for ids, rows in pool.map(_chunk, jobs):
            if seen[ids].any() or rows.shape != (len(ids), T_WIDTH):
                raise ValueError("Invalid full fit shard")
            x[ids], seen[ids] = rows, True
    if not seen.all() or not np.isfinite(x).all():
        raise ValueError("Incomplete full fit measurements")
    return x


def _audit(source, packed, raw, x, z):
    ids = np.linspace(0, len(x) - 1, deploy.SAMPLE, dtype=int)
    matrix = np.column_stack((x[ids], z[ids]))
    waveforms = raw[ids]
    model = _unpack(packed)
    scores = matrix @ model["coef"] + model["bias"]
    expected = expit(scores * model["slope"] + model["offset"])
    code = _compile("inference.py", source)
    with threadpool_limits(1):
        actual, _ = _predict(code, packed, waveforms)
        with _modules(code) as mod:
            predictor = mod.inference.Predictor(model)
            observed = [predictor.observe(row.copy()) for row in waveforms]
    return dict(sample=len(ids), reverse_order_bitwise_equal=True,
                max_feature_error=_error(matrix, np.stack([r[0] for r in observed]), "features"),
                max_score_error=_error(scores, np.stack([r[1] for r in observed]), "raw scores"),
                max_probability_error=_error(expected, actual, "probabilities"))


def _refit(name, selection, raw, x, y, z, dictionary):
    row, slope, offset = selection
    option = constraint.GRID[row["best"]]
    w, b = constraint.solve(x, y, z, (name,), [option])[name][0]
    mask, base = constraint.specification(name)
    residual = masked_ridge.check_solution(x, y, z, mask, option, w, b, base_relative=base)
    if residual > 1e-7:
        raise ValueError("Full fit normal equations failed")
    d = x.shape[1]
    mean = _error(x.mean(0) @ w[:d] + z.mean(0) @ w[d:] + b, y.mean(0), "intercept")
    source = blocks.inference(ARMS[name])
    packed = _pack(_numeric_arrays(dict(dictionary, coef=w, bias=b, slope=slope, offset=offset)))
    threshold_bytes = len(_npy(np.full(5, .5, dtype="<f8")))
    size = len(source) + len(packed) + threshold_bytes
    if size >= 64 * 1024 ** 2:
        raise ValueError("Refit exceeds Full budget")
    audit = _audit(source, packed, raw, x, z)
    report = dict(row, **audit, width=len(w), exact_zeros=True, max_normal_error=residual,
                  max_mean_error=mean, inference_sha256=sha256(source).hexdigest(),
                  weights_sha256=sha256(packed).hexdigest(), inference_bytes=len(source),
                  weights_bytes=len(packed), thresholds_bytes=threshold_bytes, deployment_bytes=size)
    return report, packed


def _weights(name):
    return DIRECTORY / name / "weights.npz"


def load(name):
    """Return checked inference source and numeric artifact for the registered pair only."""
    if name not in ARMS:
        raise ValueError("Unregistered refit")
    report = json.loads(REPORT.read_bytes())
    if (report["winner"] != "K" or report["split"] != "fit" or report["n"] != N
            or set(report["arms"]) != set(ARMS) or report["classes"] != list(SUPERCLASS_NAMES)):
        raise ValueError("Wrong refit registration")
    row = report["arms"][name]
    source, packed = blocks.inference(ARMS[name]), _weights(name).read_bytes()
    if (sha256(source).hexdigest() != row["inference_sha256"]
            or sha256(packed).hexdigest() != row["weights_sha256"]):
        raise ValueError("Refit source or weights changed")
    params = _unpack(packed)
    with _modules(_compile("inference.py", source)) as mod:
        dictionary = mod.inference.check_dictionary(params)
        mod.inference.Predictor(params)
    mask, _ = constraint.specification(name)
    if (set(params) != set(dictionary) | set(deploy.HEAD) or (params["slope"] <= 0).any()
            or np.any(params["coef"][T_WIDTH:][~mask])
            or sha256(_pack(dictionary)).hexdigest() != report["dictionary_sha256"]):
        raise ValueError("Invalid refit parameters")
    return source, packed


def run():
    from .constraint_prune import validated_winner
    if validated_winner() != "K":
        raise ValueError("Only the qualified K pair can be refitted")
    # check_design in audited_inputs verifies the exact Iwave prefix of Irel.
    z = constraint.audited_inputs(False)
    additions = {"K": z, "Kpruned": z[:, :blocks.WIDTH["Iwave"]]}
    y, fold = observe.index()
    raw = observe.raw_data()
    if len(y) != N or len(raw) != N or set(fold) != set(FOLDS):
        raise ValueError("Incomplete fit split")
    with threadpool_limits(4):
        selection = _selection(y, fold, additions)
        dictionary = _dictionary(raw)
        x = _matrix(fold, dictionary)
        pairs = {k: _refit(k, selection[k], raw, x, y, a, dictionary) for k, a in additions.items()}
    report = dict(winner="K", split="fit", n=len(y), classes=list(SUPERCLASS_NAMES),
                  grid=[list(option) for option in constraint.GRID], threshold_placeholders=[.5] * 5,
                  dictionary_sha256=sha256(_pack(_numeric_arrays(dictionary))).hexdigest(),
                  t_matrix_sha256=_digest(x), fixed_columns_match=True,
                  arms={k: row for k, (row, _) in pairs.items()})
    for name, (_, packed) in pairs.items():
        path = _weights(name)
        if path.exists() and path.read_bytes() != packed:
            raise ValueError("Refusing to replace a different full fit package")
    for name, (_, packed) in pairs.items():
        path = _weights(name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(packed)
    c_cube.publish("constraint_refit", report)
    for name in ARMS:
        load(name)
        print(name, report["arms"][name], flush=True)
    return report


if __name__ == "__main__":
    run()
