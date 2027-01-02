"""Dictionary-independent AP measurements on the locked grouped-fit split."""

import ast
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source
from harness.evaluate_policy import _compile, _modules
from scripts.build_candidate import _once
from . import blocks, cross_design, nested, observe, p_shards, warp_design
from .split import PRIVATE, ROOT


WIDTHS = dict(AP=672, APabs=672, APsort=672, APbase=336, APq=528, APr=480, APoff=0)
NAMES = tuple(WIDTHS)
CODES = NAMES[:4]
FRAGMENT = ROOT / "policies/candidates/next_ap/features.py"
PREDICTOR = ROOT / "policies/candidates/next_ao/features.py"
CACHE = PRIVATE / "allocation_observations"
MANIFEST = CACHE / "manifest.json"
I_DIR = blocks.BLOCKS / "I"
STATS = ("beats", "fallback", "norm", "target", "actual", "delta2",
         "prediction2", "allocation2", "prediction_norm", "allocation_norm", "row_error", "column_error")
TOL = 2e-10


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered allocation arm")
    return WIDTHS[name]


def source(name):
    """Retain AL's original sampler, registration, AC and Irel pathways."""
    size = width(name)
    if not size:
        return cross_design.source("AC")
    original = warp_design.source("AL")
    if name == "APbase":
        return original
    text = _once(original.decode("utf-8"), '_al_row("AL", strip)', f'_ap_row("{name}", strip)')
    text = _once(text, 'FEATURE_NAMES += tuple("AL." + str(i) for i in range(336))',
                 f'FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))')
    prior = PREDICTOR.read_text(encoding="utf-8")
    predictor, = (ast.get_source_segment(prior, node) for node in ast.parse(prior).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_ao_predict")
    src = (text + "\n" + predictor + "\n\n" + FRAGMENT.read_text(encoding="utf-8")).encode("utf-8")
    audit_source(src, "inference.py")
    return src


def _inputs():
    return dict(base=observe.observation_inputs(), fisher=observe.digest(observe.OBS / "manifest.json"),
                ac=observe.digest(cross_design.MANIFEST), i=observe.digest(I_DIR / "manifest.json"),
                al=observe.digest(warp_design.MANIFEST), stats=list(STATS),
                extractor=observe.digest(Path(__file__)), fragment=observe.digest(FRAGMENT),
                predictor=observe.digest(PREDICTOR),
                program=sha256(source("AP")).hexdigest(), codes=list(CODES))


def _check(data, valid):
    """On disk only, store three additions and a single shared AL prefix."""
    if (valid.ndim != 1 or valid.dtype != np.bool_ or data.shape != (len(valid), 4, 336)
            or data.dtype != np.float64 or not np.isfinite(data).all() or data[~valid].any()):
        raise ValueError("Invalid AP observations or fallback")
    for block in (data[:, :, :192], data[:, :, 192:]):
        energy = np.sum(block**2, axis=2)
        rows = block[:, :3].reshape(len(valid), 3, block.shape[2]//12, 12)
        rms = np.sqrt(np.mean(rows[:, :, :-1, 6:]**2, axis=2))
        if (np.any(energy > .5+TOL) or np.any(abs(energy[:, :3]-energy[:, :1]) >= TOL)
                or np.any(rows[:, :, -1] < 0.) or not np.array_equal(rows[:, 0, -1], rows[:, 2, -1])
                or np.any(rows[:, :, :, :6] != rows[:, :1, :, :6])
                or np.any(rows[:, 1, :, 6:] < 0.) or np.any(abs(rows[:, :, -1, 6:]-rms) >= TOL)
                or not np.array_equal(np.sort(rows[:, 0, :-1, 6:], axis=1), rows[:, 2, :-1, 6:])):
            raise ValueError("AP block energy, prediction, RMS or ordering drift")


def _check_stats(stats, valid):
    if (stats.shape != (len(valid), 3, 2, len(STATS)) or stats.dtype != np.float64
            or not np.isfinite(stats).all() or np.any(stats < 0.) or stats[~valid].any()):
        raise ValueError("Invalid AP statistics or fallback")
    beats, fallback, norm, target, actual, delta, pred, alloc, length, dnorm, row, col = np.moveaxis(stats, -1, 0)
    failed = (beats > 0) & ((beats < 5) | (length <= 1.e-10))
    energy = norm**2
    wanted = np.where(failed, 0., energy/(2.*(energy+1.)))
    if (np.any(beats[valid] < 1) or np.any(beats % 1) or np.any(beats != beats[:, :1, :1])
            or np.any(fallback != failed) or stats[..., 2:][beats < 5].any()
            or np.any(abs(target-wanted) >= TOL) or np.any(abs(actual-target) >= TOL)
            or np.any(delta > 4.*alloc+TOL) or delta[:, 0].any() or delta[failed].any()
            or np.any(abs(pred+alloc-actual) >= TOL) or np.any(abs(norm-norm[:, :1]) >= TOL)
            or np.any(abs(stats[..., 6:]-stats[:, :1, :, 6:]) >= TOL)
            or np.any(abs(alloc-dnorm**2/(2.*(energy+1.))) >= TOL)
            or norm[failed].any() or np.any(row >= TOL) or np.any(col >= TOL)):
        raise ValueError("AP fallback, marginal or energy drift")


def _check_codes(data, stats):
    for j, block in enumerate((data[:, :3, :192], data[:, :3, 192:])):
        s = stats[:, :, j]
        rows = block.reshape(len(block), 3, block.shape[2]//12, 12)
        if (block[s[:, 0, 1] == 1].any()
                or np.any(abs(np.sum(block**2, axis=2)-s[:, :, 4]) >= TOL)
                or np.any(abs(np.sum((block-block[:, :1])**2, axis=2)-s[:, :, 5]) >= TOL)
                or np.any(abs(np.sum(rows[:, :, :, :6]**2, axis=(2, 3))-s[:, :, 6]) >= TOL)
                or np.any(abs(np.sum(rows[:, :, :, 6:]**2, axis=(2, 3))-s[:, :, 7]) >= TOL)):
            raise ValueError("AP codes differ from diagnostic energies")


def encode(inf, waves, old, stats=None):
    """Compare the full Irel block in extraction. Also allow a suffix-only synthetic reference."""
    if (old.shape not in ((len(waves), 288), (len(waves), 639)) or old.dtype != np.float64
            or not np.isfinite(old).all()):
        raise ValueError("Invalid Irel reference")
    out = np.empty((len(waves), len(CODES), 336))
    valid = np.empty(len(waves), dtype=bool)
    for i, x in enumerate(waves):
        qrs, rep, q = inf._al_beats(x)
        valid[i] = len(q) != 0
        reference = inf._i_summary(np.tanh(rep/.1), q)[2] if valid[i] else np.zeros(288)
        if not np.array_equal(reference.view(np.uint64), old[i, -288:].view(np.uint64)):
            raise ValueError("Irel suffix changed")
        if old.shape[1] == 639 and not np.array_equal(inf.block_H(x)[2].view(np.uint64), old[i, :351].view(np.uint64)):
            raise ValueError("Irel prefix changed")
        codes = inf._ap_codes(qrs, rep, CODES, None if stats is None else stats[i])
        out[i, :3] = np.stack([codes[k][336:] for k in CODES[:3]])
        out[i, 3] = codes["APbase"]
    _check(out, valid)
    if stats is not None:
        _check_stats(stats, valid)
        _check_codes(out, stats)
    return out, valid


def _part(job):
    key, ids, expected, al_digest = job
    ref = I_DIR / (key + ".npz")
    if observe.digest(ref) != expected:
        raise ValueError("Changed Irel observations")
    with np.load(ref, allow_pickle=False) as saved:
        old = saved["Irel"]
    if old.shape != (len(ids), 639):
        raise ValueError("Invalid Irel shard")
    # File access belongs to the harness. The guarded policy only sees arrays.
    waves = observe.raw_data()[ids]
    stats = np.zeros((len(ids), 3, 2, len(STATS)))
    with threadpool_limits(1), _modules(_compile("inference.py", source("AP"))) as mod:
        data, valid = encode(mod.inference, waves, old, stats)
    shared = warp_design.CACHE / (key+".npz")
    if observe.digest(shared) != al_digest:
        raise ValueError("Changed AL shard")
    with np.load(shared, allow_pickle=False) as al:
        if (not np.array_equal(al["rows"], ids) or not np.array_equal(al["valid"], valid)
                or not np.array_equal(al["codes"][:, 0].view(np.uint64), data[:, 3].view(np.uint64))):
            raise ValueError("APbase does not exactly reproduce AL")
    path = CACHE / (key + ".npz")
    observe.save(path, rows=ids, codes=data, valid=valid, stats=stats)
    return key, observe.digest(path)


def prepare(workers=6):
    start = perf_counter()
    if MANIFEST.exists():
        raise ValueError("AP cache already complete. Use load() to verify it.")
    nested.verify_inputs()
    _, fold = observe.index()
    masks = p_shards._manifest(fold)  # Includes the grouped-fit raw waveform digest.
    inputs, training = _inputs(), cross_design._training(fold)
    prior = json.loads((I_DIR / "manifest.json").read_bytes())
    chunks = list(observe.chunks(fold))
    if (prior["source"] != sha256(blocks.block_source("I")).hexdigest()
            or set(prior["hashes"]) != {k for k, _ in chunks}):
        raise ValueError("Irel source or shards changed")
    for key, ids in chunks:
        cross_design._mask(key, ids, masks[key]["support"])
    warp_design.support(fold)
    al = json.loads(warp_design.MANIFEST.read_bytes())
    jobs = [(k, ids, prior["hashes"][k], al["hashes"][k]) for k, ids in chunks]
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for k, digest in pool.map(_part, jobs):
            hashes[k] = digest
            if len(hashes) % 5 == 0:
                print("AP shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if (inputs != _inputs() or training != cross_design._training(fold)
            or set(hashes) != set(prior["hashes"])):
        raise ValueError("Changed or incomplete AP extraction")
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(inputs=inputs, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def _read(fold, *, codes, diagnostics=None):
    lock = json.loads(MANIFEST.read_bytes())
    keys = p_shards._manifest(fold)
    if (set(lock) != {"inputs", "training", "hashes"} or lock["inputs"] != _inputs()
            or lock["training"] != cross_design._training(fold) or set(lock["hashes"]) != set(keys)):
        raise ValueError("Changed AP inputs, groups or shard set")
    valid, seen = np.zeros((2, len(fold)), dtype=bool)
    arms = {k: np.empty((len(fold), width(k))) for k in CODES} if codes else {}
    for key, rows in observe.chunks(fold):
        path = CACHE / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key]:
            raise ValueError("Changed AP shard digest")
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) != {"rows", "valid", "codes", "stats"} or not np.array_equal(data["rows"], rows)
                    or np.any(np.diff(rows) <= 0) or seen[rows].any()):
                raise ValueError("Changed AP shard layout or row order")
            present = data["valid"]
            if present.shape != rows.shape or present.dtype != np.bool_:
                raise ValueError("Invalid AP support")
            stats = data["stats"]
            _check_stats(stats, present)
            if diagnostics is not None:
                diagnostics[rows] = stats
            if codes:
                values = data["codes"]
                _check(values, present)
                _check_codes(values, stats)
                for j, name in enumerate(CODES):
                    if name == "APbase":
                        arms[name][rows] = values[:, 3]
                    else:
                        arms[name][rows, :336] = values[:, 3]
                        arms[name][rows, 336:] = values[:, j]
            valid[rows], seen[rows] = present, True
    if not seen.all():
        raise ValueError("Missing AP observations")
    if codes:
        arms.update(APq=arms["AP"][:, :528],
                    APr=np.column_stack((arms["APbase"], arms["AP"][:, 528:])),
                    APoff=arms["AP"][:, :0])
    return valid, arms


def support(fold):
    """True for at least one usable I beat, independently of the AC sampling mask."""
    return _read(fold, codes=False)[0]


def diagnostics(fold):
    """Per-strip beat counts, fallbacks, perturbations and marginal checks."""
    stats = np.empty((len(fold), 3, 2, len(STATS)))
    _read(fold, codes=False, diagnostics=stats)
    return stats


def load(held, fold):
    observe.token(held)
    return _read(fold, codes=True)[1]


if __name__ == "__main__":
    with threadpool_limits(1):
        if not MANIFEST.exists():
            prepare()
        _, assignment = observe.index()
        present, features = _read(assignment, codes=True)
        print("Verified AP", len(assignment), int(present.sum()), "supported", observe.digest(MANIFEST))
