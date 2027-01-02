"""Dictionary-independent AR measurements on the locked grouped-fit split."""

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


WIDTHS = dict(AR=672, ARwithin=672, ARshift=672, ARbase=336, ARq=528, ARr=480, ARoff=0)
NAMES = tuple(WIDTHS)
CODES = NAMES[:4]
FRAGMENT = ROOT / "policies/candidates/next_ar/features.py"
PREDICTOR = ROOT / "policies/candidates/next_ao/features.py"
CACHE = PRIVATE / "replicate_observations"
MANIFEST = CACHE / "manifest.json"
I_DIR = blocks.BLOCKS / "I"
STATS = ("beats", "fallback", "norm", "target", "actual", "delta2",
         "prediction2", "reconstruction2", "prediction_norm", "reconstruction_norm",
         "raw_prediction2", "raw_reconstruction2")
TOL = 2e-10


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered replicate arm")
    return WIDTHS[name]


def source(name):
    """Retain AL's original sampler, registration, AC and Irel pathways."""
    size = width(name)
    if not size:
        return cross_design.source("AC")
    original = warp_design.source("AL")
    if name == "ARbase":
        return original
    text = _once(original.decode("utf-8"), '_al_row("AL", strip)', f'_ar_row("{name}", strip)')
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
                program=sha256(source("AR")).hexdigest(), codes=list(CODES))


def _check(data, valid):
    """On disk only, store three additions and a single shared AL prefix."""
    if (valid.ndim != 1 or valid.dtype != np.bool_ or data.shape != (len(valid), 4, 336)
            or data.dtype != np.float64 or not np.isfinite(data).all() or data[~valid].any()):
        raise ValueError("Invalid AR observations or fallback")
    for block in (data[:, :, :192], data[:, :, 192:]):
        energy = np.sum(block**2, axis=2)
        if np.any(energy > .5+TOL) or np.any(energy[:, :3] >= .5) or np.any(block[:, :3, -12:] < 0.):
            raise ValueError("AR block energy or terminal row drift")


def _check_stats(stats, valid):
    if (stats.shape != (len(valid), 3, 2, len(STATS)) or stats.dtype != np.float64
            or not np.isfinite(stats).all() or np.any(stats < 0.) or stats[~valid].any()):
        raise ValueError("Invalid AR statistics or fallback")
    beats, fallback, norm, target, actual, delta, p2, w2, u, d, raw_p, raw_w = np.moveaxis(stats, -1, 0)
    failed = (beats > 0) & ((beats < 5) | (norm == 0.))
    energy = norm**2
    factor = 2.*(energy+1.)
    if (np.any(beats[valid] < 1) or np.any(beats % 1) or np.any(beats != beats[:, :1, :1])
            or np.any(fallback != failed) or stats[..., 2:][beats < 5].any()
            or np.any(abs(target-energy/factor) >= TOL) or np.any(abs(actual-target) >= TOL)
            or np.any(delta > (np.sqrt(actual)+np.sqrt(actual[:, :1]))**2+TOL) or delta[:, 0].any()
            or np.any(abs(p2+w2-actual) >= TOL) or np.any(u != u[:, :1]) or np.any(raw_p != raw_p[:, :1])
            or np.any(abs(p2-u*u/factor) >= TOL) or np.any(abs(w2-d*d/factor) >= TOL)
            or np.any((raw_p == 0.) != (u == 0.)) or np.any((raw_w == 0.) != (d == 0.))):
        raise ValueError("AR fallback, prediction or reconstruction energy drift")


def _raw_bounds(values, scale, raw):
    # Bounds remain valid under tanh saturation. Each terminal value encodes
    # a column RMS, so it also bounds the squared norm before compression.
    n = values.shape[2]-1
    if np.any(abs(values) > 1.+TOL):
        raise ValueError("AR compression out of range")
    limits = []
    for sign in (-1., 1.):
        x = abs(values)+sign*1.e-13
        with np.errstate(divide="ignore"):
            unscaled = scale*np.arctanh(np.clip(x, 0., 1.))
        limits.append((np.sum(unscaled[:, :, :-1]**2, axis=2), n*unscaled[:, :, -1]**2))
    (lo, rlo), (hi, rhi) = limits
    if (np.any(lo > rhi+TOL) or np.any(rlo > hi+TOL)
            or np.any(np.maximum(lo, rlo).sum(axis=2) > raw+TOL)
            or np.any(np.minimum(hi, rhi).sum(axis=2) < raw-TOL)):
        raise ValueError("AR raw energy or terminal RMS drift")


def _check_codes(data, stats):
    for j, block in enumerate((data[:, :3, :192], data[:, :3, 192:])):
        s = stats[:, :, j]
        rows = block.reshape(len(block), 3, block.shape[2]//12, 12)
        h = rows*np.sqrt(2.*(s[:, :, 2, None, None]**2+1.))
        if (np.any(abs(h[:, :, :, :6]-h[:, :1, :, :6]) >= TOL)
                or block[s[:, :, 1] == 1].any()
                or np.any(abs(np.sum(block**2, axis=2)-s[:, :, 4]) >= TOL)
                or np.any(abs(np.sum((block-block[:, :1])**2, axis=2)-s[:, :, 5]) >= TOL)
                or np.any(abs(np.sum(rows[:, :, :, :6]**2, axis=(2, 3))-s[:, :, 6]) >= TOL)
                or np.any(abs(np.sum(rows[:, :, :, 6:]**2, axis=(2, 3))-s[:, :, 7]) >= TOL)):
            raise ValueError("AR codes differ from diagnostic energies")
        _raw_bounds(h[..., :6], (.05, .02)[j], s[:, :, 10])
        _raw_bounds(h[..., 6:], (.01, .005)[j], s[:, :, 11])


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
        codes = inf._ar_codes(qrs, rep, CODES, None if stats is None else stats[i])
        out[i, :3] = np.stack([codes[k][336:] for k in CODES[:3]])
        out[i, 3] = codes["ARbase"]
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
    with threadpool_limits(1), _modules(_compile("inference.py", source("AR"))) as mod:
        data, valid = encode(mod.inference, waves, old, stats)
    shared = warp_design.CACHE / (key+".npz")
    if observe.digest(shared) != al_digest:
        raise ValueError("Changed AL shard")
    with np.load(shared, allow_pickle=False) as al:
        if (not np.array_equal(al["rows"], ids) or not np.array_equal(al["valid"], valid)
                or not np.array_equal(al["codes"][:, 0].view(np.uint64), data[:, 3].view(np.uint64))):
            raise ValueError("ARbase does not exactly reproduce AL")
    path = CACHE / (key + ".npz")
    observe.save(path, rows=ids, codes=data, valid=valid, stats=stats)
    return key, observe.digest(path)


def prepare(workers=6):
    start = perf_counter()
    if MANIFEST.exists():
        raise ValueError("AR cache already complete. Use load() to verify it.")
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
                print("AR shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if (inputs != _inputs() or training != cross_design._training(fold)
            or set(hashes) != set(prior["hashes"])):
        raise ValueError("Changed or incomplete AR extraction")
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(inputs=inputs, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def _read(fold, *, codes, diagnostics=None):
    lock = json.loads(MANIFEST.read_bytes())
    keys = p_shards._manifest(fold)
    if (set(lock) != {"inputs", "training", "hashes"} or lock["inputs"] != _inputs()
            or lock["training"] != cross_design._training(fold) or set(lock["hashes"]) != set(keys)):
        raise ValueError("Changed AR inputs, groups or shard set")
    valid, seen = np.zeros((2, len(fold)), dtype=bool)
    arms = {k: np.empty((len(fold), width(k))) for k in CODES} if codes else {}
    for key, rows in observe.chunks(fold):
        path = CACHE / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key]:
            raise ValueError("Changed AR shard digest")
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) != {"rows", "valid", "codes", "stats"} or not np.array_equal(data["rows"], rows)
                    or np.any(np.diff(rows) <= 0) or seen[rows].any()):
                raise ValueError("Changed AR shard layout or row order")
            present = data["valid"]
            if present.shape != rows.shape or present.dtype != np.bool_:
                raise ValueError("Invalid AR support")
            stats = data["stats"]
            _check_stats(stats, present)
            if diagnostics is not None:
                diagnostics[rows] = stats
            if codes:
                values = data["codes"]
                _check(values, present)
                _check_codes(values, stats)
                for j, name in enumerate(CODES):
                    if name == "ARbase":
                        arms[name][rows] = values[:, 3]
                    else:
                        arms[name][rows, :336] = values[:, 3]
                        arms[name][rows, 336:] = values[:, j]
            valid[rows], seen[rows] = present, True
    if not seen.all():
        raise ValueError("Missing AR observations")
    if codes:
        arms.update(ARq=arms["AR"][:, :528],
                    ARr=np.column_stack((arms["ARbase"], arms["AR"][:, 528:])),
                    ARoff=arms["AR"][:, :0])
    return valid, arms


def support(fold):
    """True for at least one usable I beat, independently of the AC sampling mask."""
    return _read(fold, codes=False)[0]


def diagnostics(fold):
    """Per-strip beat counts, fallbacks, perturbations and reconstruction energies."""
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
        print("Verified AR", len(assignment), int(present.sum()), "supported", observe.digest(MANIFEST))
