"""Dictionary-independent AK measurements on the locked grouped-fit split."""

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
from . import blocks, cross_design, nested, observe, p_shards, transfer_design
from .split import PRIVATE, ROOT


WIDTHS = dict(AK=336, AKshift=336, AKdiag=336, AKsame=336, AKq=192, AKr=144, AKoff=0)
NAMES = tuple(WIDTHS)
CODES = NAMES[:4]
FRAGMENT = ROOT / "policies/candidates/next_ak/features.py"
CACHE = PRIVATE / "scatter_observations"
MANIFEST = CACHE / "manifest.json"
I_DIR = blocks.BLOCKS / "I"
STATS = ("beats", "trace", "center2", "adjusted2", "target", "actual", "delta2",
         "marginal_error", "diagonal_error", "trace_error", "equation_error")
TOL = 2e-10


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered scatter arm")
    return WIDTHS[name]


def source(name):
    """Share I's original beat windows and full-trace smoothing with the synchronous H sampler."""
    size = width(name)
    original = cross_design.source("AC")
    if not size:
        return original
    text = _once(original.decode("utf-8"), "def _repolarization(x):", "def _ak_beats(x):")
    text = _once(text, "return _i_summary(r, q)", "return _h_trajectory(beats[keep], bounds[keep])/np.sqrt(12.), r, q")
    fallback = "return np.zeros(144), np.zeros(144), np.zeros(288), np.zeros(288)"
    text = _once(text, fallback, "return np.empty((0, 16, 12)), np.empty((0, 12, 12)), np.empty((0, 12))\n\n\n"
                 "def _repolarization(x):\n    _, r, q = _ak_beats(x)\n"
                 "    if len(q):\n        return _i_summary(r, q)\n    " + fallback)
    text = _once(text, "block_I(strip)[2][:639]", f'_ak_row("{name}", strip)')
    marker = 'FEATURE_NAMES += tuple("Irel." + str(i) for i in range(639))'
    text = _once(text, marker, f'FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))\n' + marker)
    src = (text + "\n" + FRAGMENT.read_text(encoding="utf-8")).encode("utf-8")
    audit_source(src, "inference.py")
    return src


def _inputs():
    return dict(base=observe.observation_inputs(), fisher=observe.digest(observe.OBS / "manifest.json"),
                ac=observe.digest(cross_design.MANIFEST), i=observe.digest(I_DIR / "manifest.json"),
                ag=observe.digest(transfer_design.MANIFEST), stats=list(STATS),
                extractor=observe.digest(Path(__file__)), fragment=observe.digest(FRAGMENT),
                program=sha256(source("AK")).hexdigest(), codes=list(CODES))


def _check(data, valid):
    if (valid.ndim != 1 or valid.dtype != np.bool_ or data.shape != (len(valid), 4, 336)
            or data.dtype != np.float64 or not np.isfinite(data).all() or data[~valid].any()):
        raise ValueError("Invalid AK observations or fallback")
    for block in (data[:, :, :192], data[:, :, 192:]):
        energy = np.sum(block**2, axis=2)
        if np.any(energy > .5+TOL) or np.any(abs(energy-energy[:, 3:]) >= TOL):
            raise ValueError("AK block energy drift")


def _check_stats(stats, valid):
    if (stats.shape != (len(valid), 3, 2, len(STATS)) or stats.dtype != np.float64
            or not np.isfinite(stats).all() or np.any(stats < 0) or stats[~valid].any()):
        raise ValueError("Invalid AK statistics or fallback")
    beats, trace, center, adjusted, target, actual, delta = np.moveaxis(stats[..., :7], -1, 0)
    short = beats < 5
    if (np.any(beats[valid] < 1) or np.any(beats % 1) or np.any(beats != beats[:, :1, :1])
            or np.any(trace != trace[:, :1]) or np.any(center != center[:, :1])
            or np.any(target != target[:, :1]) or np.any(stats[..., 7:] >= TOL)
            or stats[..., 7].any() or np.any(abs(target-center/(2*center+1./72.)) >= TOL)
            or np.any(abs(actual-target) >= TOL) or np.any(delta > 4.*target+TOL)
            or np.any(adjusted > center+TOL) or np.any(adjusted < .25*center-TOL)
            or trace[short].any() or delta[short].any() or np.any(adjusted[short] != center[short])):
        raise ValueError("AK scatter, attenuation or energy drift")


def _check_codes(data, stats):
    short = stats[:, 0, 0, 0] < 5
    if np.any(data[short] != data[short, 3:]):
        raise ValueError("Changed AK short fallback")
    for j, block in enumerate((data[:, :, :192], data[:, :, 192:])):
        if (np.any(abs(np.sum(block[:, :3]**2, axis=2)-stats[:, :, j, 5]) >= TOL)
                or np.any(abs(np.sum((block[:, :3]-block[:, 3:])**2, axis=2)-stats[:, :, j, 6]) >= TOL)):
            raise ValueError("AK codes differ from diagnostic energies")


def encode(inf, waves, old, stats=None):
    """Compare the full Irel block in extraction. Also allow a suffix-only synthetic reference."""
    if old.shape not in ((len(waves), 288), (len(waves), 639)) or not np.isfinite(old).all():
        raise ValueError("Invalid Irel reference")
    out = np.empty((len(waves), len(CODES), 336))
    valid = np.empty(len(waves), dtype=bool)
    for i, x in enumerate(waves):
        u, r, q = inf._ak_beats(x)
        valid[i] = len(q) != 0
        reference = inf._i_summary(r, q)[2] if valid[i] else np.zeros(288)
        if not np.array_equal(reference, old[i, -288:]):
            raise ValueError("Irel suffix changed")
        if old.shape[1] == 639 and not np.array_equal(inf.block_H(x)[2], old[i, :351]):
            raise ValueError("Irel prefix changed")
        codes = inf._ak_codes(u, r, CODES, None if stats is None else stats[i])
        out[i] = np.stack([codes[k] for k in CODES])
    _check(out, valid)
    if stats is not None:
        _check_stats(stats, valid)
        _check_codes(out, stats)
    return out, valid


def _part(job):
    key, ids, expected, ag_digest = job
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
    with threadpool_limits(1), _modules(_compile("inference.py", source("AK"))) as mod:
        data, valid = encode(mod.inference, waves, old, stats)
    shared = transfer_design.CACHE / (key+".npz")
    if observe.digest(shared) != ag_digest:
        raise ValueError("Changed AG shard")
    with np.load(shared, allow_pickle=False) as ag:
        if (not np.array_equal(ag["rows"], ids) or not np.array_equal(ag["valid"], valid)
                or not np.array_equal(ag["codes"][:, 0].view(np.uint64), data[:, 3].view(np.uint64))):
            raise ValueError("AKsame does not exactly reproduce AG")
    path = CACHE / (key + ".npz")
    observe.save(path, rows=ids, codes=data, valid=valid, stats=stats)
    return key, observe.digest(path)


def prepare(workers=4):
    start = perf_counter()
    if MANIFEST.exists():
        raise ValueError("AK cache already complete. Use load() to verify it.")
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
    transfer_design.support(fold)
    ag = json.loads(transfer_design.MANIFEST.read_bytes())
    jobs = [(k, ids, prior["hashes"][k], ag["hashes"][k]) for k, ids in chunks]
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for k, digest in pool.map(_part, jobs):
            hashes[k] = digest
            if len(hashes) % 5 == 0:
                print("AK shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if (inputs != _inputs() or training != cross_design._training(fold)
            or set(hashes) != set(prior["hashes"])):
        raise ValueError("Changed or incomplete AK extraction")
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(inputs=inputs, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def _read(fold, *, codes, diagnostics=None):
    lock = json.loads(MANIFEST.read_bytes())
    keys = p_shards._manifest(fold)
    if (set(lock) != {"inputs", "training", "hashes"} or lock["inputs"] != _inputs()
            or lock["training"] != cross_design._training(fold) or set(lock["hashes"]) != set(keys)):
        raise ValueError("Changed AK inputs, groups or shard set")
    valid, seen = np.zeros((2, len(fold)), dtype=bool)
    arms = {k: np.empty((len(fold), width(k))) for k in CODES} if codes else {}
    for key, rows in observe.chunks(fold):
        path = CACHE / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key]:
            raise ValueError("Changed AK shard digest")
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) != {"rows", "valid", "codes", "stats"} or not np.array_equal(data["rows"], rows)
                    or np.any(np.diff(rows) <= 0) or seen[rows].any()):
                raise ValueError("Changed AK shard layout or row order")
            present = data["valid"]
            if present.shape != rows.shape or present.dtype != np.bool_:
                raise ValueError("Invalid AK support")
            stats = data["stats"]
            _check_stats(stats, present)
            if diagnostics is not None:
                diagnostics[rows] = stats
            if codes:
                values = data["codes"]
                _check(values, present)
                _check_codes(values, stats)
                for j, name in enumerate(CODES):
                    arms[name][rows] = values[:, j]
            valid[rows], seen[rows] = present, True
    if not seen.all():
        raise ValueError("Missing AK observations")
    if codes:
        arms.update(AKq=arms["AK"][:, :192], AKr=arms["AK"][:, 192:], AKoff=arms["AK"][:, :0])
    return valid, arms


def support(fold):
    """True for at least one usable I beat, independently of the AC sampling mask."""
    return _read(fold, codes=False)[0]


def diagnostics(fold):
    """Per-strip beat count, scatter, attenuation and energy checks by arm and block."""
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
        print("Verified AK", len(assignment), int(present.sum()), "supported", observe.digest(MANIFEST))
