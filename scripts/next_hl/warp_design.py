"""Dictionary-independent AL measurements on the locked grouped-fit split."""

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


WIDTHS = dict(AL=336, ALshift=336, ALflip=336, ALsame=336, ALq=192, ALr=144, ALoff=0)
NAMES = tuple(WIDTHS)
CODES = NAMES[:4]
FRAGMENT = ROOT / "policies/candidates/next_al/features.py"
CACHE = PRIVATE / "warp_observations"
MANIFEST = CACHE / "manifest.json"
I_DIR = blocks.BLOCKS / "I"
STATS = ("beats", "fallback", "edge0", "edge1", "target", "actual", "delta2",
         "offset0_sq", "offset1_sq", "abs0", "abs1")
TOL = 2e-10


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered warp arm")
    return WIDTHS[name]


def source(name):
    """Share I's original beat windows and full-trace smoothing with the synchronous H sampler."""
    size = width(name)
    original = cross_design.source("AC")
    if not size:
        return original
    text = _once(original.decode("utf-8"), "def _repolarization(x):", "def _al_beats(x):")
    # Expose both samplers just before amplitude normalization, keeping their
    # integer endpoint arithmetic and the original H and I paths intact.
    text = _once(text, "def _h_trajectory(beats, bounds):", "def _h_trajectory(beats, bounds, raw=False):")
    text = _once(text, "return voltage / np.sqrt(np.mean(voltage ** 2,",
                 "if raw:\n        return voltage\n    return voltage / np.sqrt(np.mean(voltage ** 2,")
    text = _once(text, "def _i_phase(signal, baseline, a, b):", "def _i_phase(signal, baseline, a, b, raw=False):")
    text = _once(text, "return np.tanh((v - baseline[:, None, :]) / .1)",
                 "v = v - baseline[:, None, :]\n    return v if raw else np.tanh(v / .1)")
    text = _once(text, "r = _i_phase(signal, baseline[keep], a, b)",
                 "r = _i_phase(signal, baseline[keep], a, b, raw=True)")
    text = _once(text, "return _i_summary(r, q)", "return _h_trajectory(beats[keep], bounds[keep], raw=True), r, q")
    fallback = "return np.zeros(144), np.zeros(144), np.zeros(288), np.zeros(288)"
    text = _once(text, fallback, "return np.empty((0, 16, 12)), np.empty((0, 12, 12)), np.empty((0, 12))\n\n\n"
                 "def _repolarization(x):\n    _, r, q = _al_beats(x)\n"
                 "    if len(q):\n        return _i_summary(np.tanh(r/.1), q)\n    " + fallback)
    text = _once(text, "block_I(strip)[2][:639]", f'_al_row("{name}", strip)')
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
                program=sha256(source("AL")).hexdigest(), codes=list(CODES))


def _check(data, valid):
    if (valid.ndim != 1 or valid.dtype != np.bool_ or data.shape != (len(valid), 4, 336)
            or data.dtype != np.float64 or not np.isfinite(data).all() or data[~valid].any()):
        raise ValueError("Invalid AL observations or fallback")
    for block in (data[:, :, :192], data[:, :, 192:]):
        energy = np.sum(block**2, axis=2)
        if np.any(energy > .5+TOL) or np.any(abs(energy-energy[:, 3:]) >= TOL):
            raise ValueError("AL block energy drift")
        delta = np.sum((block[:, :3]-block[:, 3:])**2, axis=2)
        if np.any(abs(delta-delta[:, :1]) >= TOL):
            raise ValueError("AL perturbation drift")
        same = block[:, 3]
        length = np.sqrt(energy[:, 3:])
        u = np.divide(same, length, out=np.zeros_like(same), where=length > 0)
        projection = np.sum(block[:, 0]*u, axis=1, keepdims=True)*u
        if np.any(abs(block[:, 2]+block[:, 0]-2.*projection) >= TOL):
            raise ValueError("ALflip direction drift")


def _check_stats(stats, valid):
    if (stats.shape != (len(valid), 3, 2, len(STATS)) or stats.dtype != np.float64
            or not np.isfinite(stats).all() or np.any(stats < 0) or stats[~valid].any()):
        raise ValueError("Invalid AL statistics or fallback")
    beats, fallback, _, _, target, actual, delta = np.moveaxis(stats[..., :7], -1, 0)
    edges, squares, absolute = stats[..., 2:4], stats[..., 7:9], stats[..., 9:]
    shared = stats[..., [1, 2, 3, 4, 7, 8, 9, 10]]
    short = (beats > 0) & (beats < 5)
    if (np.any(beats[valid] < 1) or np.any(beats % 1) or np.any(beats != beats[:, :1, :1])
            or np.any(shared != shared[:, :1]) or np.any(edges % 1) or np.any(edges > squares+TOL)
            or np.any(squares > absolute+TOL) or np.any(absolute > beats[..., None]+TOL)
            or np.any(absolute**2 > squares*beats[..., None]+TOL)
            or np.any(fallback % 1) or np.any(fallback > 1) or np.any(fallback[short] != 1)
            or np.any((beats >= 5) & (fallback == 0) & ((target <= 1e-20) | (delta == 0)))
            or absolute[short].any() or delta[fallback == 1].any()
            or np.any(abs(delta-delta[:, :1]) >= TOL) or np.any(target > .5+TOL)
            or np.any(abs(actual-target) >= TOL) or np.any(delta > 4.*target+TOL)):
        raise ValueError("AL displacement, fallback or energy drift")


def _check_codes(data, stats):
    for j, block in enumerate((data[:, :, :192], data[:, :, 192:])):
        fallback = stats[:, 0, j, 1] == 1
        if np.any(block[fallback] != block[fallback, 3:]):
            raise ValueError("Changed AL block fallback")
        if (np.any(abs(np.sum(block[:, 3]**2, axis=1)-stats[:, 0, j, 4]) >= TOL)
                or np.any(abs(np.sum(block[:, :3]**2, axis=2)-stats[:, :, j, 5]) >= TOL)
                or np.any(abs(np.sum((block[:, :3]-block[:, 3:])**2, axis=2)-stats[:, :, j, 6]) >= TOL)):
            raise ValueError("AL codes differ from diagnostic energies")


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
        codes = inf._al_codes(qrs, rep, CODES, None if stats is None else stats[i])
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
    with threadpool_limits(1), _modules(_compile("inference.py", source("AL"))) as mod:
        data, valid = encode(mod.inference, waves, old, stats)
    shared = transfer_design.CACHE / (key+".npz")
    if observe.digest(shared) != ag_digest:
        raise ValueError("Changed AG shard")
    with np.load(shared, allow_pickle=False) as ag:
        if (not np.array_equal(ag["rows"], ids) or not np.array_equal(ag["valid"], valid)
                or not np.array_equal(ag["codes"][:, 0].view(np.uint64), data[:, 3].view(np.uint64))):
            raise ValueError("ALsame does not exactly reproduce AG")
    path = CACHE / (key + ".npz")
    observe.save(path, rows=ids, codes=data, valid=valid, stats=stats)
    return key, observe.digest(path)


def prepare(workers=6):
    start = perf_counter()
    if MANIFEST.exists():
        raise ValueError("AL cache already complete. Use load() to verify it.")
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
                print("AL shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if (inputs != _inputs() or training != cross_design._training(fold)
            or set(hashes) != set(prior["hashes"])):
        raise ValueError("Changed or incomplete AL extraction")
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(inputs=inputs, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def _read(fold, *, codes, diagnostics=None):
    lock = json.loads(MANIFEST.read_bytes())
    keys = p_shards._manifest(fold)
    if (set(lock) != {"inputs", "training", "hashes"} or lock["inputs"] != _inputs()
            or lock["training"] != cross_design._training(fold) or set(lock["hashes"]) != set(keys)):
        raise ValueError("Changed AL inputs, groups or shard set")
    valid, seen = np.zeros((2, len(fold)), dtype=bool)
    arms = {k: np.empty((len(fold), width(k))) for k in CODES} if codes else {}
    for key, rows in observe.chunks(fold):
        path = CACHE / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key]:
            raise ValueError("Changed AL shard digest")
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) != {"rows", "valid", "codes", "stats"} or not np.array_equal(data["rows"], rows)
                    or np.any(np.diff(rows) <= 0) or seen[rows].any()):
                raise ValueError("Changed AL shard layout or row order")
            present = data["valid"]
            if present.shape != rows.shape or present.dtype != np.bool_:
                raise ValueError("Invalid AL support")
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
        raise ValueError("Missing AL observations")
    if codes:
        arms.update(ALq=arms["AL"][:, :192], ALr=arms["AL"][:, 192:], ALoff=arms["AL"][:, :0])
    return valid, arms


def support(fold):
    """True for at least one usable I beat, independently of the AC sampling mask."""
    return _read(fold, codes=False)[0]


def diagnostics(fold):
    """Per-strip beat counts, fallbacks, endpoint displacements and block energies."""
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
        print("Verified AL", len(assignment), int(present.sum()), "supported", observe.digest(MANIFEST))
