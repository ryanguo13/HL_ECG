"""Dictionary-independent AF measurements on the locked grouped-fit split."""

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
from . import blocks, cross_design, nested, observe, p_shards
from .split import PRIVATE, ROOT


WIDTHS = dict(AF=1248, AFturn=1248, AFqrank=1248, AFrrank=1248, AFdot=192, AFwedge=1056, AFoff=0)
NAMES = tuple(WIDTHS)
CODES = NAMES[:4]
FRAGMENT = ROOT / "policies/candidates/next_af/features.py"
CACHE = PRIVATE / "alignment_observations"
MANIFEST = CACHE / "manifest.json"
I_DIR = blocks.BLOCKS / "I"


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered alignment arm")
    return WIDTHS[name]


def source(name):
    """Share I's original beat windows and full-trace smoothing with the synchronous H sampler."""
    size = width(name)
    original = cross_design.source("AC")
    if not size:
        return original
    text = _once(original.decode("utf-8"), "def _repolarization(x):", "def _af_beats(x):")
    text = _once(text, "return _i_summary(r, q)", "return _h_trajectory(beats[keep], bounds[keep])/np.sqrt(12.), r, q")
    fallback = "return np.zeros(144), np.zeros(144), np.zeros(288), np.zeros(288)"
    text = _once(text, fallback, "return np.empty((0, 16, 12)), np.empty((0, 12, 12)), np.empty((0, 12))\n\n\n"
                 "def _repolarization(x):\n    _, r, q = _af_beats(x)\n"
                 "    if len(q):\n        return _i_summary(r, q)\n    " + fallback)
    text = _once(text, "block_I(strip)[2][:639]", f'_af_row("{name}", strip)')
    marker = 'FEATURE_NAMES += tuple("Irel." + str(i) for i in range(639))'
    text = _once(text, marker, f'FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))\n' + marker)
    src = (text + "\n" + FRAGMENT.read_text(encoding="utf-8")).encode("utf-8")
    audit_source(src, "inference.py")
    return src


def _inputs():
    return dict(base=observe.observation_inputs(), fisher=observe.digest(observe.OBS / "manifest.json"),
                ac=observe.digest(cross_design.MANIFEST), i=observe.digest(I_DIR / "manifest.json"),
                extractor=observe.digest(Path(__file__)), fragment=observe.digest(FRAGMENT),
                program=sha256(source("AF")).hexdigest(), codes=list(CODES))


def _check(data, valid):
    if (valid.ndim != 1 or valid.dtype != np.bool_ or data.shape != (len(valid), 4, 1248)
            or data.dtype != np.float64 or not np.isfinite(data).all() or data[~valid].any()
            or np.any(np.sum(data[:, :, :192]**2, axis=2) > .5 + 1e-12)
            or np.any(np.sum(data[:, :, 192:]**2, axis=2) > .5 + 1e-12)
            or not np.array_equal(data[:, 0, 192:].view(np.uint64), data[:, 3, 192:].view(np.uint64))):
        raise ValueError("Invalid AF observations or fallback")


def encode(inf, waves, old):
    """Compare the full Irel block in extraction. Also allow a suffix-only synthetic reference."""
    if old.shape not in ((len(waves), 288), (len(waves), 639)) or not np.isfinite(old).all():
        raise ValueError("Invalid Irel reference")
    out = np.empty((len(waves), len(CODES), 1248))
    valid = np.empty(len(waves), dtype=bool)
    for i, x in enumerate(waves):
        u, r, q = inf._af_beats(x)
        valid[i] = len(q) != 0
        reference = inf._i_summary(r, q)[2] if valid[i] else np.zeros(288)
        if not np.array_equal(reference, old[i, -288:]):
            raise ValueError("Irel suffix changed")
        if old.shape[1] == 639 and not np.array_equal(inf.block_H(x)[2], old[i, :351]):
            raise ValueError("Irel prefix changed")
        codes = inf._af_codes(u, r, CODES)
        out[i] = np.stack([codes[k] for k in CODES])
    _check(out, valid)
    return out, valid


def _part(job):
    key, ids, expected = job
    ref = I_DIR / (key + ".npz")
    if observe.digest(ref) != expected:
        raise ValueError("Changed Irel observations")
    with np.load(ref, allow_pickle=False) as saved:
        old = saved["Irel"]
    if old.shape != (len(ids), 639):
        raise ValueError("Invalid Irel shard")
    # File access belongs to the harness. The guarded policy only sees arrays.
    waves = observe.raw_data()[ids]
    with threadpool_limits(1), _modules(_compile("inference.py", source("AF"))) as mod:
        data, valid = encode(mod.inference, waves, old)
    path = CACHE / (key + ".npz")
    observe.save(path, rows=ids, codes=data, valid=valid)
    return key, observe.digest(path)


def prepare(workers=5):
    start = perf_counter()
    if MANIFEST.exists():
        raise ValueError("AF cache already complete. Use load() to verify it.")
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
    jobs = [(k, ids, prior["hashes"][k]) for k, ids in chunks]
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for k, digest in pool.map(_part, jobs):
            hashes[k] = digest
            if len(hashes) % 5 == 0:
                print("AF shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if (inputs != _inputs() or training != cross_design._training(fold)
            or set(hashes) != set(prior["hashes"])):
        raise ValueError("Changed or incomplete AF extraction")
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(inputs=inputs, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def _read(fold, *, codes):
    lock = json.loads(MANIFEST.read_bytes())
    keys = p_shards._manifest(fold)
    if (set(lock) != {"inputs", "training", "hashes"} or lock["inputs"] != _inputs()
            or lock["training"] != cross_design._training(fold) or set(lock["hashes"]) != set(keys)):
        raise ValueError("Changed AF inputs, groups or shard set")
    valid, seen = np.zeros((2, len(fold)), dtype=bool)
    arms = {k: np.empty((len(fold), width(k))) for k in CODES} if codes else {}
    for key, rows in observe.chunks(fold):
        path = CACHE / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key]:
            raise ValueError("Changed AF shard digest")
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) != {"rows", "valid", "codes"} or not np.array_equal(data["rows"], rows)
                    or np.any(np.diff(rows) <= 0) or seen[rows].any()):
                raise ValueError("Changed AF shard layout or row order")
            present = data["valid"]
            if present.shape != rows.shape or present.dtype != np.bool_:
                raise ValueError("Invalid AF support")
            if codes:
                values = data["codes"]
                _check(values, present)
                for j, name in enumerate(CODES):
                    arms[name][rows] = values[:, j]
            valid[rows], seen[rows] = present, True
    if not seen.all():
        raise ValueError("Missing AF observations")
    if codes:
        arms.update(AFdot=arms["AF"][:, :192], AFwedge=arms["AF"][:, 192:], AFoff=arms["AF"][:, :0])
    return valid, arms


def support(fold):
    """True for at least one usable I beat, independently of the AC sampling mask."""
    return _read(fold, codes=False)[0]


def load(held, fold):
    observe.token(held)
    return _read(fold, codes=True)[1]


if __name__ == "__main__":
    with threadpool_limits(1):
        if not MANIFEST.exists():
            prepare()
        _, assignment = observe.index()
        present, features = _read(assignment, codes=True)
        print("Verified AF", len(assignment), int(present.sum()), "supported", observe.digest(MANIFEST))
