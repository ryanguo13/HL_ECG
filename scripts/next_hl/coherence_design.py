"""Extract O from raw fit strips, separately for each locked training dictionary."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source
from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_o.features import _o_normalize
from scripts.build_candidate import _once
from . import blocks, nested, observe
from .split import PRIVATE, ROOT


# M, C1, R1, C2, R2, Cshift, Rshift. Keep R directly for near-repeated beats.
DESIGN = {"O": (1, 2), "Oskip": (3, 4), "Oshift": (5, 6), "Ocommon": (1,),
          "Odiff": (2,), "Oenergy": (0,), "Ozero": ()}
NAMES = tuple(DESIGN)
CACHE = PRIVATE / "coherence_observations"
FRAGMENT = ROOT / "policies/candidates/next_o/features.py"


def width(name):
    if name not in DESIGN:
        raise ValueError("Unregistered coherence design")
    return len(DESIGN[name]) * 384


_PROJECT = """

def _o_select(wave, patches):
    anchors = _f3_anchors(np.asarray(wave, dtype=np.float64, order="C"))[1]
    slots = _o_windows(anchors)
    return patches[slots.ravel()] if len(slots) >= 5 else patches[:0]


def _o_project(patches, dictionary):
    if not len(patches):
        return np.zeros((7, 24, 16))
    z = whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    q = posterior(z, dictionary["gmm_priors"], mu, var)
    return _o_moments(z, q, mu, var, ((1, 0), (2, 0), (1, 20)))
"""


def source(name):
    """One CPU program. Feature order is T, selected normalized blocks, Irel."""
    size = width(name)
    original = blocks.inference("Irel")
    if not size:
        return original
    text = _once(original.decode("utf-8"),
                 "    codes = np.stack([fisher(_descriptors(row, w, CENTERS), dictionary)\n"
                 '                      for row, w in zip(centered, checks["weight"])])',
                 '    patches = [_descriptors(row, w, CENTERS) for row, w in zip(centered, checks["weight"])]\n'
                 '    codes = np.stack([fisher(p, dictionary) for p in patches])\n'
                 '    local = [_o_project(_o_select(strip, p), dictionary) for strip, p in zip(x, patches)]\n'
                 f'    moments = np.take(np.stack(local), {DESIGN[name]!r}, axis=1)\n'
                 '    extra = _o_normalize(moments, dictionary["gmm_priors"])')
    text = _once(text, "bounded ** 2, added), axis=1)", "bounded ** 2, extra, added), axis=1)")
    marker = 'FEATURE_NAMES += tuple("Irel." + str(i) for i in range(639))'
    text = _once(text, marker, f'FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))\n' + marker)
    src = (text + "\n" + FRAGMENT.read_text(encoding="utf-8") + _PROJECT).encode("utf-8")
    audit_source(src, "inference.py")
    return src


def encode(inf, x, dictionaries):
    """Only the raw strip's selected descriptors are shared between partitions."""
    data = {k: np.empty((len(x), 7, 24, 16)) for k in dictionaries}
    for j, wave in enumerate(x):
        selected = inf._o_select(wave, inf.sample_descriptors(wave, inf.CENTERS))
        for k, d in dictionaries.items():
            data[k][j] = inf._o_project(selected, d)
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Non-finite coherence observations")
    return data


def _stamp(ids):
    return sha256(ids.astype("<i8").tobytes()).hexdigest()


def _inputs():
    return dict(base=observe.observation_inputs(), fragment=observe.digest(FRAGMENT),
                extractor=observe.digest(Path(__file__)), program=sha256(source("O")).hexdigest())


def _part(job):
    key, ids = job
    ds = observe.dictionaries()
    x = observe.raw_data()[ids]
    with threadpool_limits(1), _modules(_compile("inference.py", source("O"))) as mod:
        data = encode(mod.inference, x, ds)
    hashes = {}
    for token, array in data.items():
        path = CACHE / token / (key + ".npz")
        observe.save(path, rows=ids, moments=array)
        hashes[token] = observe.digest(path)
    return key, hashes


def prepare(workers=5):
    """Publish a manifest only after every shard is complete and bound to its inputs."""
    start = perf_counter()
    observe.verify_raw()
    nested.verify_inputs()
    _, fold = observe.index()
    lock = _inputs()
    training = {observe.token(h): _stamp(observe.training_indices(fold, h)) for h in observe.PARTS}
    jobs = list(observe.chunks(fold))
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, values in pool.map(_part, jobs):
            hashes[key] = values
            if len(hashes) % 5 == 0:
                print("O shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if _inputs() != lock or any(set(h) != set(training) for h in hashes.values()):
        raise ValueError("Coherence extraction changed or incomplete")
    manifest = dict(inputs=lock, training=training, hashes=hashes)
    tmp = CACHE / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(CACHE / "manifest.json")


@lru_cache(maxsize=1)
def _verified_raw(path, size, modified, expected):
    # Avoid hashing the same 4 GB again for every partition of one solve.
    if observe.digest(path) != expected:
        raise ValueError("Waveform cache mismatch")


def load(held, fold):
    """Return each arm in the original fit row order, with no training scaling."""
    token = observe.token(held)
    if not np.array_equal(fold, observe.index()[1]):
        raise ValueError("Changed coherence assignment")
    lock = json.loads((CACHE / "manifest.json").read_bytes())
    if lock["inputs"] != _inputs() or lock["training"][token] != _stamp(observe.training_indices(fold, held)):
        raise ValueError("Changed coherence inputs or training rows")
    stat = observe.RAW.stat()
    _verified_raw(observe.RAW, stat.st_size, stat.st_mtime_ns, lock["inputs"]["base"]["raw"])
    priors = observe.dictionaries()[token]["gmm_priors"]
    result = {k: np.empty((len(fold), width(k))) for k in NAMES}
    for key, ids in observe.chunks(fold):
        path = CACHE / token / (key + ".npz")
        if lock["hashes"][key][token] != observe.digest(path):
            raise ValueError("Coherence shard hash mismatch")
        with np.load(path, allow_pickle=False) as shard:
            data = shard["moments"]
            if (not np.array_equal(shard["rows"], ids) or data.shape != (len(ids), 7, 24, 16)
                    or data.dtype != np.float64 or not np.isfinite(data).all()):
                raise ValueError("Invalid coherence shard")
        for name, indices in DESIGN.items():
            if indices:
                result[name][ids] = _o_normalize(np.take(data, indices, axis=1), priors)
    return result


if __name__ == "__main__":
    prepare()
