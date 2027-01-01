"""Grouped-fit AC observations and the matching CPU inference program."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source
from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_ac.features import _ac_blocks
from scripts.build_candidate import _once
from . import enrichment_design, nested, observe, occupancy_design, p_shards
from .coherence_design import _stamp
from .split import PRIVATE, ROOT


WIDTHS = dict(AC=960, ACshift=960, ACabs=960, ACrms=960, ACraw=960, ACdiag=384, ACcross=576, ACoff=0)
NAMES = tuple(WIDTHS)
CODES = ("D0", "C", "Cshift", "Cabs", "Crms")
PACKED = 384 + 4 * 576
CACHE = PRIVATE / "cross_observations"
FRAGMENT = ROOT / "policies/candidates/next_ac/features.py"
MANIFEST = CACHE / "manifest.json"


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered cross arm")
    return WIDTHS[name]


def source(name):
    """T, Vraw's F and Z, one AC block, Irel. ACoff has no new columns."""
    size = width(name)
    original = enrichment_design.source("Vraw")
    if not size:
        return original
    text = _once(original.decode("utf-8"), 'extra = _v_features("Vraw", x, patches, dictionary)',
                 f'extra = _ac_features("{name}", x, patches, dictionary)')
    marker = 'FEATURE_NAMES += tuple("Vraw." + str(i) for i in range(816))'
    text = _once(text, marker, marker + f'\nFEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))')
    result = (text + "\n" + FRAGMENT.read_text(encoding="utf-8")).encode("utf-8")
    audit_source(result, "inference.py")
    return result


def _inputs():
    return dict(base=observe.observation_inputs(), fisher=observe.digest(observe.OBS / "manifest.json"),
                p=observe.digest(occupancy_design.CACHE / "manifest.json"), codes=list(CODES),
                fragment=observe.digest(FRAGMENT), extractor=observe.digest(Path(__file__)),
                program=sha256(source("AC")).hexdigest())


def _training(fold):
    return {observe.token(h): _stamp(observe.training_indices(fold, h)) for h in observe.PARTS}


def _mask(key, ids, expected):
    path = occupancy_design.CACHE / "support" / (key + ".npz")
    mask, = p_shards._arrays(path, expected, ids, ("mask",))
    p_shards._check_mask(mask, len(ids))
    return mask


def _check(data, valid):
    if (valid.dtype != np.bool_ or valid.ndim != 1 or data.shape != (len(valid), PACKED) or data.dtype != np.float64
            or not np.isfinite(data).all() or data[~valid].any()):
        raise ValueError("Invalid AC observations or fallback")
    if np.any(data[:, 1536:] < 0):
        raise ValueError("Negative absolute or RMS measurement")
    for block in (data[:, :384], data[:, 384:].reshape(-1, 576)):
        if np.any(np.sum(block * block, axis=1) > .5 + 2e-12):
            raise ValueError("Invalid AC block normalization")


def encode(inf, x, dictionaries, mask):
    """Recompute complete windows, then share only dictionary-independent descriptors."""
    if mask.shape != (len(x), 980) or mask.dtype != np.bool_:
        raise ValueError("Invalid AC mask")
    result = {k: np.zeros((len(x), PACKED)) for k in dictionaries}
    for i, wave in enumerate(x):
        slots = inf._p_slots(inf._f3_anchors(wave.astype(float))[1])
        if not np.array_equal(slots, np.flatnonzero(mask[i])):
            raise ValueError("AC and P windows differ")
        if 200 <= len(slots) < 980:
            take = slots.reshape(-1, 40)[:, :16].ravel()
            patch = inf.sample_descriptors(wave, inf.CENTERS[take])
            for token, d in dictionaries.items():
                result[token][i] = inf._ac_codes(patch, d)
    valid = (mask.sum(1) >= 200) & (mask.sum(1) < 980)
    for data in result.values():
        _check(data, valid)
    return result


def _part(job):
    key, ids, expected = job
    mask = _mask(key, ids, expected)
    x, dictionaries = observe.raw_data()[ids], observe.dictionaries()
    with threadpool_limits(1), _modules(_compile("inference.py", source("AC"))) as mod:
        data = encode(mod.inference, x, dictionaries, mask)
    hashes = {}
    for token, block in data.items():
        path = CACHE / token / (key + ".npz")
        observe.save(path, rows=ids, codes=block)
        hashes[token] = observe.digest(path)
    return key, hashes


def prepare(workers=5):
    start = perf_counter()
    if MANIFEST.exists():
        raise ValueError("AC cache already complete. Use read() to verify it.")
    observe.verify_raw()
    nested.verify_inputs()
    _, fold = observe.index()
    inputs, training = _inputs(), _training(fold)
    p = p_shards._manifest(fold)
    jobs = [(key, ids, p[key]["support"]) for key, ids in observe.chunks(fold)]
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, values in pool.map(_part, jobs):
            hashes[key] = values
            if len(hashes) % 5 == 0:
                print("AC shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    if (inputs != _inputs() or training != _training(fold) or set(hashes) != set(p)
            or any(set(values) != set(training) for values in hashes.values())):
        raise ValueError("Changed or incomplete AC extraction")
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(inputs=inputs, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def _arms(codes):
    return _ac_blocks(codes, NAMES)


def read(held, fold, *, outer_only=False):
    """Return ordered fit offsets and only the additional AC columns for this dictionary."""
    token = observe.token(held)
    if outer_only and len(held) != 1:
        raise ValueError("Expected one outer holdout")
    lock = json.loads(MANIFEST.read_bytes())
    p = p_shards._manifest(fold)
    training = _training(fold)
    if (set(lock) != {"inputs", "training", "hashes"} or lock["inputs"] != _inputs()
            or lock["training"] != training or set(lock["hashes"]) != set(p)
            or any(set(row) != set(training) for row in lock["hashes"].values())):
        raise ValueError("Changed AC inputs, training rows or shards")
    ids = np.flatnonzero(fold == held[0]) if outer_only else np.arange(len(fold))
    codes = np.empty((len(ids), PACKED))
    seen = np.zeros(len(ids), dtype=bool)
    for key, rows in observe.chunks(fold):
        if outer_only and fold[rows[0]] != held[0]:
            continue
        dst = np.searchsorted(ids, rows)
        if (np.any(dst >= len(ids)) or not np.array_equal(ids[dst], rows)
                or np.any(np.diff(rows) <= 0) or seen[dst].any()):
            raise ValueError("Unexpected AC row order or overlap")
        ticks = _mask(key, rows, p[key]["support"]).sum(1)
        path = CACHE / token / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key][token]:
            raise ValueError("Changed AC shard digest")
        with np.load(path, allow_pickle=False) as shard:
            if set(shard.files) != {"rows", "codes"} or not np.array_equal(shard["rows"], rows):
                raise ValueError("Changed AC shard layout")
            block = shard["codes"]
        _check(block, (ticks >= 200) & (ticks < 980))
        codes[dst] = block
        seen[dst] = True
    if not seen.all():
        raise ValueError("Missing AC records")
    return ids, _arms(codes)


def load(held, fold):
    return read(held, fold)[1]


if __name__ == "__main__":
    with threadpool_limits(1):
        if not MANIFEST.exists():
            prepare()
        _, assignment = observe.index()
        for part in observe.PARTS:
            arrays = load(part, assignment)
            print("Verified AC", observe.token(part), len(arrays["AC"]), flush=True)
            del arrays
