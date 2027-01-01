"""Train-partition-specific P moments and single-record CPU source. Grouped fit only."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from harness.audit_rules import audit_source
from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_p.features import _p_block
from scripts.build_candidate import _once
from . import blocks, nested, observe
from .coherence_design import _stamp, _verified_raw
from .split import PRIVATE, ROOT


WIDTHS = dict(P=408, Pwhole=408, Pshift=408, Pmix=384, Pmass=24, Pscatter=384,
              PfullS=384, Pecho=384, Pwide=768, Pzero=0)
NAMES = tuple(WIDTHS)
CACHE = PRIVATE / "occupancy_observations"
FRAGMENT = ROOT / "policies/candidates/next_p/features.py"


def width(name):
    if name not in WIDTHS:
        raise ValueError("Unregistered occupancy design")
    return WIDTHS[name]


def source(name):
    """The unchanged T block, one selected P block, then Irel."""
    size = width(name)
    original = blocks.inference("Irel")
    if not size:
        return original
    text = _once(original.decode("utf-8"),
                 "    codes = np.stack([fisher(_descriptors(row, w, CENTERS), dictionary)\n"
                 '                      for row, w in zip(centered, checks["weight"])])',
                 '    patches = [_descriptors(row, w, CENTERS) for row, w in zip(centered, checks["weight"])]\n'
                 '    codes = np.stack([fisher(p, dictionary) for p in patches])\n'
                 f'    extra = _p_features("{name}", x, patches, codes, dictionary)')
    text = _once(text, "bounded ** 2, added), axis=1)", "bounded ** 2, extra, added), axis=1)")
    marker = 'FEATURE_NAMES += tuple("Irel." + str(i) for i in range(639))'
    text = _once(text, marker, f'FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))\n' + marker)
    src = (text + "\n" + FRAGMENT.read_text(encoding="utf-8")).encode("utf-8")
    audit_source(src, "inference.py")
    return src


def _check(q, s, m, valid):
    n = len(valid)
    if (q.shape != (n, 3, 24) or s.shape != (n, 3, 24, 16) or m.shape != (n, 24, 16)
            or any(a.dtype != np.float64 or not np.isfinite(a).all() or a[~valid].any() for a in (q, s, m))
            or np.any(q < 0) or np.any(m < 0) or np.any(s + q[..., None] < -2e-12)
            or np.max(np.abs(q.sum(2) - valid[:, None])) > 2e-12
            or np.max(np.abs(m - (s[:, 0] + q[:, 0, :, None]))) > 2e-12):
        raise ValueError("Invalid P moments or unsupported rows")


def encode(inf, x, dictionaries):
    """Share anchors and raw patches, never the posterior of a different dictionary."""
    n = len(x)
    mask = np.zeros((n, 980), dtype=bool)
    data = {key: (np.empty((n, 3, 24)), np.empty((n, 3, 24, 16)), np.empty((n, 24, 16)))
            for key in dictionaries}
    for i, wave in enumerate(x):
        slots = inf._p_slots(inf._f3_anchors(wave.astype(float))[1])
        mask[i, slots] = True
        if mask[i].sum() != len(slots):
            raise ValueError("Repeated occupancy grid index")
        patches = inf.sample_descriptors(wave, inf.CENTERS)
        for key, d in dictionaries.items():
            q, s, m = data[key]
            q[i], s[i], m[i] = inf._p_project(patches, slots, d)
    valid = mask.any(1)
    for q, s, m in data.values():
        _check(q, s, m, valid)
    return mask, data


def _inputs():
    return dict(base=observe.observation_inputs(), fisher=observe.digest(observe.OBS / "manifest.json"),
                fragment=observe.digest(FRAGMENT), extractor=observe.digest(Path(__file__)),
                program=sha256(source("P")).hexdigest())


def _echo_stamp(values):
    if values.dtype != np.float64 or values.shape[1:] != (384,) or not np.isfinite(values).all():
        raise ValueError("Wrong T Fisher second order layout")
    return sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()


def _part(job):
    key, ids = job
    dictionaries = observe.dictionaries()
    x = observe.raw_data()[ids]
    with threadpool_limits(1), _modules(_compile("inference.py", source("P"))) as mod:
        mask, data = encode(mod.inference, x, dictionaries)
    path = CACHE / "support" / (key + ".npz")
    observe.save(path, rows=ids, mask=mask)
    hashes = {"support": observe.digest(path)}
    with np.load(observe.OBS / (key + ".npz"), allow_pickle=False) as fisher:
        for token, (q, s, m) in data.items():
            path = CACHE / token / (key + ".npz")
            observe.save(path, rows=ids, Q=q, S=s, M=m)
            hashes[token] = dict(moments=observe.digest(path), echo=_echo_stamp(fisher[token][:, 384:]))
    return key, hashes


def prepare(workers=4):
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
                print("P shards", len(hashes), "/", len(jobs), f"{perf_counter()-start:.1f}s", flush=True)
    expected = set(training) | {"support"}
    if (_inputs() != lock or len(hashes) != len(jobs)
            or any(set(h) != expected for h in hashes.values())):
        raise ValueError("Changed or incomplete P extraction")
    tmp = CACHE / "manifest.tmp"
    tmp.write_text(json.dumps(dict(inputs=lock, training=training, hashes=hashes), indent=2), encoding="utf-8")
    tmp.replace(CACHE / "manifest.json")


def _locked(fold):
    if not np.array_equal(fold, observe.index()[1]):
        raise ValueError("Changed occupancy assignment")
    lock = json.loads((CACHE / "manifest.json").read_bytes())
    if lock["inputs"] != _inputs():
        raise ValueError("Changed occupancy inputs")
    stat = observe.RAW.stat()
    _verified_raw(observe.RAW, stat.st_size, stat.st_mtime_ns, lock["inputs"]["base"]["raw"])
    return lock


def _support(fold, lock):
    ticks, overlap = np.zeros((2, len(fold)), dtype=int)
    for key, ids in observe.chunks(fold):
        path = CACHE / "support" / (key + ".npz")
        if observe.digest(path) != lock["hashes"][key]["support"]:
            raise ValueError("Occupancy support hash mismatch")
        with np.load(path, allow_pickle=False) as shard:
            mask = shard["mask"]
            if (not np.array_equal(shard["rows"], ids) or mask.dtype != np.bool_
                    or mask.shape != (len(ids), 980)):
                raise ValueError("Invalid occupancy mask layout")
        ticks[ids] = mask.sum(1)
        overlap[ids] = (mask & np.roll(mask, 40, axis=1)).sum(1)
    if np.any(ticks % 40) or np.any((ticks > 0) & (ticks < 200)) or np.any(overlap > ticks):
        raise ValueError("Invalid occupancy support")
    return ticks, overlap


def support(fold):
    """Fit-order valid tick counts and intersections with the +40 cyclic shift."""
    return _support(fold, _locked(fold))


def load(held, fold, t=None):
    """Restore fit row order and original feature units. Optional t is the exact T matrix."""
    token = observe.token(held)
    lock = _locked(fold)
    if lock["training"][token] != _stamp(observe.training_indices(fold, held)):
        raise ValueError("Changed occupancy training rows")
    if t is not None and t.shape != (len(fold), 1895):
        raise ValueError("Wrong T matrix shape")
    prior = observe.dictionaries()[token]["gmm_priors"]
    ticks, _ = _support(fold, lock)
    result = {name: np.empty((len(fold), width(name))) for name in NAMES}
    for key, ids in observe.chunks(fold):
        path = CACHE / token / (key + ".npz")
        expected = lock["hashes"][key][token]
        if observe.digest(path) != expected["moments"]:
            raise ValueError("Occupancy shard hash mismatch")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["rows"], ids):
                raise ValueError("Changed occupancy row order")
            q, s, m = data["Q"], data["S"], data["M"]
        valid = ticks[ids] > 0
        _check(q, s, m, valid)
        if t is None:
            with np.load(observe.OBS / (key + ".npz"), allow_pickle=False) as fisher:
                echo = fisher[token][:, 384:]
        else:
            echo = t[ids, 967:1351]
        if _echo_stamp(echo) != expected["echo"]:
            raise ValueError("Changed T Fisher echo")
        for name in NAMES:
            result[name][ids] = _p_block(name, q, s, m, prior, echo, valid)
    return result


if __name__ == "__main__":
    prepare()
    counts, common = support(observe.index()[1])
    print("P supported rows, ticks, shared ticks", int((counts > 0).sum()), counts.sum(), common.sum())
