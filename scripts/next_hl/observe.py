"""Rebuild T from raw fit waveforms. No inherited dictionary or feature inputs."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from time import perf_counter

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from harness import data_vault as vault
from harness.evaluate_policy import _compile, _modules
from policies.candidates.T.builder import sources
from .split import FOLDS, MANIFEST, PRIVATE, PUBLIC, locked_fit

PARTS = tuple(combinations(FOLDS, 1)) + tuple(combinations(FOLDS, 2))
RAW = PRIVATE / "fit.npy"
DIC = PRIVATE / "dictionaries"
OBS = PRIVATE / "observations"


def token(held):
    if held not in PARTS:
        raise ValueError("Expected one or two distinct held-out groups")
    return "".join(map(str, held))


def training_indices(fold, held):
    token(held)
    idx = np.flatnonzero(~np.isin(fold, held))
    if set(fold[idx]) != set(FOLDS) - set(held):
        raise ValueError("Incomplete training groups")
    return idx


def t_sources():
    baseline = json.loads((PUBLIC.parent / "T/metrics.json").read_bytes())
    pair = sources()
    for key, data in zip(("inference", "training"), pair):
        if sha256(data).hexdigest() != baseline[key + "_sha256"]:
            raise ValueError("T source drift")
    return pair


def package():
    a, b = t_sources()
    return _modules(_compile("inference.py", a), _compile("training.py", b))


def digest(path):
    from hashlib import file_digest
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(path)


def materialize(rows, y, fold):
    """Stream only previously authorized, filtered fit records in locked order."""
    PRIVATE.mkdir(parents=True, exist_ok=True)
    tmp = RAW.with_suffix(".tmp")
    raw = np.lib.format.open_memmap(tmp, "w+", dtype=np.float32, shape=(len(rows), 12, 5000))
    assets = vault._ASSETS
    vault._check_version(assets)
    with h5py.File(assets.h5, "r") as h5:
        for start in range(0, len(rows), 128):
            a, b = vault._batch(h5, rows[start:start + 128])
            if not np.array_equal(y[start:start + len(a)], b):
                raise ValueError("Streaming order mismatch")
            raw[start:start + len(a)] = a
    del raw
    tmp.replace(RAW)
    save(PRIVATE / "index.npz", y=y, fold=fold)
    (PRIVATE / "raw.sha256").write_text(digest(RAW), encoding="ascii")


def index():
    from scripts.record_run import _check_labels
    with np.load(PRIVATE / "index.npz", allow_pickle=False) as data:
        y, fold = data["y"], data["fold"]
    lock = json.loads(MANIFEST.read_bytes())
    if (_check_labels(y, lock["n"]) != lock["labels_sha256"] or fold.shape != (len(y),)
            or fold.dtype != np.uint8 or sha256(fold.tobytes()).hexdigest() != lock["assignment_u8_sha256"]):
        raise ValueError("Private index drift")
    return y, fold


def raw_data():
    a = np.load(RAW, mmap_mode="r", allow_pickle=False)
    if a.dtype != np.float32 or a.shape != (17072, 12, 5000):
        raise ValueError("Wrong waveform layout")
    return a


def verify_raw():
    index()
    if digest(RAW) != (PRIVATE / "raw.sha256").read_text(encoding="ascii"):
        raise ValueError("Waveform cache mismatch")


def fit_dictionary(held):
    _, fold = index()
    train = training_indices(fold, held)
    # Exactly the first indexing operation of T._sample_patches. The same
    # linspace on the 512 selected rows is then the identity.
    sample = train[np.linspace(0, len(train) - 1, min(len(train), 512), dtype=int)]
    x = raw_data()[sample]
    with threadpool_limits(1), package() as mod:
        dictionary = mod.training.fit_dictionary(x)
    path = DIC / (token(held) + ".npz")
    save(path, **dictionary)
    return dict(held=token(held), n=len(train), indices_sha256=sha256(train.astype("<i8").tobytes()).hexdigest(),
                dictionary_sha256=digest(path))


def dictionaries():
    records = json.loads((DIC / "manifest.json").read_bytes())
    result = {}
    for held, row in zip(PARTS, records, strict=True):
        key = token(held)
        path = DIC / (key + ".npz")
        train = training_indices(index()[1], held)
        if (row["held"] != key or row["dictionary_sha256"] != digest(path)
                or row["indices_sha256"] != sha256(train.astype("<i8").tobytes()).hexdigest()):
            raise ValueError("Unverified dictionary")
        with np.load(path, allow_pickle=False) as a:
            result[key] = dict(a)
    return result


def encode(inf, x, dictionaries):
    """Share only strip-local work. Each Fisher column belongs to one dictionary."""
    data = {"fixed": np.empty((len(x), 1127))}
    data.update({key: np.empty((len(x), 768)) for key in dictionaries})
    for start in range(0, len(x), 4):
        batch = x[start:start + 4]
        centered, checks = inf._inspect(batch)
        base, _ = inf._f3_kernel(batch, centered, checks)
        bounded = np.tanh(base[:, inf._T_COLUMNS])
        data["fixed"][start:start + len(batch)] = np.column_stack((base, bounded, bounded**2))
        for j, (row, w) in enumerate(zip(centered, checks["weight"])):
            descriptors = inf._descriptors(row, w, inf.CENTERS)
            for key, d in dictionaries.items():
                data[key][start + j] = inf.fisher(descriptors, d)
    if not all(np.isfinite(block).all() for block in data.values()):
        raise ValueError("Non-finite observations")
    return data


def assemble(fixed, code):
    return np.column_stack((fixed[:, :583], code, fixed[:, 583:]))


def smoke():
    raw = raw_data()
    _, fold = index()
    train = training_indices(fold, (0, 1))
    valid = np.flatnonzero(fold == 1)[:12]
    x = raw[valid]
    start = perf_counter()
    with threadpool_limits(1), package() as mod:
        d = mod.training.fit_dictionary(raw[train[:48]])
        data = encode(mod.inference, x, {"trial": d})
        actual = assemble(data["fixed"], data["trial"])
        expected = mod.inference.features_batch(x, d)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(actual, np.stack([mod.inference.features(r, d) for r in x]),
                                   rtol=1e-11, atol=1e-11)
    print(f"Smoke: {actual.shape} exact T batch, also single-record checked, {perf_counter()-start:.2f}s",
          flush=True)


def chunks(fold):
    for i in FOLDS:
        ids = np.flatnonzero(fold == i)
        for j, start in enumerate(range(0, len(ids), 256)):
            yield f"{i}-{j:02d}", ids[start:start+256]


def encode_chunk(job):
    key, ids = job
    x = raw_data()[ids]
    ds = dictionaries()
    with threadpool_limits(1), package() as mod:
        data = encode(mod.inference, x, ds)
        for name in ds:
            np.testing.assert_allclose(assemble(data["fixed"][:1], data[name][:1])[0],
                                       mod.inference.features(x[0], ds[name]), rtol=1e-11, atol=1e-11)
    path = OBS / (key + ".npz")
    save(path, **data)
    return key, digest(path)


def run(workers=5):
    verify_raw()
    _, fold = index()
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(fit_dictionary, PARTS))
        (DIC / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{len(records)} refits in {perf_counter()-start:.1f}s", flush=True)
        hashes = {}
        for key, value in pool.map(encode_chunk, chunks(fold)):
            hashes[key] = value
            if len(hashes) % 10 == 0:
                print(f"{len(hashes)} shards in {perf_counter()-start:.1f}s", flush=True)
    manifest = dict(inputs=observation_inputs(), hashes=hashes)
    (OBS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def observation_inputs():
    """Prevent a partial refit from being paired with older observation shards."""
    return dict(split=digest(MANIFEST), raw=(PRIVATE / "raw.sha256").read_text(encoding="ascii"),
                dictionaries=digest(DIC / "manifest.json"),
                source=sha256(t_sources()[0]).hexdigest())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run"])
    args = parser.parse_args()
    if args.stage == "prepare":
        materialize(*locked_fit())
        verify_raw()
        smoke()
    else:
        run()
