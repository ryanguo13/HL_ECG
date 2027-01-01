"""Build audited, single-ECG feature blocks and frozen-form inference sources."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.X.builder import sources as x_sources
from scripts.build_candidate import _once
from .observe import chunks, digest, index, raw_data, save, t_sources, verify_raw
from .split import PRIVATE, ROOT

WIDTH = {"A": 176, "A0": 88, "A1": 88, "B": 268, "B0": 192, "C": 93, "C0": 1,
         "C1": 77, "D": 19, "D0": 7, "D1": 16, "G": 165, "Gshift": 165, "Gcount": 101,
         "Hphase": 285, "Hsort": 285, "Hloop": 351, "Habs": 351,
         "Iwave": 495, "Isort": 495, "Irel": 639, "Iamp": 639}
VARIANTS = {"A": ("A", "A0"), "B": ("B", "B0"), "C": ("C", "C0"), "D": ("D", "D0", "D1"),
            "G": ("G", "Gshift", "Gcount"), "H": ("Hphase", "Hsort", "Hloop", "Habs"),
            "I": ("Iwave", "Isort", "Irel", "Iamp")}
BLOCKS = PRIVATE / "blocks"


def fragment(letter):
    path = ROOT / f"policies/candidates/next_{letter.lower()}/features.py"
    src = path.read_text(encoding="utf-8")
    lines = [line for line in src.splitlines()
             if not line.startswith(("from policies.candidates.F3.extension import ",
                                     "from policies.candidates.next_a.features import ",
                                     "from policies.candidates.next_c.features import "))]
    return _once("\n".join(lines), "def features(x):", f"def block_{letter}(x):")


def block_source(letter):
    if letter == "X":
        return x_sources()[0]
    if letter == "I":
        repolarization = _once(fragment("I"), "def block_I(x):", "def _repolarization(x):")
        return block_source("H") + ("\n" + repolarization + """


def block_I(x):
    h = block_H(x)[2]
    return tuple(np.concatenate((h, z)) for z in _repolarization(x))
""").encode()
    if letter == "H":
        trajectory = _once(fragment("H"), "def block_H(x):", "def _trajectory(x):")
        return block_source("C") + ("\n" + trajectory + """


def block_H(x):
    c = block_C(x)[0]
    return tuple(np.concatenate((c, z)) for z in _trajectory(x))
""").encode()
    if letter == "G":
        # Keep C byte-for-byte intact, including its original same-beat overlap.
        order = _once(fragment("G"), "def block_G(x):", "def _order(x):")
        return block_source("C") + ("\n" + order + """


def block_G(x):
    c = block_C(x)[0]
    paired, shifted = _order(x)
    return tuple(np.concatenate((c, z)) for z in (paired, shifted, paired[::9]))
""").encode()
    src = t_sources()[0].decode()
    if letter in "CD":
        src += "\n\n" + fragment("A")
    return (src + "\n\n" + fragment(letter) + "\n").encode()


def inference(branch):
    """One raw waveform, one linear score per class. Scale and mean are folded into the head."""
    if branch in {"T", "E", "F"}:
        return t_sources()[0]
    if branch == "X":
        return block_source(branch)
    letter = branch[0]
    pos = 0 if branch in ("A1", "C1") else VARIANTS[letter].index(branch)
    measure = f"block_{letter}(strip)[{pos}][:{WIDTH[branch]}]"
    src = block_source(letter).decode()
    src = _once(src, "    return np.concatenate((base, codes, bounded, bounded ** 2), axis=1), checks",
                f"    added = np.stack([{measure} for strip in x])\n"
                "    return np.concatenate((base, codes, bounded, bounded ** 2, added), axis=1), checks")
    src += f'\nFEATURE_NAMES += tuple("{branch}." + str(i) for i in range({WIDTH[branch]}))\n'
    return src.encode()


def extract(letter, x):
    src = block_source(letter)
    with threadpool_limits(1), _modules(_compile("inference.py", src)) as mod:
        if letter == "X":
            data = {"X": mod.inference.features_batch(x)}
        else:
            fun = getattr(mod.inference, "block_" + letter)
            values = [fun(row) for row in x]
            data = {name: np.stack(arr) for name, arr in zip(VARIANTS[letter], zip(*values), strict=True)}
    for key, a in data.items():
        if a.shape != (len(x), WIDTH.get(key, a.shape[1])) or not np.isfinite(a).all():
            raise ValueError("Invalid block " + key)
    return data


def part(task):
    letter, key, ids = task
    data = extract(letter, raw_data()[ids])
    path = BLOCKS / letter / (key + ".npz")
    save(path, **data)
    return key, digest(path)


def prepare(letters, workers=4):
    verify_raw()
    _, fold = index()
    jobs = list(chunks(fold))
    with ProcessPoolExecutor(workers) as pool:
        for letter in letters:
            hashes = dict(pool.map(part, [(letter, k, i) for k, i in jobs]))
            lock = dict(source=sha256(block_source(letter)).hexdigest(), hashes=hashes)
            (BLOCKS / letter / "manifest.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
            print(letter, len(hashes), "verified shards", flush=True)


def load_blocks(letters):
    _, fold = index()
    arrays = {}
    for letter in letters:
        folder = BLOCKS / letter
        lock = json.loads((folder / "manifest.json").read_bytes())
        if sha256(block_source(letter)).hexdigest() != lock["source"]:
            raise ValueError("Feature code changed")
        for key, ids in chunks(fold):
            path = folder / (key + ".npz")
            if lock["hashes"][key] != digest(path):
                raise ValueError("Corrupt feature shard")
            with np.load(path, allow_pickle=False) as shard:
                for name, data in shard.items():
                    if name not in arrays:
                        arrays[name] = np.empty((len(fold), data.shape[1]))
                    arrays[name][ids] = data
    return arrays


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("letters", nargs="+", choices=(*VARIANTS, "X"))
    prepare(parser.parse_args().letters)
