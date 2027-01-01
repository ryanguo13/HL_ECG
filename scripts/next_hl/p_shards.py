"""Read the original grouped-fit P moments without re-running P or writing caches."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from . import observe, occupancy_design as design
from .coherence_design import _verified_raw


@dataclass(frozen=True)
class Strips:
    ids: np.ndarray
    mask: np.ndarray
    Q: np.ndarray
    S: np.ndarray
    prior: np.ndarray

    @property
    def ticks(self):
        return self.mask.sum(1)


def background(strips, grid=0):
    """Recover the complementary means for diagnosis. Never infer support from Q."""
    if grid not in (0, 2):
        raise ValueError("Use the original or shifted windows")
    count = strips.ticks
    size = strips.mask.shape[1]
    valid = (count > 0) & (count < size)

    def remaining(block):
        out = np.zeros_like(block[:, 1])
        n = count[valid].reshape((-1,) + (1,) * (out.ndim - 1))
        out[valid] = (size * block[valid, 1] - n * block[valid, grid]) / (size - n)
        return out

    q, s = remaining(strips.Q), remaining(strips.S)
    if (not np.isfinite(q).all() or not np.isfinite(s).all() or np.any(q < -2e-10)
            or np.any(s + q[..., None] < -2e-10)
            or not np.allclose(q.sum(1), valid, rtol=0, atol=2e-10)):
        raise ValueError("Invalid complementary mass or second moment")
    # Round-off in subtraction can leave a tiny negative mass or energy.
    np.maximum(q, 0., out=q)
    np.maximum(s, -q[..., None], out=s)
    return q, s


def _manifest(fold):
    if not np.array_equal(fold, observe.index()[1]):
        raise ValueError("Different fit assignment")
    lock = json.loads((design.CACHE / "manifest.json").read_bytes())
    training = {observe.token(h): sha256(np.flatnonzero(~np.isin(fold, h)).astype("<i8").tobytes()).hexdigest()
                for h in observe.PARTS}
    if (lock["inputs"] != design._inputs() or lock["training"] != training
            or set(lock["hashes"]) != {k for k, _ in observe.chunks(fold)}
            or any(set(row) != set(training) | {"support"} for row in lock["hashes"].values())):
        raise ValueError("P manifest, training indices or shard set changed")
    stat = observe.RAW.stat()
    _verified_raw(observe.RAW, stat.st_size, stat.st_mtime_ns, lock["inputs"]["base"]["raw"])
    return lock["hashes"]


def _arrays(path, digest, ids, fields):
    if observe.digest(path) != digest:
        raise ValueError("P shard digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"rows", *fields} or not np.array_equal(data["rows"], ids):
            raise ValueError("P shard layout or order mismatch")
        return tuple(data[k] for k in fields)


def _check_mask(mask, n):
    if mask.dtype != np.bool_ or mask.shape != (n, 980):
        raise ValueError("Invalid P sampling mask")
    ticks = mask.sum(1)
    if np.any(ticks % 40) or np.any((ticks > 0) & (ticks < 200)):
        raise ValueError("Incomplete P windows")
    # Adjacent windows merge into runs whose lengths must still be multiples of 40.
    _, endpoints = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    if np.any((endpoints[1::2] - endpoints[::2]) % 40):
        raise ValueError("Fragmented P windows")
    return ticks > 0


def read(held, fold, *, outer_only=False):
    """Q and S use the order local, full, shifted. All three are zero without support."""
    token = observe.token(held)
    if outer_only and len(held) != 1:
        raise ValueError("Expected one outer validation fold")
    hashes = _manifest(fold)
    prior = observe.dictionaries()[token]["gmm_priors"]
    ids = np.flatnonzero(fold == held[0]) if outer_only else np.arange(len(fold))
    mask = np.empty((len(ids), 980), dtype=bool)
    q = np.empty((len(ids), 3, 24))
    s = np.empty((len(ids), 3, 24, 16))
    seen = np.zeros(len(ids), bool)
    for key, rows in observe.chunks(fold):
        if outer_only and fold[rows[0]] != held[0]:
            continue
        dst = np.searchsorted(ids, rows)
        if (np.any(dst >= len(ids)) or not np.array_equal(ids[dst], rows)
                or np.any(seen[dst]) or np.any(np.diff(rows) <= 0)):
            raise ValueError("P shard overlap or wrong fold")
        digest = hashes[key]
        m, = _arrays(design.CACHE / "support" / (key + ".npz"), digest["support"], rows, ("mask",))
        valid = _check_mask(m, len(rows))
        a, b, energy = _arrays(design.CACHE / token / (key + ".npz"), digest[token]["moments"], rows,
                               ("Q", "S", "M"))
        design._check(a, b, energy, valid)
        mask[dst], q[dst], s[dst], seen[dst] = m, a, b, True
    if not seen.all():
        raise ValueError("Missing P observations")
    return Strips(ids, mask, q, s, prior)


if __name__ == "__main__":
    from . import nested

    nested.verify_inputs()
    _, fold = observe.index()
    ticks, overlap = design.support(fold)
    for held in observe.PARTS:
        strips = read(held, fold)
        common = (strips.mask & np.roll(strips.mask, 40, axis=1)).sum(1)
        if (not np.array_equal(strips.ids, np.arange(len(fold)))
                or not np.array_equal(strips.ticks, ticks) or not np.array_equal(common, overlap)):
            raise ValueError("P extraction support disagrees with masks")
        print(observe.token(held), len(fold), int((ticks > 0).sum()), flush=True)
    print("Verified P manifest", observe.digest(design.CACHE / "manifest.json"))
