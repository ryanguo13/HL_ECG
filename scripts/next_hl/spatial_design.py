"""Pool specified chest-lead pairs within each existing Irel phase."""

import numpy as np

from harness.audit_rules import audit_source
from scripts.build_candidate import _once
from . import blocks

NAMES = ("Lwave", "Lprod", "Lboth", "Lfar")


def width(name):
    if name not in NAMES:
        raise ValueError("Unregistered spatial design")
    return 603 if name in ("Lwave", "Lprod") else 567


def transform(name, z):
    """Preserve Hloop, then reduce r and/or qr after the beatwise summaries."""
    size = width(name)
    z = np.asarray(z)
    if z.ndim != 2 or z.shape[1] != 639 or z.dtype.kind not in "fiu" or not np.isfinite(z).all():
        raise ValueError("Expected a finite (n, 639) Irel matrix")
    z = z.astype(np.float64, copy=False)
    out = np.empty((len(z), size))
    out[:, :351] = z[:, :351]
    start = 351
    for block, keep in ((z[:, 351:495], name == "Lprod"), (z[:, 495:], name == "Lwave")):
        if keep:
            out[:, start:start + 144] = block
            start += 144
            continue
        phase = block.reshape(len(z), 12, 12)
        reduced = out[:, start:start + 108].reshape(len(z), 12, 9)
        reduced[:, :, :6] = phase[:, :, :6]
        chest = phase[:, :, 6:]
        if name == "Lfar":
            reduced[:, :, 6:] = .5 * (chest[:, :, :3] + chest[:, :, 3:])
        else:
            reduced[:, :, 6:] = .5 * (chest[:, :, ::2] + chest[:, :, 1::2])
        start += 108
    return out


def source(name):
    """Build a standalone single-strip predictor with the same column order."""
    size = width(name)
    src = blocks.inference("Irel").decode("utf-8")
    left, right = ((6, 7, 8), (9, 10, 11)) if name == "Lfar" else ((6, 8, 10), (7, 9, 11))
    wave = "z[351:495]" if name == "Lprod" else "_pool_chest(z[351:495])"
    product = "z[495:]" if name == "Lwave" else "_pool_chest(z[495:])"
    src = _once(src, "block_I(strip)[2][:639]", "_pool_irel(block_I(strip)[2])")
    src = _once(src, 'FEATURE_NAMES += tuple("Irel." + str(i) for i in range(639))',
                f'''FEATURE_NAMES += tuple("{name}." + str(i) for i in range({size}))


def _pool_chest(block):
    phase = block.reshape(12, 12)
    pairs = .5 * (phase[:, {left}] + phase[:, {right}])
    return np.column_stack((phase[:, :6], pairs)).ravel()


def _pool_irel(z):
    return np.concatenate((z[:351], {wave}, {product}))''')
    encoded = src.encode("utf-8")
    audit_source(encoded, "inference.py")
    return encoded
