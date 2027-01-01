"""N family. Interact stored F3 voltage proxies with lead-local strain."""

from inspect import getsource

import numpy as np

from harness.audit_rules import audit_source
from scripts.build_candidate import _once
from . import blocks

LATERAL = (4, 0, 11, 10)  # aVL, I, V6, V5
ANTERIOR = (6, 7, 8, 9)  # V1 through V4
DESIGN = {
    "N": (LATERAL, ("S", "C")),
    "Nsort": (LATERAL, ("high", "low")),
    "Nshift": (ANTERIOR, ("S", "C")),
    "NS": (LATERAL, ("S",)),
    "NC": (LATERAL, ("C",)),
    "Nzero": ((), ()),
}
NAMES = tuple(DESIGN)
WIDTH = {name: len(columns) for name, (_, columns) in DESIGN.items()}


def width(name):
    """Number of new columns, excluding T and Irel."""
    if name not in WIDTH:
        raise ValueError("Unregistered voltage design")
    return WIDTH[name]


def _voltage_columns(base, leads, columns):
    """Read F3's clipped columns directly, including its zeros on missing leads."""
    if not columns:
        return np.empty((len(base), 0), dtype=np.float64)
    s, c = base[:, 314], base[:, 315]
    values = {"S": s, "C": c, "high": np.maximum(s, c), "low": np.minimum(s, c)}
    measurements = base[:, 342:558].reshape(len(base), 12, 18)[:, leads, :]
    r, inverted, st20, slope = (measurements[:, :, i] for i in (0, 15, 10, 11))
    depression = np.maximum(0., -st20 - slope / 2.)
    strain = np.tanh(r / .7) * inverted * np.tanh(depression)
    mean = strain.mean(axis=1)
    return np.column_stack([mean * values[k] for k in columns])


def additions(t):
    """One independent, original-unit float64 matrix per arm, in registered order."""
    a = np.asarray(t)
    if (a.ndim != 2 or a.shape[1] != 1895 or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()):
        raise ValueError("Expected a finite (n, 1895) T matrix")
    a = a.astype(np.float64, copy=False)
    return {k: _voltage_columns(a, *spec) for k, spec in DESIGN.items()}


def training_source():
    """Expose the exact transform and column definitions for the training audit."""
    src = (f"import numpy as np\n\nDESIGN = {DESIGN!r}\n\n"
           + getsource(_voltage_columns) + "\n" + getsource(additions)).encode("utf-8")
    audit_source(src, "training.py")
    return src


def source(name):
    """Append only the requested interactions to one self-contained T + Irel source."""
    size = width(name)
    src = blocks.inference("Irel")
    if size:
        leads, columns = DESIGN[name]
        old = "    return np.concatenate((base, codes, bounded, bounded ** 2, added), axis=1), checks"
        new = (f"    voltage = _voltage_columns(base, {leads!r}, {columns!r})\n"
               "    return np.concatenate((base, codes, bounded, bounded ** 2, added, voltage), axis=1), checks")
        text = _once(src.decode("utf-8"), old, new)
        fields = tuple(f"{name}.{key}" for key in columns)
        src = (text + "\n" + getsource(_voltage_columns)
               + f"\nFEATURE_NAMES += {fields!r}\n").encode("utf-8")
    audit_source(src, "inference.py")
    return src
