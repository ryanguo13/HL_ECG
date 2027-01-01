"""Fit the AK observations with the existing seven-slot constrained ridge solver."""

import numpy as np

from . import transfer_solver as ridge
from .constraint import GRID


FULL = ("AK", "AKshift", "AKdiag", "AKsame")
NAMES = (*FULL, "AKq", "AKr", "AKoff")
LAYOUT = {name: np.arange(336) for name in FULL}
LAYOUT.update(AKq=np.arange(192), AKr=np.arange(192, 336), AKoff=np.arange(0))

# The four full slots are independent. Only the first supplies the two deletions.
_SLOTS = dict(zip(NAMES, ridge.NAMES, strict=True))
if (tuple(_SLOTS[k] for k in FULL) != ridge.FULL or _SLOTS["AK"] != "AG"
        or any(not np.array_equal(LAYOUT[k], ridge.LAYOUT[v]) for k, v in _SLOTS.items())):
    raise ValueError("Incompatible AK constrained ridge layout")


def _slots(blocks):
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AK design")
    return {slot: blocks[name] for name, slot in _SLOTS.items()}


def validate(blocks, n):
    return ridge.validate(_slots(blocks), n)


def solve(t, f, z, ac, h, y, blocks):
    """All seven paths are new solves. The slot names do not load any AG heads."""
    paths = ridge.solve(t, f, z, ac, h, y, _slots(blocks))
    return {name: paths[slot] for name, slot in _SLOTS.items()}
