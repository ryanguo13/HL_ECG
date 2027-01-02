"""AR grouped ridge using the same training-only linear systems as AN.

The features have different meanings. Widths, masks, penalties and the AL,
Q and R deletion layout are identical. Reuse only the array solver, which has
no file or prediction inputs. Every call refits all seven arms on the rows
supplied by the current partition.
"""

from . import transport_solver as _ridge
from .constraint import GRID


_SLOTS = {
    "AR": "AN", "ARwithin": "ANturn", "ARshift": "ANflat", "ARbase": "ANbase",
    "ARq": "ANq", "ARr": "ANr", "ARoff": "ANoff",
}
NAMES = tuple(_SLOTS)
FULL = NAMES[:4]
LAYOUT = {name: _ridge.LAYOUT[key].copy() for name, key in _SLOTS.items()}


def _arrays(blocks):
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AR design")
    if tuple(_SLOTS.values()) != _ridge.NAMES or _ridge.GRID != GRID:
        raise ValueError("AR ridge layout or grid drift")
    return {key: blocks[name] for name, key in _SLOTS.items()}


def validate(blocks, n):
    """Check every AL prefix, retained Q/R column, dimension and finite value."""
    return _ridge.validate(_arrays(blocks), n)


def solve(t, f, z, ac, h, y, blocks):
    """Six physical-unit heads per arm in T, F, Z, AC, arm, Irel order."""
    heads = _ridge.solve(t, f, z, ac, h, y, _arrays(blocks))
    return {name: heads[key] for name, key in _SLOTS.items()}
