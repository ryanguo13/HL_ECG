"""Check AO observation identities and every physical-unit training equation."""

import numpy as np

from . import transport_check as _audit
from .transport_check import CELLS, duplicate, selection


WIDTHS = dict(AO=672, AOshift=672, AOsort=672, AObase=336, AOq=528, AOr=480, AOoff=0)


def observations(blocks):
    """Verify the phase-sort and length controls on all rows before any split.

    In both windows, sorting only the six residuals must preserve the six
    predictions and the entire final RMS row. Check the actual values after
    tanh and normalization, where the sort is still monotonic.
    """
    for window in (slice(336, 528), slice(528, 672)):
        main, shift, ordered = (blocks[k][:, window].reshape(len(blocks[k]), -1, 12)
                                for k in ("AO", "AOshift", "AOsort"))
        expected = main.copy()
        expected[:, :-1, 6:] = np.sort(main[:, :-1, 6:], axis=1)
        if not np.array_equal(ordered, expected):
            raise ValueError("AOsort changed prediction, residual order or RMS")
        energy = np.sum(main**2, axis=(1, 2))
        if (not np.all(energy < .5)
                or not np.all(np.abs(energy-np.sum(shift**2, axis=(1, 2))) < 2e-10)
                or not np.array_equal(shift.any(axis=(1, 2)), main.any(axis=(1, 2)))):
            raise ValueError("AOshift block length or fallback drift")


def _physical(arms):
    """Independent of the solver's arm map. Only the arrays enter the audit."""
    if set(arms) != set(WIDTHS):
        raise ValueError("Incomplete AO replay")
    return dict(AN=arms["AO"], ANturn=arms["AOshift"], ANflat=arms["AOsort"],
                ANbase=arms["AObase"], ANq=arms["AOq"], ANr=arms["AOr"], ANoff=arms["AOoff"])


def verify(t, f, z, ac, h, y, blocks, heads):
    """Recompute residuals, means and forbidden coefficients without solver factors."""
    return _audit.verify(t, f, z, ac, h, y, _physical(blocks), _physical(heads))
