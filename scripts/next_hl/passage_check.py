"""Check AQ observation identities and every physical-unit training equation."""

import numpy as np

from . import transport_check as _audit
from .transport_check import CELLS, duplicate, selection


WIDTHS = dict(AQ=672, AQflat=672, AQshift=672, AQbase=336, AQq=528, AQr=480, AQoff=0)


def observations(blocks):
    """Check each Q/R block on every strip, including the two zero fallbacks.

    D's last row is the RMS of its time rows even after normalization.
    U's RMS precedes tanh, so the same identity does not apply to U.
    """
    for window in (slice(336, 528), slice(528, 672)):
        main, absolute, ordered = (blocks[k][:, window].reshape(len(blocks[k]), -1, 12)
                                   for k in ("AQ", "AQflat", "AQshift"))
        if (not np.array_equal(ordered[:, :, :6], main[:, :, :6])
                or not np.array_equal(ordered[:, -1, 6:], main[:, -1, 6:])
                or not np.array_equal(ordered[:, :-1, 6:], np.sort(main[:, :-1, 6:], axis=1))):
            raise ValueError("AQshift changed U, D order or RMS")
        if not np.array_equal(absolute[:, :, :6], main[:, :, :6]) or np.any(absolute[:, :, 6:] < 0):
            raise ValueError("AQflat changed U or has negative amplitudes")
        d = main[:, :, 6:]
        energy = np.sum(d**2, axis=(1, 2))
        if np.any(d.any(axis=(1, 2)) & ~main[:, :, :6].any(axis=(1, 2))):
            raise ValueError("AQ nonzero D without U")
        for name, code in (("AQ", main), ("AQflat", absolute), ("AQshift", ordered)):
            values = code[:, :, 6:]
            rms = np.sqrt(np.mean(values[:, :-1]**2, axis=1))
            if (not np.all(np.sum(code**2, axis=(1, 2)) < .5) or np.any(code[:, -1] < 0)
                    or not np.all(np.abs(values[:, -1]-rms) < 2e-10)
                    or not np.all(np.abs(np.sum(values**2, axis=(1, 2))-energy) < 2e-10)
                    or not np.array_equal(values.any(axis=(1, 2)), d.any(axis=(1, 2)))):
                raise ValueError(name + " block length, RMS or fallback drift")


def _physical(arms):
    """Independent of the solver's arm map. Only the arrays enter the audit."""
    if set(arms) != set(WIDTHS):
        raise ValueError("Incomplete AQ replay")
    return dict(AN=arms["AQ"], ANturn=arms["AQflat"], ANflat=arms["AQshift"],
                ANbase=arms["AQbase"], ANq=arms["AQq"], ANr=arms["AQr"], ANoff=arms["AQoff"])


def verify(t, f, z, ac, h, y, blocks, heads):
    """Recompute residuals, means and forbidden coefficients without solver factors."""
    return _audit.verify(t, f, z, ac, h, y, _physical(blocks), _physical(heads))
