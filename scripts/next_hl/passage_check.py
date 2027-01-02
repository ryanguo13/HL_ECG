"""Check AQ observation identities and every physical-unit training equation."""

import numpy as np

from . import transport_check as _audit
from .transport_check import CELLS, duplicate, selection


WIDTHS = dict(AQ=672, AQflat=672, AQshift=672, AQbase=336, AQq=528, AQr=480, AQoff=0)


def observations(blocks):
    """Check energy, terminal ratio, uniform flat angles and the shifted angles."""
    for window in (slice(336, 528), slice(528, 672)):
        main, flat, shift = (blocks[k][:, window].reshape(len(blocks[k]), -1, 12)
                             for k in ("AQ", "AQflat", "AQshift"))
        x, y = np.split(main, 2, axis=2)
        energy = x*x + y*y
        if not np.all(energy.sum(axis=(1, 2)) < .5) or np.any(main[:, -1] < 0):
            raise ValueError("AQ invalid energy or terminal sign")
        for name, code in (("AQ", main), ("AQflat", flat), ("AQshift", shift)):
            a, b = np.split(code, 2, axis=2)
            if (not np.array_equal(code[:, -1], main[:, -1])
                    or not np.all(np.abs(a*a+b*b-energy) < 2e-10)
                    or np.any(a*b < 0) or np.any(a*x < 0) or np.any(b*y < 0)):
                raise ValueError(name + " energy, direction or terminal drift")
            if name == "AQ":
                continue
            # A zero step does not reveal its angle. Its exact assignment is checked from P.
            if name == "AQflat":
                left, right = x[:, -1:], y[:, -1:]
            else:
                n = (x.shape[1]-1)//2
                left, right = (np.roll(c[:, :-1], n, axis=1) for c in (x, y))
            if not np.all(np.abs(a[:, :-1]*right-b[:, :-1]*left) < 2e-10):
                raise ValueError(name + " angle mismatch")


def _physical(arms):
    """Independent of the solver's arm map. Only the arrays enter the audit."""
    if set(arms) != set(WIDTHS):
        raise ValueError("Incomplete AQ replay")
    return dict(AN=arms["AQ"], ANturn=arms["AQflat"], ANflat=arms["AQshift"],
                ANbase=arms["AQbase"], ANq=arms["AQq"], ANr=arms["AQr"], ANoff=arms["AQoff"])


def verify(t, f, z, ac, h, y, blocks, heads):
    """Recompute residuals, means and forbidden coefficients without solver factors."""
    return _audit.verify(t, f, z, ac, h, y, _physical(blocks), _physical(heads))
