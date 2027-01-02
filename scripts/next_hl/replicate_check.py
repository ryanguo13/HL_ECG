"""Check AR observation identities and every physical-unit training equation."""

import numpy as np

from . import transport_check as _audit
from .transport_check import CELLS, duplicate, selection


WIDTHS = dict(AR=672, ARwithin=672, ARshift=672, ARbase=336, ARq=528, ARr=480, ARoff=0)
TOL = 2e-10


def _unpack(code, name):
    """Invert the normalization separately for each strip, segment and arm."""
    if not np.all(np.abs(code) < 1.):
        raise ValueError(name + " invalid normalized code")
    energy = np.sum(code**2, axis=1)
    if np.any(energy >= .5):
        raise ValueError(name + " invalid energy")
    h = (code * np.sqrt(2./(1.-2.*energy[:, None]))).reshape(len(code), -1, 12)
    if np.any(np.abs(h) >= 1.+TOL) or np.any(h[:, -1] < 0.):
        raise ValueError(name + " invalid tanh range or terminal sign")
    return h


def _rms(h, name):
    """Both terminal rows are compressed after taking the uncompressed RMS.

    Propagate roundoff bounds through inverse tanh. A saturated sample puts
    no finite upper bound on its pre-compression magnitude.
    """
    steps = np.minimum(1., np.abs(h[:, :-1]))
    eps = 2e-12
    lo = np.arctanh(np.maximum(steps-eps, 0.))
    hi = np.arctanh(steps+eps, out=np.full_like(steps, np.inf), where=steps+eps < 1.)
    lower, upper = (np.tanh(np.sqrt(np.mean(x*x, axis=1))) for x in (lo, hi))
    if np.any(h[:, -1] < lower-TOL) or np.any(h[:, -1] > upper+TOL):
        raise ValueError(name + " incompatible terminal RMS")


def observations(blocks):
    """Only the pre-normalization U is shared. Each reconstruction has its own norm."""
    names = ("AR", "ARwithin", "ARshift")
    if (not all(k in blocks for k in names) or not len(blocks["AR"])
            or any(blocks[k].shape != (len(blocks["AR"]), 672) for k in names)):
        raise ValueError("Incomplete AR observation layout")
    for window in (slice(336, 528), slice(528, 672)):
        shared = None
        for name in names:
            h = _unpack(blocks[name][:, window], name)
            _rms(h, name)
            if shared is None:
                shared = h[:, :, :6]
            elif not np.all(np.abs(h[:, :, :6]-shared) < TOL):
                raise ValueError(name + " changed the pre-normalization prediction")


def _physical(arms):
    """Independent of the solver's arm map. Only the arrays enter the audit."""
    if set(arms) != set(WIDTHS):
        raise ValueError("Incomplete AR replay")
    return dict(AN=arms["AR"], ANturn=arms["ARwithin"], ANflat=arms["ARshift"],
                ANbase=arms["ARbase"], ANq=arms["ARq"], ANr=arms["ARr"], ANoff=arms["ARoff"])


def verify(t, f, z, ac, h, y, blocks, heads):
    """Recompute residuals, means and forbidden coefficients without solver factors."""
    return _audit.verify(t, f, z, ac, h, y, _physical(blocks), _physical(heads))
