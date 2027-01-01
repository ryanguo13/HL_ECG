"""Independent batched check of the grouped-fit AA heads, using training rows only."""

from collections.abc import Mapping

import numpy as np

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from .constraint import GRID

NAMES = ("AA", "AAlow", "AAperm", "AAopen", "AAmi0", "AAhalf", "AAall", "AAoff")
RANKS = {"AA": 24, "AAlow": 24, "AAperm": 24, "AAhalf": 12}
MI = CLASSES.index("MI")
SH = np.array([name in ("STTC", "HYP") for name in CLASSES])
Z = slice(2303, 2711)
H = slice(2711, 3350)


def _array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return a.astype(np.float64, copy=False)


def _max_abs(x):
    return float(np.abs(x).max(initial=0.))


def _check(name, error, limit):
    if not np.isfinite(error) or error >= limit:
        raise ValueError(f"AA {name} error {error} must be below {limit}")
    return float(error)


def _weights(heads):
    if not isinstance(heads, Mapping) or set(heads) != set(NAMES):
        raise ValueError("Expected all eight AA arms")
    w, b = [], []
    for name in NAMES:
        coef, bias = heads[name]
        path = _array(coef, (6, 3350, 5), name + " coefficients")
        w.append(path.transpose(1, 0, 2).reshape(3350, 30))
        b.append(_array(bias, (6, 5), name + " bias").ravel())
    return np.column_stack(w), np.concatenate(b)


def _projections(wz, bases):
    """Use whole spans. Rotation or sign changes of an orthonormal basis are immaterial."""
    if not isinstance(bases, Mapping) or set(bases) != set(RANKS):
        raise ValueError("Expected four AA bases")
    cols = np.arange(wz.shape[1]).reshape(len(NAMES), 6, 5)
    by_arm = dict(zip(NAMES, cols, strict=True))
    closed = np.r_[by_arm["AAoff"].ravel(), by_arm["AAmi0"][:, MI]]
    if wz[:, closed].any():
        raise ValueError("Nonzero forbidden Z coefficient")
    free = np.ones(wz.shape[1], dtype=bool)
    free[closed] = False
    projections = []
    error = 0.
    for name, rank in RANKS.items():
        u = _array(bases[name], (408, rank), name + " basis")
        indices = by_arm[name][:, MI]
        if name == "AA":
            indices = np.r_[indices, by_arm["AAall"].ravel()]
        free[indices] = False
        part = wz[:, indices]
        residual = part - u @ (u.T @ part)
        error = max(error, _check("orthogonality", np.linalg.norm(u.T @ u - np.eye(rank)), 1e-7),
                    _check("subspace", np.linalg.norm(residual, axis=0).max(), 1e-7))
        projections.append((indices, u))
    return free, projections, error


def verify(t, f, z, h, y, heads, bases):
    """Check all 240 output columns by two matrix products, without a fit or Gram matrix.

    Original column order is T, F, Z, Irel. For H scaled by s, original weights
    equal s times fitted weights. Hence stationarity reads s H' e + λm w/s = 0
    on the allowed coordinates. For the reduced design Z U, test only
    U' times the original normal-equation residual. Closed directions have no
    stationarity requirement. All inputs must be from one training partition.
    """
    if tuple(GRID) != tuple((a, b) for a in (1, 10, 100) for b in (1, 10)):
        raise ValueError("Changed AA penalty grid")
    if np.ndim(y) != 2 or not len(y):
        raise ValueError("Expected nonempty training targets")
    n = len(y)
    y = _array(y, (n, 5), "targets")
    x = np.column_stack((_array(t, (n, 1895), "T"), _array(f, (n, 408), "F"),
                         _array(z, (n, 408), "Z"), _array(h, (n, 639), "Irel")))
    w, b = _weights(heads)
    free, projections, subspace = _projections(w[Z], bases)
    outputs = np.arange(w.shape[1]) % 5
    lam, mult = np.asarray(GRID)[np.arange(w.shape[1]) // 5 % len(GRID)].T
    base_penalty = lam * np.where(SH[outputs], 10., 1.)
    constant = np.ptp(x, axis=0) == 0
    allowed = np.broadcast_to(~constant[H, None], w[H].shape).copy()
    allowed[351:] &= SH[outputs]
    if w[H][~allowed].any():
        raise ValueError("Nonzero forbidden or constant Irel coefficient")

    center = x.mean(0)
    center[constant] = x[0, constant]
    x -= center
    prior = y.mean(0)[outputs]
    offsets = center @ w + b - prior
    residual = x @ w
    mean = _check("mean", _max_abs((offsets, offsets + residual.mean(0))), 2e-10)
    residual -= y[:, outputs] - prior
    gradient = x.T @ residual
    gradient[:H.start] += w[:H.start] * base_penalty
    # The full gradient in the discarded Z directions need not be small.
    errors = [_max_abs(gradient[:Z.start]), _max_abs(gradient[Z][:, free])]
    for indices, u in projections:
        projected = u.T @ gradient[Z][:, indices]
        errors.append(np.linalg.norm(projected, axis=0).max())

    sd = x[:, H].std(0)
    sd[constant[H]] = 1.
    if not np.isfinite(sd).all() or (sd <= 0.).any():
        raise ValueError("Invalid Irel scale")
    scale = .1 / sd[:, None]
    h_equation = scale * gradient[H] + (lam * mult) * w[H] / scale
    errors.append(_max_abs(h_equation[allowed]))
    return dict(ridge=_check("ridge", np.max(errors), 1e-7), mean=mean, subspace=subspace)
