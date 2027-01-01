"""Replay all AB normal equations directly on raw training rows, without a Gram solve."""

import numpy as np

from .constraint import GRID
from .subspace_check import MI, SH, Z, H, _array, _check, _max_abs


WIDTHS = dict(AB=408, ABalt=408, ABabs=408, ABmean=408, ABpool=408, ABq=24, ABs=384, ABoff=0)


def verify(t, f, z, h, y, blocks, heads):
    if (set(blocks) != set(WIDTHS) or set(heads) != set(WIDTHS)
            or list(GRID) != [(a, b) for a in (1, 10, 100) for b in (1, 10)]):
        raise ValueError("Incomplete AB replay")
    n = len(y)
    if not n:
        raise ValueError("Missing training rows")
    x = np.column_stack((_array(t, (n, 1895), "T"), _array(f, (n, 408), "F"),
                         _array(z, (n, 408), "Z"), _array(h, (n, 639), "Irel")))
    y = _array(y, (n, 5), "targets")
    center = x.mean(0)
    fixed = np.ptp(x, axis=0) == 0
    center[fixed] = x[0, fixed]
    x -= center
    cols = np.arange(len(WIDTHS)*30)
    output = cols % 5
    lam, mult = np.asarray(GRID)[cols // 5 % 6].T
    w = np.empty((3350, len(cols)))
    offsets = np.empty(len(cols))
    additions = {}
    for name, js in zip(WIDTHS, cols.reshape(-1, 30), strict=True):
        width = WIDTHS[name]
        coef, bias = heads[name]
        raw = _array(coef, (6, 3350+width, 5), name + " weights")
        offsets[js] = _array(bias, (6, 5), name + " bias").ravel()
        common = np.concatenate((raw[:, :2711], raw[:, -639:]), axis=1)
        w[:, js] = np.hstack(common)
        d = _array(blocks[name], (n, width), name + " columns")
        new = raw[:, 2711:2711+width]
        if new[:, :, [0, 2, 3, 4]].any():
            raise ValueError("Nonzero forbidden direction coefficient")
        if width:
            additions[name] = (js[MI::5], d, new[:, :, MI].T)
    if w[Z][:, output == MI].any() or w[3062:][:, ~SH[output]].any() or w[fixed].any():
        raise ValueError("Nonzero forbidden or constant AB coefficient")

    prior = y.mean(0)[output]
    offsets += center @ w - prior
    scores = x @ w
    for js, d, added in additions.values():
        offsets[js] += d.mean(0) @ added
        scores[:, js] += (d - d.mean(0)) @ added
    mean = _check("AB mean", _max_abs((offsets, offsets + scores.mean(0))), 2e-10)
    residual = scores - (y[:, output] - prior)
    gradient = x.T @ residual
    gradient[:2711] += w[:2711] * (lam * np.where(SH[output], 10., 1.))
    gradient[Z, output == MI] = 0.
    errors = [_max_abs(gradient[:2711])]
    for js, d, added in additions.values():
        normal = (d - d.mean(0)).T @ residual[:, js] + lam[js] * added
        errors.append(_max_abs(normal))
    # Original H coefficient = scale times the coefficient of the scaled column.
    sd = x[:, H].std(0)
    scale = .1 / np.where(fixed[H], 1., sd)[:, None]
    check = scale * gradient[H] + (lam * mult) * w[H] / scale
    check[351:, ~SH[output]] = 0.
    errors.append(_max_abs(check))
    return dict(mean=mean, ridge=_check("AB normal equation", np.max(errors), 1e-7))
