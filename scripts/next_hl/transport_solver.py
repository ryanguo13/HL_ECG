"""AN grouped ridge. Fit AL once per grid cell and eliminate it with the old columns."""

import numpy as np
from scipy.linalg import cho_solve

from .constraint import GRID
from .direction_solver import H, _array, _center
from .masked_ridge import _factor
from .orientation_solver import FIRST, SH, _extra, _other_outputs


FULL = ("AN", "ANturn", "ANflat", "ANbase")
LAYOUT = {k: np.arange(672) for k in FULL[:3]}
LAYOUT.update(ANbase=np.arange(336), ANq=np.arange(528), ANr=np.r_[:336, 528:672], ANoff=np.arange(0))
NAMES = tuple(LAYOUT)


def validate(blocks, n):
    """All retained AL and deletion coordinates must match before any row slicing."""
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AN design")
    b = {k: _array(blocks[k], (n, len(cols)), k) for k, cols in LAYOUT.items()}
    if (any(not np.array_equal(b[k][:, :336], b["ANbase"]) for k in FULL[:3])
            or not np.array_equal(b["ANq"], b["AN"][:, :528])
            or not np.array_equal(b["ANr"][:, :336], b["ANbase"])
            or not np.array_equal(b["ANr"][:, 336:], b["AN"][:, 528:])):
        raise ValueError("Changed shared AL or AN coordinates")
    return tuple(b[k] for k in FULL)


def _extensions(arm, stats, factor, base, penalty):
    """Solve principal systems for each deletion and refit every retained weight."""
    _, active, gram, rhs, cross = stats
    bridge = cho_solve(factor, cross, check_finite=False)
    schur = gram - cross.T @ bridge
    schur = (schur + schur.T)/2
    right = rhs - cross.T @ base
    compact = active.cumsum()-1
    for key in (("AN", "ANq", "ANr") if arm == "AN" else (arm,)):
        cols = LAYOUT[key][336:]-336
        use = np.flatnonzero(active[cols])
        j = compact[cols[use]]
        if not len(j):
            yield key, use, base, np.empty((0, 2))
            continue
        full = len(j) == len(right)
        part = _factor(schur if full else schur[np.ix_(j, j)], penalty)
        extra = cho_solve(part, right[j], check_finite=False)
        yield key, use, base - (bridge if full else bridge[:, j]) @ extra, extra


def solve(t, f, z, ac, h, y, blocks):
    """Fit six cells on a training subset. Return physical T,F,Z,AC,arm,Irel heads."""
    n = len(y)
    if not n:
        raise ValueError("Empty AN training partition")
    y = _array(y, (n, 5), "targets")
    prior = y.mean(0)
    target = y - prior
    codes = validate(blocks, n)
    # ANoff and ANbase are nested prefixes for STTC/HYP. AC is only used by MI.
    end = H.stop+336
    x = np.column_stack([_array(a, (n, width), name) for a, width, name in
                         ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"),
                          (codes[3], 336, "AL"), (ac, 960, "AC"))])
    mean, active = _center(x)
    scale = np.ones(len(mean))
    scale[H] = np.divide(.1, x[:, H].std(0), out=np.zeros(639), where=active[H])
    x[:, H] *= scale[H]
    if not active.all():
        x = x[:, active]
    gram, rhs = x.T @ x, x.T @ target
    shared = np.flatnonzero(active[:end])
    off, count = int(active[:H.stop].sum()), len(shared)
    stats = {k: _extra(x[:, :count], target[:, SH], a[:, 336:])
             for k, a in zip(FULL[:3], codes[:3], strict=True)}
    del x
    # Reuse the existing T,F,Z,Irel,AC systems for the three closed outputs.
    old = np.r_[:H.stop, end:len(mean)]
    keep = np.r_[:off, count:len(gram)]
    old_active = active[old]
    other = (gram[np.ix_(keep, keep)], rhs[keep], old_active, old_active.cumsum()-1, scale[old])
    weights = {k: np.zeros((len(GRID), len(old)+len(cols), 5)) for k, cols in LAYOUT.items()}
    positions = {k: np.r_[:H.start, FIRST+len(cols):FIRST+len(cols)+639, H.start:FIRST]
                 for k, cols in LAYOUT.items()}
    visible = {k: np.r_[positions[k][:H.stop], FIRST:FIRST+336][shared] for k in NAMES}
    for g, (lam, mult) in enumerate(GRID):
        common = _other_outputs(*other, lam, mult)
        for k, w in weights.items():
            w[g, positions[k]] = common
        penalty = np.where((shared >= H.start) & (shared < H.stop), lam*mult, 10*lam)
        factor = _factor(gram[:count, :count], penalty)
        base = cho_solve(factor, rhs[:count, SH], check_finite=False)
        weights["ANbase"][g][np.ix_(visible["ANbase"], SH)] = scale[shared, None]*base
        # The leading triangular factor is exactly the factor of the smaller
        # penalized system. Solve it anew, without conditioning on AL weights.
        trimmed = factor[0][:off, :off], factor[1]
        reduced = cho_solve(trimmed, rhs[:off, SH], check_finite=False)
        weights["ANoff"][g][np.ix_(visible["ANoff"][:off], SH)] = scale[shared[:off], None]*reduced
        for arm, moments in stats.items():
            for k, use, prefix, extra in _extensions(arm, moments, factor, base, 10*lam):
                w = weights[k][g]
                w[np.ix_(visible[k], SH)] = scale[shared, None]*prefix
                w[np.ix_(FIRST+336+use, SH)] = extra
        del trimmed, factor
    heads = {}
    for k, w in weights.items():
        extra_mean = np.r_[mean[H.stop:end], stats[k if k in stats else "AN"][0]][LAYOUT[k]]
        center = np.r_[mean[:H.start], mean[end:], extra_mean, mean[H]]
        bias = prior - center @ w
        if not np.isfinite(w).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite AN solution")
        heads[k] = w, bias
    return heads
