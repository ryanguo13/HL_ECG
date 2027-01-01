"""Partition-local old-column projections of existing AJ observations. No label fit."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import nested, observe, steady_fit as fit
from .ag_margins import ATOL, CELL


OLD = ("T", "F", "Z", "H", "r", "qr")
EDGES = (0, 1895, 2303, 2711, 3062, 3206, 3350)
SLICES = tuple(map(slice, EDGES[:-1], EDGES[1:]))
NEW = ("Q_W", "Q_p", "R_W", "R_p")
SIDES = (slice(0, 192), slice(192, 336))
LEVELS = ("AJ", "AJflat", "AJturn")
COORDS = {k: (slice(336+j*24, 348+j*24), slice(348+j*24, 360+j*24))
          for j, k in enumerate(LEVELS)}
TARGETS = (2, 4)
PENALTY = 100.  # STTC/HYP at (10,10): 10*lambda on T/F/Z and lambda*m on scaled Irel.


def _max(a):
    x = float(np.max(abs(a)))
    if not np.isfinite(x):
        raise ValueError("Nonfinite AJ audit")
    return x


def _dc(x):
    """Isometry for the time-constant subspace, separately for each lead."""
    a = x.reshape(len(x), -1, 12)
    return a.sum(1)/np.sqrt(a.shape[1])


def pack(blocks, support):
    """Keep W intact, compress only the already-scaled, phase-constant differences."""
    w = blocks["AJsame"]
    if w.shape != (len(support), 336) or support.dtype != bool or w[~support].any():
        raise ValueError("Bad AJ support or W layout")
    packed, checks = [w], {}
    for name in LEVELS:
        x = blocks[name]
        if x.shape != w.shape or x[~support].any():
            raise ValueError("Bad AJ support or level layout")
        for key, sl in zip(("Q", "R"), SIDES, strict=True):
            v = w[:, sl]
            p = x[:, sl]-v
            a = p.reshape(len(x), -1, 12)
            level = _dc(p)
            dc = _dc(v)
            constant_error = _max(a-level[:, None]/np.sqrt(a.shape[1]))
            ew, ep, cross = ((v*v).sum(1), (level*level).sum(1), 2*(dc*level).sum(1))
            energy_error = _max((x[:, sl]**2).sum(1)-ew-ep-cross)
            if (max(constant_error, energy_error) >= ATOL or max(ew.max(), ep.max()) > .5+ATOL):
                raise ValueError("AJ level is not a separately scaled constant offset")
            checks[name+"_"+key] = dict(constant_error=constant_error, energy_error=energy_error,
                                         w_energy=float(ew.sum()), level_energy=float(ep.sum()),
                                         w_dc_energy=float((dc*dc).sum()), cross=float(cross.sum()),
                                         absolute_cross=float(abs(cross).sum()))
            packed.append(level)
    return np.column_stack(packed), checks


def _project(x, v, train):
    """The only right-hand sides are AJ observations. Both arguments are training-centered."""
    xt, vt = x[train], v[train]
    gram, rhs = xt.T @ xt, xt.T @ vt
    del xt, vt
    gram.flat[::len(gram)+1] += PENALTY
    b = cho_solve(cho_factor(gram, lower=True), rhs)
    error = _max(gram @ b-rhs)
    if not error < 1e-7:
        raise ValueError("Unverified AJ observation projection")
    return b, x @ b, rhs, error


def _energy(a, fitted, train, valid, rhs, b):
    """Ridge contraction and reconstruction against the training mean, not test-fitted R²."""
    size = float(np.sum(a[train]**2))
    if size <= 0:
        raise ValueError("Constant AJ projection target")
    by = np.array([(rhs[s]*b[s]).sum()/size for s in SLICES])
    shared = float(by.sum())
    residual = a-fitted
    ratio = float(np.sum(residual[train]**2)/size)
    norm = PENALTY*float(np.sum(b*b))/size
    if not -ATOL <= shared <= 1+ATOL or not abs(1-shared-ratio-norm) < ATOL:
        raise ValueError("AJ ridge energy identity failed")
    held_size = float(np.sum(a[valid]**2))
    return dict(train_ss=size, shared=shared, old=by.tolist(), penalty=norm,
                train_gain=1-ratio, held_ss=held_size,
                held_gain=1-float(np.sum(residual[valid]**2))/held_size if held_size else None)


def _geometry(v, pred, train, valid, rhs, b):
    out = {}
    for j, tag in enumerate(("Q", "R")):
        for name, sl in (("W", SIDES[j]), *((k, COORDS[k][j]) for k in LEVELS)):
            a, p, c, d = (x[:, sl] for x in (v, pred, rhs, b))
            out[name+"_"+tag] = _energy(a, p, train, valid, c, d)
            if name == "W":
                out["W_dc_"+tag] = _energy(_dc(a), _dc(p), train, valid, _dc(c), _dc(d))
    return out


def _slopes(name, w):
    cols = fit.solver.LAYOUT["AJoff" if name == "AC" else name]
    if w.shape != (4310+len(cols), 2) or w[2711:3671].any() or not np.isfinite(w).all():
        raise ValueError("Bad AJ head or open MI-only block")
    slopes = np.zeros((336, 2))
    slopes[cols] = w[3671:-639]
    return np.vstack((w[:2711], w[-639:])), slopes


def contributions(a, slopes, name):
    """Use the same four terms for packed observations, projections and their coefficients."""
    out = np.zeros((len(a), 2, 4))
    level = "AJ" if name in ("AJq", "AJr") else name
    for k, s in enumerate(SIDES):
        out[:, :, 2*k] = a[:, s] @ slopes[s]
        if level in COORDS:
            out[:, :, 2*k+1] = a[:, COORDS[level][k]] @ _dc(slopes[s].T).T
    return out


def _coordinates(t, f, z, h, train):
    x = np.column_stack((t, f, z, h))
    xt = x[train]
    mean = xt.mean(0)
    fixed = np.ptp(xt, axis=0) == 0
    mean[fixed] = xt[0, fixed]
    scale = np.ones(x.shape[1])
    scale[-639:] = np.divide(.1, xt[:, -639:].std(0), out=np.zeros(639), where=~fixed[-639:])
    scale[fixed] = 0.
    x -= mean
    x *= scale
    return x, scale


def _score_sharing(train, valid, added, projected):
    """Projection of each score term and of the full change from the same-phase head."""
    stats = {}
    for name in (*LEVELS, "AJsame"):
        a, p = added[name], projected[name]
        totals = [a.sum(2), a[:, :, ::2].sum(2)]
        fitted = [p.sum(2), p[:, :, ::2].sum(2)]
        if name != "AJsame":
            totals.extend([a[:, :, 1::2].sum(2), (a-added["AJsame"]).sum(2)])
            fitted.extend([p[:, :, 1::2].sum(2), (p-projected["AJsame"]).sum(2)])
        stats[name] = {}
        for key, u, v in zip(("full", "W", "p", "change")[:len(totals)], totals, fitted, strict=True):
            den = np.sum(u[train]**2, axis=0)
            shared = np.sum(u[train]*v[train], axis=0)/den
            if not np.all((shared > -ATOL) & (shared < 1+ATOL)):
                raise ValueError("Bad AJ score contraction")
            stats[name][key] = dict(shared=shared.tolist(),
                                   held_rms=np.sqrt((u[valid]**2).mean(0)).tolist(),
                                   held_residual_rms=np.sqrt(((u[valid]-v[valid])**2).mean(0)).tolist())
    return stats


def partition(held, y, fold, h, blocks, support, packed):
    """Read saved heads and verify old coefficient substitution, including the intercept."""
    train = observe.training_indices(fold, held)
    valid = np.isin(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(train, y, fold, t, f, z, h, np.asarray(fit.GRID))
    _, ac, prior, stamp = fit._reference(held, fold, old, missing)
    del _
    heads, saved = fit._load(held, fit._signature(stamp, blocks, missing, ~support))
    heads["AC"] = ac
    for i in held:
        saved[i]["AC"] = prior[i]
    x, scale = _coordinates(t, f, z, h, train)
    del t, f, z
    v = packed-packed[train].mean(0)
    bridge, pred, rhs, normal = _project(x, v, train)
    geometry = _geometry(v, pred, train, valid, rhs, bridge)
    j = fit.GRID.index(CELL)
    off, _ = _slopes("AJoff", heads["AJoff"][0][j][:, TARGETS])
    mean = y[train][:, TARGETS].mean(0)
    parts, added, projected, slopes, raw = {}, {}, {}, {}, {}
    errors = dict(coefficient=0., projected=0., held=0., centered=0., input=0.)
    for name, (coef, bias) in heads.items():
        w = coef[j][:, TARGETS]
        common, slopes[name] = _slopes(name, w)
        if common[scale == 0].any():
            raise ValueError("Inactive AJ coordinate is nonzero")
        beta = np.divide(common, scale[:, None], out=np.zeros_like(common), where=scale[:, None] > 0)
        old = np.stack([x[:, s] @ beta[s] for s in SLICES], axis=2)
        added[name] = contributions(v, slopes[name], name)
        projected[name] = contributions(pred, slopes[name], name)
        expected = contributions(bridge, slopes[name], name).sum(2)*scale[:, None]
        # In original units, old-only slopes minus joint old slopes must equal the projection.
        errors["coefficient"] = max(errors["coefficient"], _max(off-common-expected))
        a = blocks.get(name, blocks["AJoff"]) @ w[3671:-639]
        errors["input"] = max(errors["input"], _max(a-a[train].mean(0)-added[name].sum(2)))
        full = np.concatenate((old, added[name]), axis=2)
        rebuilt = full.sum(2)+mean
        parts[name] = full[valid]
        errors["centered"] = max(errors["centered"], _max(rebuilt[train].mean(0)-mean))
        for i in held:
            actual = saved[i][name][j][:, TARGETS]
            errors["held"] = max(errors["held"], _max(rebuilt[fold == i]-actual))
            if len(held) == 1:
                raw[name] = actual
                with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as data:
                    for k, value in dict(best=j, coef=coef[j], bias=bias[j]).items():
                        np.testing.assert_array_equal(data[k], value)
    for name, a in parts.items():
        diff = parts["AJoff"][:, :, :6]-a[:, :, :6]
        errors["projected"] = max(errors["projected"], _max(diff.sum(2)-projected[name][valid].sum(2)))
    if not all(e < ATOL for e in errors.values()):
        raise ValueError(f"AJ saved scores or substitution failed {errors}")
    summary = dict(held=list(held), n_train=len(train), n_held=int(valid.sum()), normal=normal,
                   errors=errors, geometry=geometry, scores=_score_sharing(train, valid, added, projected))
    return summary, raw, parts, {k: a[valid] for k, a in projected.items()}, slopes, v[valid]
