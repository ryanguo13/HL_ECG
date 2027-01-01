"""Account for AC → AD MI margins on the same grouped-fit holdout pairs."""

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_ad.features import _ad_moments
from . import conditional, conditional_cases as codec, conditional_fit as fit, nested, observe, p_shards
from .ab_margins import _orders
from .ac_origin import PAIRS
from .c_cube import publish
from .order_ledger import _read
from .split import FOLDS
from .subspace_check import H, MI, Z


ARMS = ("AC", "AD", "ADmean", "ADcov")
GROUPS = ("MI", "MI_only", codec.HYP_NEG, "MI_norm")
ORDER = ("old", "D", "root", "norm", "coef")
GAPS = ("AC", "old", "D", "C", "U", "V", "AD", "root", "norm", "coef",
        "low", "opposed", "ADmean", "ADcov")
ATOL = 2e-10
GRID = (10., 10.)
SQRT2 = np.sqrt(2.)


def _replay(i, y, fold, h):
    """Bind both old grids to their original training rows, then replay actual raw scores."""
    held = (i,)
    ids = observe.training_indices(fold, held)
    valid = np.flatnonzero(fold == i)
    t, f, z, missing = fit.aa._features(held, fold)
    old = fit._digest(ids, y, fold, t, f, z, h, np.asarray(fit.GRID))
    ac, refs, prior = fit._reference(held, fold, old, missing)
    blocks = fit.design.load(held, fold)
    heads, saved = fit._load(held, fit._signature(old, blocks, missing))
    np.testing.assert_allclose(blocks["AD"][:, :384], ac[:, :384], rtol=0, atol=ATOL)
    blocks["AC"], heads["AC"], saved[i]["AC"] = ac, refs["AC"], prior[i]["AC"]
    g = fit.GRID.index(GRID)
    scores, weights, parts = {}, {}, {}
    errors = dict(scores=0., training_mean=0.)
    for name in ARMS:
        w, bias = heads[name][0][g, :, MI], heads[name][1][g, MI]
        if w[Z].any() or w[-288:].any():
            raise ValueError("Nonzero prohibited MI coefficients")
        with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as oof:
            np.testing.assert_array_equal(oof["scores"], saved[i][name][g])
            np.testing.assert_array_equal(oof["coef"][:, MI], w)
            np.testing.assert_array_equal(oof["bias"][MI], bias)
        scores[name] = saved[i][name][g, :, MI]
        weights[name] = w[H.start+384:-639]
        x = blocks[name]
        old_score = t @ w[:1895] + f @ w[1895:Z.start] + h @ w[-639:] + bias
        diagonal = x[:, :384] @ w[H.start:H.start+384]
        cross = [x[:, j:j+576] @ w[H.start+j:H.start+j+576] for j in range(384, x.shape[1], 576)]
        raw = old_score + diagonal + sum(cross)
        parts[name] = np.column_stack((old_score, diagonal, *cross))[valid]
        errors["scores"] = max(errors["scores"], float(abs(raw[valid] - scores[name]).max()))
        errors["training_mean"] = max(errors["training_mean"], float(abs(raw[ids].mean() - y[ids, MI].mean())))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) >= ATOL:
        raise ValueError("AD outer head mismatch")
    terms = np.column_stack((parts["AD"][:, :2] - parts["AC"][:, :2],
                             parts["AC"][:, 2], parts["AD"][:, 2:]))
    codes = np.column_stack((ac[valid, 384:], blocks["AD"][valid, 384:]))
    coef = np.r_[weights["AC"], weights["AD"]].reshape(3, 24, 24)
    return np.column_stack(list(scores.values())), terms, codes, coef, missing[valid], errors


def _account(l, w, mass, prior, coef):
    """No new head. Start at the AC coefficient duplicated with equal penalty.

    Split only the signed roots first, holding the original total norm. Next,
    apply AD's separate norms and equal energies. Last, use AD's fitted weights.
    """
    if (l.shape != (24, 24) or w.shape != l.shape or coef.shape != (3, 24, 24)
            or mass.shape != (24,) or prior.shape != (24,) or np.any(prior <= 0)
            or np.any(mass < 0) or not all(np.isfinite(a).all() for a in (l, w, mass, prior, coef))):
        raise ValueError("Invalid AD moments, support or coefficients")
    x = np.stack((l+w, l, w)) / np.sqrt(prior[:, None])
    root = x / np.sqrt(abs(x) + 1/980)
    norms = np.maximum(np.linalg.norm(root, axis=(1, 2)), 1e-12)
    c, u, v = code = root / (norms * [SQRT2, 2., 2.])[:, None, None]
    beta, bu, bv = coef
    split_root = (root[1]+root[2]) / (SQRT2 * norms[0])
    root_delta = beta * (split_root-c)
    norm_delta = beta * ((u+v)/SQRT2 - split_root)
    coef_delta = (bu-beta/SQRT2)*u + (bv-beta/SQRT2)*v
    delta = bu*u + bv*v - beta*c
    low = mass < 1.
    opposed = ((l < 0) & (w > 0)) | ((l > 0) & (w < 0))
    terms = np.array([root_delta.sum(), norm_delta.sum(), coef_delta.sum(),
                      delta[low].sum(), delta[opposed].sum()])
    stats = np.array([abs(delta[low]).sum(), abs(delta).sum(), abs(l+w).sum(),
                      abs(l).sum()+abs(w).sum(), abs(delta[opposed]).sum()])
    return code.ravel(), terms, stats


def _signals(inf, raw, dictionary, strips, missing, codes, coef, parts):
    """Recompute only the registered quantities from each waveform and its fold dictionary."""
    prior, mu, var = (dictionary[k] for k in ("gmm_priors", "gmm_means", "gmm_vars"))
    if not np.array_equal(missing, (strips.ticks < 200) | (strips.ticks == 980)) or codes[missing].any():
        raise ValueError("Different AD support or nonzero fallback")
    out, stats = np.zeros((2, len(codes), 5))
    raw_error = code_error = 0.
    for j in np.flatnonzero(~missing):
        ticks = np.flatnonzero(strips.mask[j]).reshape(-1, 40)[:, :16].ravel()
        desc = inf.sample_descriptors(raw[strips.ids[j]], inf.CENTERS[ticks])
        z = inf.whiten(desc, dictionary["pca_mean"], dictionary["pca_whitening"])
        q = inf.posterior(z, prior, mu, var)
        residual = (z[:, None] - mu) / np.sqrt(var)
        _, (l, w, _, _) = _ad_moments(residual, q)
        r = (residual * np.sqrt(q)[..., None]).transpose(1, 0, 2)
        direct = (r.transpose(0, 2, 1) @ r)[:, PAIRS[0], PAIRS[1]] / len(q)
        code, out[j], stats[j] = _account(l, w, q.sum(0), prior, coef)
        raw_error = max(raw_error, float(abs(l+w-direct).max()))
        code_error = max(code_error, float(abs(code-codes[j]).max()))
    change = parts[:, 3] + parts[:, 4] - parts[:, 2]
    score_error = float(abs(change - out[:, :3].sum(1)).max())
    if not max(raw_error, code_error, score_error) < ATOL:
        raise ValueError("AC to AD decomposition failed")
    return out, stats, dict(moments=raw_error, code=code_error, cross=score_error)


def _layers(scores, truth):
    """Select AD flips, then align each deletion to AD on that exact half-layer."""
    if (truth.dtype != bool or truth.ndim != 1 or scores.shape != (len(truth), 4)
            or not 0 < truth.sum() < len(truth) or not np.isfinite(scores).all()):
        raise ValueError("Invalid MI pair inputs")
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    before, after = (scores[p, None, j] - scores[n, j] for j in (0, 1))
    row, col = np.nonzero(np.sign(before) != np.sign(after))
    left, right = p[row], n[col]
    gap = scores[left] - scores[right]
    wrong = np.stack((gap < 0, gap <= 0))
    flip = wrong[:, :, 0] != wrong[:, :, 1]
    both = flip & (wrong[:, :, 2] == wrong[:, :, 1]) & (wrong[:, :, 3] == wrong[:, :, 1])
    for loss in (False, True):
        direction = wrong[:, :, 1] == loss
        layer, j = np.nonzero(both & direction)
        yield int((flip & direction).sum())/2, left[j], right[j], layer


def _selected(gaps, stats, left, right, layer):
    """Compute support and cancellation on the very same selected endpoints."""
    if not len(left):
        return dict(n=0)
    gap = gaps[left] - gaps[right]
    ac, old, d, c, u, v, ad, root, norm, coef = gap[:, :10].T
    dx = u+v-c
    np.testing.assert_allclose(ac+old+d+dx, ad, rtol=0, atol=ATOL)
    np.testing.assert_allclose(root+norm+coef, dx, rtol=0, atol=ATOL)
    low, total, raw, separate, opposed = (stats[left]+stats[right]).sum(0)
    x_only = ac+dx

    def wrong(x):
        return (x < 0) | ((x == 0) & (layer == 1))

    uv = abs(u).sum()+abs(v).sum()
    return dict(n=len(left)/2, pos=len(np.unique(left)), neg=len(np.unique(right)),
                gaps=gap.mean(0).round(10).tolist(),
                cross_flips=int((wrong(x_only) == wrong(ad)).sum())/2,
                opposite_uv=float(np.mean(u*v < 0)),
                cancel_uv=float(1-abs(u+v).sum()/uv) if uv else None,
                cancel_raw=float(1-raw/separate) if separate else None,
                low_share=float(low/total) if total else None,
                opposed_share=float(opposed/total) if total else None)


def _panel(truth, scores, parts, extra, stats, expected):
    ac, ad, mean, cov = scores.T
    gaps = np.column_stack((ac, parts, ad, extra, mean, cov))
    paths = np.column_stack((parts[:, :2], extra[:, :3]))
    pairs = int(truth.sum() * (~truth).sum())
    if not pairs or pairs != expected["pairs"]:
        raise ValueError("Changed MI pair denominator")
    order = _orders(truth, ac, ad, paths) * pairs
    rows = {}
    for side, (count, left, right, layer) in zip(("fixed", "introduced"), _layers(scores, truth), strict=True):
        end = int(side == "introduced")
        want = sum(v[end] for bits, v in expected["cells2"].items() if bits.startswith("11"))/2
        if want != len(left)/2 or count != sum(v[end] for v in expected["cells2"].values())/2:
            raise ValueError("Different joint deletion flips")
        rows[side] = _selected(gaps, stats, left, right, layer)
    return dict(pairs=pairs, order=order.round(7).tolist(), **rows)


def audit():
    locks = conditional.locked()
    if any(tuple(row["chosen"]) != GRID for name in ARMS for row in locks[name]):
        raise ValueError("Unexpected grid")
    public = _read("conditional_overlap")
    if public["order"][:2] != list(ARMS[2:]):
        raise ValueError("Unexpected deletion order")
    y, fold, h = fit._inputs()
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    checks, groups = [], {key: [] for key in GROUPS}
    for i in FOLDS:
        scores, parts, codes, coef, missing, errors = _replay(i, y, fold, h)
        strips = p_shards.read((i,), fold, outer_only=True)
        np.testing.assert_array_equal(strips.ids, np.flatnonzero(fold == i))
        with observe.package() as pkg:
            extra, stats, err = _signals(pkg.inference, raw, dictionaries[str(i)], strips,
                                         missing, codes, coef, parts)
        labels = y[strips.ids].astype(bool)
        masks = codec._masks(labels)
        for key in GROUPS:
            keep = masks[key][1]
            expected = public["groups"][key]["folds"][i]
            groups[key].append(_panel(labels[keep, MI], scores[keep], parts[keep], extra[keep],
                                      stats[keep], expected))
        checks.append(dict(outer=i, n=len(scores), missing=int(missing.sum()), errors=errors | err))
        print("AD margins", checks[-1], flush=True)
    return dict(split="fit", n=len(y), arms=list(ARMS), grid=list(GRID), order=list(ORDER),
                gaps=list(GAPS), checks=checks, groups=groups)


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ad_margins", audit())
