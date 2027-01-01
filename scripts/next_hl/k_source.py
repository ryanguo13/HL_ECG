"""Localize J to K changes to paired F3 source and bounded terms. No fitting."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import constraint as c, nested, observe
from .c_cube import publish
from .split import FOLDS


def paired(x, odd, change):
    """Distinguish opposition on each coordinate from opposition of block sums."""
    if (x.ndim != 2 or odd.shape != x.shape or change.shape != (2, x.shape[1])
            or not np.isfinite(change).all() or not np.isfinite(x).all()
            or not np.allclose(odd, np.tanh(x), rtol=0, atol=2e-15)):
        raise ValueError("Bad source pairing")
    a, b = x - x.mean(0), odd - odd.mean(0)
    scale = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    active = (np.ptp(x, axis=0) > 0) & (np.ptp(odd, axis=0) > 0)
    rho = np.divide((a * b).sum(0), scale, out=np.zeros_like(scale), where=active)
    return dict(varying=int(active.sum()), median_rho=float(np.median(rho)),
                rho_at_least_095=int((rho >= .95).sum()),
                opposite=int((change[0] * change[1] < 0).sum()))


def _changes(terms, raw, selected):
    if not np.allclose(terms.sum(1), raw, rtol=0, atol=2e-10):
        raise ValueError("Score decomposition differs")
    a = terms[selected]
    return dict(n=len(a), raw_sum=float(raw[selected].sum()), **dict(zip(
        ("parent", "odd", "even", "other_base", "fisher", "added"), a.sum(0).tolist(), strict=True)))


def audit():
    z = c.audited_inputs(False)
    c.published()
    y, group = observe.index()
    with observe.package() as mod:
        parent = mod.inference._T_COLUMNS
    odd = np.arange(1351, 1623)
    blocks = (parent, odd, odd + 272, np.setdiff1d(np.arange(583), parent),
              np.arange(583, 1351), np.arange(1895, 2534))
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), np.arange(2534))
    rows = []
    for i in FOLDS:
        x = nested.t_matrix((i,), group)
        valid = group == i
        truth = y[valid].astype(bool)
        with (np.load(nested.OOF / "J" / f"{i}.npz", allow_pickle=False) as old,
              np.load(nested.OOF / "K" / f"{i}.npz", allow_pickle=False) as new):
            if any(c.GRID[int(a["best"])] != (10., 10.) for a in (old, new)):
                raise ValueError("Changed grid choice")
            d = new["coef"] - old["coef"]
            train = x[~valid]
            a = np.column_stack((x[valid] - train.mean(0), z[valid] - z[~valid].mean(0)))
            row = dict(fold=i)
            for j, name in ((2, "STTC"), (4, "HYP")):
                row[name] = paired(train[:, parent], train[:, odd], np.stack((d[parent, j], d[odd, j])))
            delta = new["scores"][:, 4] - old["scores"][:, 4]
            terms = np.column_stack([a[:, ids] @ d[ids, 4] for ids in blocks])
            pos = truth[:, 4] & ~truth[:, 2]
            before, after = (m["prob"][:, 4] > .5 for m in (old, new))
            row["new_fn"] = _changes(terms, delta, pos & before & ~after)
            row["recovered"] = _changes(terms, delta, pos & ~before & after)
            rows.append(row)
    totals = {}
    for key in ("new_fn", "recovered"):
        target = {k: sum(r[key][k] for r in rows) for k in rows[0][key]}
        count = target.pop("n")
        totals[key] = dict(n=count, mean={k: v / count if count else None for k, v in target.items()})
    return dict(folds=rows, hyp_without_sttc=totals,
                definitions="Training-fold Pearson across records, median across the 272 source/odd pairs. "
                "Opposite counts strict sign disagreements between K minus J coefficient changes. "
                "New FN and recovered use held-out HYP positives without STTC and strict p > 0.5. "
                "Contributions are raw K minus J using each training mean, summed before pooling.")


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
        publish("k_source", result)
        print(result["hyp_without_sttc"])
