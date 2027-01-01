"""Compare existing STTC/HYP heads at equal effective penalties. Grouped fit only."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import conditional, constraint, nested, observe, repolarization
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS

MODELS = ("Knone", "Kpruned", "Iamp100", "K", "AC")
TARGETS = [2, 4]


def paired(truth, scores):
    """Each threshold contributes half a pair, preserving the joint tie convention."""
    pos, neg = scores[:, truth], scores[:, ~truth]
    n = pos.shape[1] * neg.shape[1]
    if not n:
        raise ValueError("Empty polarity group")
    hist = np.zeros(32, dtype=np.int64)
    for op in (np.less, np.less_equal):
        code = np.zeros((pos.shape[1], neg.shape[1]), dtype=np.uint8)
        for a, b in zip(pos, neg, strict=True):
            code <<= 1
            code += op(a[:, None], b)
        hist += np.bincount(code.ravel(), minlength=32)
    return dict(positive=pos.shape[1], negative=neg.shape[1],
                half_pairs={format(k, '05b'): int(hist[k]) for k in np.flatnonzero(hist)})


def summary(rows):
    def net(row, a, b):
        return sum((int(bits[a])-int(bits[b]))*count for bits, count in row["half_pairs"].items())/2

    results = {}
    for a, b in ((0, 1), (1, 2), (1, 3), (2, 3), (3, 4)):
        gains = [net(r, a, b) for r in rows]
        delta = np.mean([v / (r["positive"]*r["negative"]) for r, v in zip(rows, gains, strict=True)])
        results[MODELS[a] + "_to_" + MODELS[b]] = dict(net=gains, mean_gain=float(delta))
    return results


def fixed_amplitude(x, y, train, valid, outer):
    """Read only. Check the unselected cell too, directly in the training normal equations."""
    j = nested.options("Iamp").index((100., 1.))
    with np.load(nested.GRID / "Iamp" / f"{outer}.npz", allow_pickle=False) as f:
        w, b = f["coef"][j][:, TARGETS], f["bias"][j, TARGETS]
        saved = f[f"v{outer}"][j][:, TARGETS]
    scores = x @ w + b
    err = np.abs(scores[valid]-saved).max()
    residual = scores[train]-y[train][:, TARGETS]
    matrix = x[train]
    scale = np.ones(len(w))
    sd = matrix[:, 1895:].std(axis=0)
    scale[1895:] = np.divide(.1, sd, out=np.zeros_like(sd), where=sd > 0)
    coef = np.divide(w, scale[:, None], out=np.zeros_like(w), where=scale[:, None] > 0)
    equation = ((matrix-matrix.mean(0)).T @ residual)*scale[:, None]+100*coef
    ridge = np.abs(equation).max()
    if (not err < 2e-10 or not ridge < 1e-7 or not np.abs(residual.mean(0)).max() < 2e-10
            or w[scale == 0].any()):
        raise ValueError("Iamp grid does not match training partition")
    return saved, float(ridge), float(err)


def audit():
    data = constraint.published()["folds"]
    data.update(_read("grouped_constraint_pruned")["folds"])
    data["AC"] = conditional.locked()["AC"]
    y, fold = observe.index()
    nested.verify_inputs()
    amplitude = repolarization.additions()["Iamp"]
    names = ("Knone", "Kpruned", "K", "AC")
    groups, checks = {}, []
    for i in FOLDS:
        valid = fold == i
        t = y[valid].astype(bool)
        old, _ = _load(names, i, t.shape, data)
        old = old[:, :, TARGETS]
        error = 0.
        for a, name in enumerate(("Hloop", "Iwave", "Irel")):
            j = nested.options(name).index((100., 1.))
            if data[names[a]][i]["chosen"] != [10, 10]:
                raise ValueError("Unmatched K penalties")
            with np.load(nested.GRID / name / f"{i}.npz", allow_pickle=False) as f:
                error = max(error, float(np.abs(f[f"v{i}"][j][:, TARGETS]-old[a]).max()))
        if not error < 2e-10:
            raise ValueError("Different effective penalties")
        x = np.column_stack((nested.t_matrix((i,), fold), amplitude))
        amp, ridge, raw = fixed_amplitude(x, y, observe.training_indices(fold, (i,)), valid, i)
        del x
        checks.append(dict(outer=i, matched=error, amplitude_ridge=ridge, amplitude_scores=raw))
        s = np.stack([old[0], old[1], amp, old[2], old[3]])
        everyone = np.ones(len(t), bool)
        for label, j, mask in (("STTC", 0, everyone), ("STTC_MI", 0, t[:, 1]),
                               ("STTC_no_MI", 0, ~t[:, 1]), ("STTC_HYP", 0, t[:, 4]),
                               ("HYP", 1, everyone), ("HYP_no_STTC", 1, ~t[:, 2]),
                               ("HYP_CD", 1, t[:, 3])):
            groups.setdefault(label, []).append(paired(t[mask, TARGETS[j]], s[:, mask, j]))
    return dict(models=MODELS, controls=checks, groups=groups,
                effects={k: summary(rows) for k, rows in groups.items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
        publish("ad_polarity", result)
        for group, effects in result["effects"].items():
            print(group, [(sum(x["net"]), round(1e6*x["mean_gain"], 1)) for x in effects.values()])
