"""Matched negative controls for the AB/ABmean ranking disagreements in grouped fit."""

from itertools import product

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from . import direction, direction_design, direction_fit, observe, subspace_fit
from .aa_endpoints import NEAR, NEG, POS, _labels
from .aa_matched import _bins
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .fisher_neighbors import _minimum, _scaled
from .order_ledger import _read
from .split import FOLDS


ARMS = ("AB", "ABmean", "ABs", "ABpool")
STATES = ("both_correct", "AB_only", "ABmean_only", "both_wrong")
VIEWS = ("old", "AB_Q", "AB_S", "ABmean_S", "ABpool_S")
CELLS = tuple(p + "/" + n for p, n in product(POS, NEG))
GROUPS = dict(MI=CELLS, MI_only=("only/hyp", "only/rest"), MI_norm=("only/norm", "other/norm"),
              MI_only_HYP_neg=("only/hyp",), MI_other_rest=("other/rest",))


def _hist(gaps):
    """Rows encode AB and ABmean errors, columns encode ABs and ABpool errors."""
    return (_histogram(gaps < 0) + _histogram(gaps <= 0)).reshape(4, 4)


def _project(pattern, models):
    order = [models.index(k) for k in ARMS]
    h = np.zeros(16, dtype=np.int64)
    for bits, count in pattern["rank2"].items():
        h[int("".join(bits[j] for j in order), 2)] += count
    return h.reshape(4, 4)


def _nearest(views, query, good, bad):
    """Compare the SAME two controls in every view. Only one pool needs sampling."""
    if not len(good) or not len(bad) or len(set([query, *good, *bad])) != 1 + len(good) + len(bad):
        raise ValueError("Expected disjoint query and two nonempty pools")
    ids = np.r_[good, bad]
    dist = np.stack([cdist(v[[query]], v[ids])[0] for v in views])
    order = np.argsort(dist[0], kind="stable")
    a, b = order[order < len(good)], order[order >= len(good)]
    # Integrate over every equal-size draw without replacement. Within pools,
    # source order breaks matching ties. Preference ties receive half weight.
    if len(a) > len(b):
        weights, b = _minimum(len(a), len(b)), b[:1]
    else:
        weights, a = _minimum(len(b), len(a)), a[:1]
    pref = np.sign(dist[:, b] - dist[:, a])
    joint = np.bincount(((1 + pref[2]) * 3 + (1 + pref[4])).astype(int),
                        weights=weights, minlength=9)
    return np.r_[((pref + 1) / 2) @ weights, joint]


def _cell(pos, neg, scores, valid, dot, views):
    # Fix the same positive, negative subtype, original sign and 0.005 bin.
    # Only strict AB and ABmean rankings with supported endpoints can match.
    gaps = scores[:, pos, None] - scores[:, None, neg]
    near = np.abs(gaps[0]) <= NEAR
    start, arm = gaps[0], gaps[1:]
    full, band = _hist(arm), _hist(arm[:, near])
    usable = near & valid[pos, None] & valid[neg] & (arm[0] != 0) & (arm[1] != 0)
    state = 2 * (arm[0] < 0).astype(int) + (arm[1] < 0)
    j, k = np.nonzero(usable)
    groups = state[j, k]
    mass = np.bincount(groups, minlength=4)
    endpoint = (dot[pos[j]] + dot[neg[k]]) / 2
    total = np.bincount(groups, weights=endpoint, minlength=4)
    matches = {s: [] for s in (1, 2)}
    for i in np.flatnonzero((usable & ((state == 1) | (state == 2))).any(1)):
        cols = np.flatnonzero(usable[i])
        bins = _bins(start[i, cols])
        for key in np.unique(bins):
            take = cols[bins == key]
            indices = neg[take]
            flags = state[i, take]
            good, bad = indices[flags == 0], indices[flags == 3]
            if not len(good) or not len(bad):
                continue
            for s in matches:
                for q in indices[flags == s]:
                    matches[s].append((pos[i], q, _nearest(views, q, good, bad)))
    return dict(full2=full.tolist(), near2=band.tolist(), supported=mass.tolist(),
                dot_sum=total.round(10).tolist()), matches


def _matched(items):
    if not items:
        return dict(pairs=0, positives=0, negatives=0, closer=None, joint=None, equal_positive=None)
    p, n, x = zip(*items, strict=True)
    ids, freq = np.unique(p, return_inverse=True, return_counts=True)[1:]
    a = np.asarray(x)
    mean = a.mean(0)
    equal = (a[:, :len(VIEWS)] / freq[ids, None]).sum(0) / len(freq)
    return dict(pairs=len(p), positives=len(freq), negatives=len(set(n)),
                closer=mean[:len(VIEWS)].round(12).tolist(), joint=mean[len(VIEWS):].round(12).tolist(),
                equal_positive=equal.round(12).tolist())


def _fold(i, y, fold, h, lock):
    held, outside = (i,), fold == i
    train = observe.training_indices(fold, held)
    t, f, z, missing = subspace_fit._features(held, fold)
    blocks = direction_design.load(held, fold)
    old = direction_fit._digest(train, y, fold, t, f, z, h, np.asarray(direction_fit.GRID))
    _, saved = direction_fit._load(held, direction_fit._signature(old, blocks, missing))
    names = ("ABoff", *ARMS)
    labels = y[outside].astype(bool)
    raw = _load(names, i, labels.shape, lock)[0][:, :, 1]
    grid = direction_fit.GRID.index((10., 10.))
    for name, values in zip(names, raw, strict=True):
        if (lock[name][i]["chosen"] != [10., 10.]
                or not np.array_equal(values, saved[i][name][grid, :, 1])):
            raise ValueError("Expected locked AB grid MI scores")

    def scale(x):
        return _scaled(x, train, outside)

    # Equal block weights. No Z, r or qr columns are accessible to MI.
    match = np.column_stack((scale(np.column_stack((t[:, :583], t[:, 1351:]))),
                             scale(t[:, 583:1351]), scale(f), scale(h[:, :351]))) / 2
    views = (match, scale(blocks["ABq"]), scale(blocks["ABs"]),
             scale(blocks["ABmean"][:, 24:]), scale(blocks["ABpool"][:, 24:]))
    dot = (blocks["AB"][outside] * blocks["ABmean"][outside]).sum(1)
    valid = ~missing[outside]
    pos, neg = _labels(labels)
    cells, items = {}, {1: [], 2: []}
    for p, n in product(POS, NEG):
        cells[p + "/" + n], matches = _cell(np.flatnonzero(pos[p]), np.flatnonzero(neg[n]),
                                             raw, valid, dot, views)
        for s in items:
            items[s].extend(matches[s])
    return dict(outer=i, cells=cells, missing=int((~valid).sum()), mean_dot=float(dot[valid].mean()),
                matched={STATES[s]: _matched(v) for s, v in items.items()})


def _check_matching(row, available):
    n, p, q = (row[k] for k in ("pairs", "positives", "negatives"))
    if (not 0 < max(p, q) <= n <= min(p*q, available) or min(p, q) <= 0
            or not all(type(v) is int for v in (n, p, q))):
        raise ValueError("Invalid matched pair or endpoint support")
    a, b, joint = (np.asarray(row[k]) for k in ("closer", "equal_positive", "joint"))
    if (a.shape != (len(VIEWS),) or b.shape != a.shape or joint.shape != (9,)
            or not np.all((np.r_[a, b, joint] >= 0) & (np.r_[a, b, joint] <= 1))):
        raise ValueError("Invalid neighbor probabilities")
    m = joint.reshape(3, 3)
    if (abs(m.sum() - 1) > 6e-12 or abs(m.sum(1) @ [0, .5, 1] - a[2]) > 6e-12
            or abs(m.sum(0) @ [0, .5, 1] - a[4]) > 6e-12):
        raise ValueError("Scatter preferences disagree with joint counts")


def _summary(rows):
    lock, verified = _read("direction_cases"), _read("direction_verify")["folds"]
    for i, r, v in zip(FOLDS, rows, verified, strict=True):
        if (r["outer"] != i or set(r["cells"]) != set(CELLS) or r["missing"] != v["missing"]
                or not abs(r["mean_dot"] - v["perturbations"]["ABmean"]["mean_dot"]) <= 1e-12):
            raise ValueError("Different direction folds, support or mean inner product")
        for key, cols in GROUPS.items():
            full = np.sum([r["cells"][c]["full2"] for c in cols], axis=0)
            truth = _project(lock["groups"][key]["patterns"][i], lock["models"])
            if not np.array_equal(full, truth):
                raise ValueError("Grouped-fit joint rankings drifted")
        for cell in r["cells"].values():
            full, near, n, dot = (np.asarray(cell[k]) for k in ("full2", "near2", "supported", "dot_sum"))
            if (full.shape != (4, 4) or near.shape != full.shape or n.shape != (4,) or dot.shape != n.shape
                    or any(x.dtype.kind not in "iu" for x in (full, near, n)) or np.any(near > full)
                    or np.any(near < 0) or near.sum() % 2 or np.any(n < 0) or np.any(2*n > near.sum(1))
                    or not np.all(abs(dot) <= n + 1e-9)):
                raise ValueError("Invalid near rankings or supported inner products")
        for j in (1, 2):
            _check_matching(r["matched"][STATES[j]], sum(c["supported"][j] for c in r["cells"].values()))
    cells = [c for r in rows for c in r["cells"].values()]
    full, near, n, dot = [np.sum([c[k] for c in cells], axis=0)
                          for k in ("full2", "near2", "supported", "dot_sum")]
    matched = {}
    for key in STATES[1:3]:
        parts = [r["matched"][key] for r in rows]
        counts = {k: sum(p[k] for p in parts) for k in ("pairs", "positives", "negatives")}
        metrics = {k: np.average([p[k] for p in parts], axis=0,
                                 weights=[p["positives" if k == "equal_positive" else "pairs"] for p in parts])
                   .round(11).tolist() for k in ("closer", "equal_positive", "joint")}
        matched[key] = {**counts, **metrics}
    return dict(full=(full / 2).tolist(), near=(near / 2).tolist(), supported=n.tolist(),
                endpoint_dot=(dot / n).round(10).tolist(), matched=matched)


def check_public(report):
    if (report["arms"] != list(ARMS) or report["states"] != list(STATES) or report["views"] != list(VIEWS)
            or report["near_limit"] != NEAR or report["summary"] != _summary(report["folds"])):
        raise ValueError("AB neighbor metadata or summary changed")


def analyze():
    lock = direction.locked()
    y, fold, h = direction_fit._inputs()
    rows = []
    for i in FOLDS:
        rows.append(_fold(i, y, fold, h, lock))
        print("AB neighbors", i, [m["pairs"] for m in rows[-1]["matched"].values()], flush=True)
    return dict(arms=list(ARMS), states=list(STATES), views=list(VIEWS), near_limit=NEAR,
                folds=rows, summary=_summary(rows))


if __name__ == "__main__":
    with threadpool_limits(1):
        result = analyze()
    check_public(result)
    publish("ab_neighbors", result)
    print(result["summary"])
