"""Grouped-fit AC, fixed-head deletions and direct comparisons with saved deletion heads."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import cross, cross_cases, cross_design, cross_fit, nested, observe
from .aa_endpoints import CELLS, VIEWS, _labels
from .ab_margins import _orders
from .c_cube import publish
from .energy_paths import _auc
from .k_voltage import LIMIT
from .order_ledger import _read
from .split import FOLDS
from .subspace_check import H, MI, Z


REFS = ("ACoff", "ACdiag", "ACcross")
ARMS = (*REFS, "AC")
GROUPS = {"MI": "MI", "MI_only": "MI_only", "MI_norm": "MI_norm",
          cross_cases.HYP_NEG: "only/hyp", cross_cases.OTHER_REST: "other/rest"}
OLD = ("shape", "fisher", "bounded", "F", "Irel")
ADDED = ("D", "C1", "C2", "C3", "C4")
STATES = ("correct", "introduced", "fixed", "wrong")
GRID = (10., 10.)
ATOL = 2e-10


def _extra(name, x, w):
    """Original AC units. Each component contains four consecutive groups of six pairs."""
    if name not in ARMS or x.shape != (len(x), cross_design.width(name)) or w.shape != x.shape[1:]:
        raise ValueError("Invalid AC margin layout")
    out = np.zeros((len(x), len(ADDED)))
    if name in ("AC", "ACdiag"):
        out[:, 0] = x[:, :384] @ w[:384]
    if name in ("AC", "ACcross"):
        out[:, 1:] = np.einsum("nkgp,kgp->ng", x[:, -576:].reshape(len(x), 24, 4, 6),
                                w[-576:].reshape(24, 4, 6))
    return out


def _replay(i, y, fold, h):
    held, valid = (i,), fold == i
    ids = observe.training_indices(fold, held)
    t, f, z, missing = cross_fit.aa._features(held, fold)
    old = cross_fit._digest(ids, y, fold, t, f, z, h, np.asarray(cross_fit.GRID))
    blocks = cross_design.load(held, fold)
    heads, saved = cross_fit._load(held, cross_fit._signature(old, blocks, missing))
    g = cross_fit.GRID.index(GRID)
    w = np.column_stack([np.r_[heads[k][0][g, :H.start, MI], heads[k][0][g, -639:, MI]]
                         for k in ARMS])
    if w[Z].any() or w[H.start+351:].any():
        raise ValueError("Unexpected nonzero MI coefficient")
    parts = np.zeros((len(y), len(ARMS), len(OLD + ADDED)))
    for j, (a, sl) in enumerate(((t[:, :583], slice(583)), (t[:, 583:1351], slice(583, 1351)),
                                 (t[:, 1351:], slice(1351, 1895)), (f, slice(1895, Z.start)), (h, H))):
        parts[:, :, j] = a @ w[sl]
    for j, k in enumerate(ARMS):
        with np.load(nested.OOF / k / f"{i}.npz", allow_pickle=False) as oof:
            np.testing.assert_array_equal(oof["scores"], saved[i][k][g])
        parts[:, j, len(OLD):] = _extra(k, blocks[k], heads[k][0][g, H.start:-639, MI])
    if parts[missing, :, len(OLD):].any():
        raise ValueError("Missing windows contributed new scores")
    raw = parts.sum(2) + np.array([heads[k][1][g, MI] for k in ARMS])
    scores = np.column_stack([saved[i][k][g, :, MI] for k in ARMS])
    # Fixed deletion retains the unmodified AC bias. Centering is only for the
    # comparisons between heads, which share the same training target mean.
    extras = parts[valid, -1, len(OLD):]
    removed = np.column_stack((extras.sum(1), extras[:, 1:].sum(1), extras[:, 0]))
    parts -= parts[ids].mean(0)
    delta = parts[:, -1:] - parts[:, :-1]
    errors = dict(training_mean=float(abs(raw[ids].mean(0) - y[ids, MI].mean()).max()),
                  scores=float(abs(raw[valid] - scores).max()),
                  increments=float(abs(delta.sum(2) - (raw[:, -1:] - raw[:, :-1])).max()))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) >= ATOL:
        raise ValueError("AC score reconstruction failed")
    return scores, delta[valid], removed, dict(errors=errors, missing=int(missing[valid].sum()))


def _margins(truth, start, end, terms):
    """Row masses and signed sums on all and near pairs. Preserve aligned half-ties."""
    values = np.column_stack((start, terms, end))
    if (truth.dtype != bool or truth.ndim != 1 or not 0 < truth.sum() < len(truth)
            or values.shape != (len(truth), 8) or not np.isfinite(values).all()):
        raise ValueError("Invalid AC margin inputs")
    np.testing.assert_allclose(start + terms.sum(1), end, atol=ATOL, rtol=0)
    pos, neg = values[truth], values[~truth]
    before, after = (pos[:, None, k] - neg[None, :, k] for k in (0, -1))
    near = abs(before) <= LIMIT
    x, y = (np.sign(gap).astype(np.int8) for gap in (before, after))
    # min(correct masses), new error, repair, min(error masses), in half-pairs.
    mass = (1 + np.minimum(x, y), np.maximum(x-y, 0), np.maximum(y-x, 0), 1 - np.maximum(x, y))
    rows = np.empty((2, 4, 9))
    for j, m in enumerate(mass):
        for b, weights in enumerate((m, m * near)):
            left, right = weights.sum(1), weights.sum(0)
            rows[b, j, 0] = left.sum()
            rows[b, j, 1:] = left @ pos - right @ neg
    return rows / 2


def _contrast(truth, start, end, delta, removed):
    """Allocate the observed difference directly, never subtract two path averages."""
    six = np.column_stack((delta[:, :5].sum(1), delta[:, 5:]))
    seven = np.column_stack((delta[:, :6], delta[:, 6:].sum(1)))
    margins = _margins(truth, start, end, six)
    n = int(truth.sum() * (~truth).sum())
    fixed = round(2*n*(_auc(truth, end) - _auc(truth, end - removed))) / 2
    allocations = [_orders(truth, start, end, terms)*n for terms in (six, seven)]
    net = margins[0, 2, 0] - margins[0, 1, 0]
    np.testing.assert_allclose([v.sum() for v in allocations], net, atol=1e-7, rtol=0)
    return margins, np.r_[n, net, fixed, *allocations]


def _cells(labels, scores, delta, removed):
    pos, neg = _labels(labels)
    if (pos["other"] & ~labels[:, 2:].any(1)).any():
        raise ValueError("Unexpected MI-positive stratum")
    cells = {}
    for p, pm in pos.items():
        for n, nm in neg.items():
            keep = pm | nm
            values = [_contrast(pm[keep], scores[keep, j], scores[keep, -1],
                                delta[keep, j], removed[keep, j]) for j in range(len(REFS))]
            cells[p + "/" + n] = tuple(np.stack(v) for v in zip(*values, strict=True))
    return cells


def _view(cells, key, expected):
    pp, nn = VIEWS[GROUPS[key]]
    margins, orders = (sum(v) for v in zip(*(cells[p + "/" + n] for p in pp for n in nn), strict=True))
    out = {}
    for j, ref in enumerate(REFS):
        check = np.zeros(4)
        for bits, count in expected["rank2"].items():
            b = "".join(bits[cross_cases.MODELS.index(k)] for k in (ref, "AC"))
            check[int(b, 2)] += count / 2
        np.testing.assert_array_equal(check, margins[j, 0, :, 0])
        pairs, net, fixed, *values = orders[j].tolist()
        if pairs != expected["positive"] * expected["negative"] or net != check[2] - check[1]:
            raise ValueError("AC MI pair support or ranking changed")
        rows = margins[j]
        means = np.divide(rows[:, :, 1:], rows[:, :, :1], where=rows[:, :, :1] != 0,
                          out=np.zeros_like(rows[:, :, 1:]))
        out[ref] = dict(pairs=int(pairs), net=net, fixed=fixed, six=np.round(values[:6], 7).tolist(),
                        seven=np.round(values[6:], 7).tolist(),
                        margins=[[[float(n), *v.round(10).tolist()] if n else [0] for n, v in
                                  zip(counts, view, strict=True)]
                                 for counts, view in zip(rows[:, :, 0], means, strict=True)])
    return out


def audit():
    locks, cases = cross.locked(), _read("cross_cases")
    if (cases["models"] != list(cross_cases.MODELS)
            or any(tuple(row["chosen"]) != GRID for k in ARMS for row in locks[k])):
        raise ValueError("AC comparison arms or grid changed")
    y, fold, h = cross_fit._inputs()
    checks, strata, groups = [], [], {k: [] for k in GROUPS}
    for i in FOLDS:
        scores, delta, removed, check = _replay(i, y, fold, h)
        cells = _cells(y[fold == i].astype(bool), scores, delta, removed)
        checks.append(check)
        for key in groups:
            groups[key].append(_view(cells, key, cases["groups"][key]["patterns"][i]))
        # Disjoint cells let readers check denominators and regroup either side.
        strata.append({k: cells[k][1][:, :9].round(7).tolist() for k in CELLS})
        print("AC MI", i, check, flush=True)
    return dict(split="fit", n=len(y), folds=list(FOLDS), grid=list(GRID), refs=list(REFS),
                checks=checks, near_limit=LIMIT, groups=groups, cells=strata, states=list(STATES),
                six=["old", *ADDED], seven=[*OLD, "D", "C"], definitions=dict(
                    net="Net repaired pair mass from saved reference to AC. Fixed uses the AC head "
                        "with both blocks, C, or D zeroed in reference order. No refitting.",
                    paths="Average over all insertion orders of score changes, in pairs. Terms in six "
                          "and seven order. C1 to C4 follow groups of four PCA axes within each fold.",
                    margins="All pairs, then abs(reference gap) <= near_limit. Each state has mass, "
                            "then mean positive-minus-negative gaps: reference, six changes, AC. "
                            "Empty states contain just zero. Aligned half-loss layers.",
                    cells="Rows in reference order: pairs, net, fixed, six. Disjoint positive strata "
                          "only/other and negative strata norm/hyp/rest/mixed as in aa_endpoints."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ac_margins", audit())
