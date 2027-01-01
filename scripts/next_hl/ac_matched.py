"""Fixed grouped-fit MI rankings. Match positives and ACoff margins, never refit."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import cross
from .aa_endpoints import NEAR, NEG, POS, VIEWS, _labels
from .aa_matched import _bins
from .ab_pairs import CHECKS
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS


REFS = ("ACdiag", "ACcross", "ACoff")
ARMS = ("ACoff", "AC", "ACdiag", "ACcross", "ACshift", "ACabs", "ACrms")
STATES = ("both_correct", "AC_only", "ref_only", "both_wrong")
MATCH = ("MI", "MI_only", "MI_norm")


def _joint(x, y, values):
    """Nine sign intersections. Values and signs are based on integer half-pairs."""
    result = np.zeros((9, 1 + values.shape[1]), dtype=np.int64)
    cell = 4 + 3*np.sign(x) + np.sign(y)
    np.add.at(result[:, 0], cell, 1)
    np.add.at(result[:, 1:], cell, values)
    return result.tolist()


def _incident(a, b):
    """Return AC gains vs each ref on both endpoints, in the original order."""
    def loss(left, right):
        r = np.sort(right, axis=0)
        return np.column_stack([
            2*len(r) - col.searchsorted(x) - col.searchsorted(x, "right")
            for x, col in zip(left.T, r.T, strict=True)])

    def gain(v):
        return v[:, [ARMS.index(k) for k in REFS]] - v[:, [ARMS.index("AC")]]

    x, y = gain(loss(a, b)), gain(loss(-b, -a))
    if not np.array_equal(x.sum(0), y.sum(0)):
        raise ValueError("Endpoint gains disagree")
    return x, y


def _endpoints(pos, neg, raw):
    cells = {(p, n): _incident(raw[pos[p]], raw[neg[n]]) for p in POS for n in NEG}
    trade, norm_bands = {}, {}
    for p in POS:
        # Keep the two abnormal types and mixed NORM separately in the sums.
        trade[p], norm_bands[p] = {}, {}
        a, b = raw[pos[p]], raw[neg["norm"]]
        i, k = np.nonzero(abs(a[:, None, 0]-b[:, 0]) <= NEAR)
        near = np.zeros_like(cells[p, "norm"][0])
        np.add.at(near, i, _gain2(a[i]-b[k]))
        for j, name in enumerate(REFS):
            v = np.column_stack([cells[p, n][0][:, j] for n in NEG])
            trade[p][name] = _joint(v[:, 0], v[:, 1]+v[:, 2], v)
            x, y = near[:, j], v[:, 0]-near[:, j]
            norm_bands[p][name] = _joint(x, y, np.column_stack((x, y)))

    concordance = {}
    for key in CHECKS:
        pp, nn = VIEWS[key]
        # Combine incident gains within an endpoint BEFORE assigning its sign.
        x = np.vstack([sum(cells[p, n][0] for n in nn) for p in pp])
        y = np.vstack([sum(cells[p, n][1] for p in pp) for n in nn])
        concordance[key] = {side: _joint(v[:, 0], v[:, 1], v[:, :2])
                            for side, v in (("positive", x), ("negative", y))}
    return trade, norm_bands, concordance


def _gain2(gaps):
    loss = (gaps < 0).astype(np.int64) + (gaps <= 0)
    return loss[:, [ARMS.index(k) for k in REFS]] - loss[:, [ARMS.index("AC")]]


def _pool(i, j, band, group, size, gaps):
    """Require every group, then weight groups' records, strata and positives hierarchically."""
    if not len(i):
        raise ValueError("No common matched strata")
    _, strata = np.unique(np.column_stack((i, band)), axis=0, return_inverse=True)
    cell = strata * size + group
    counts = np.bincount(cell, minlength=(int(strata.max())+1)*size).reshape(-1, size)
    common = (counts > 0).all(1)
    if not common.any():
        raise ValueError("No common matched strata")
    use = common[strata]
    ids = np.unique(strata[use], return_index=True)[1]
    positives, inv, freq = np.unique(i[use][ids], return_inverse=True, return_counts=True)
    # Keep all members of each matched cell. No nearest-neighbor pool-size effect.
    loss = (gaps < 0) + .5*(gaps == 0)

    def average(v):
        total = np.zeros((*counts.shape, len(ARMS)))
        np.add.at(total.reshape(-1, len(ARMS)), cell, v)
        by_stratum = total[common] / counts[common, :, None]
        return (by_stratum / freq[inv, None, None]).sum(0) / len(positives)

    row = dict(positives=len(positives), negatives=len(np.unique(j[use])),
               strata=int(common.sum()), pairs=counts[common].sum(0).tolist(),
               margin=average(gaps).round(11).tolist(), loss=average(loss).round(11).tolist())
    if size == 3:
        # Separate the near cut, support restriction and reweighting on the same pairs.
        total = np.zeros((*counts.shape, len(REFS)), dtype=np.int64)
        np.add.at(total.reshape(-1, len(REFS)), cell, _gain2(gaps))
        row.update(near_pairs=counts.sum(0).tolist(), near_gain2=total.sum(0).tolist(),
                   matched_gain2=total[common].sum(0).tolist())
    return row


def _matched(pos, neg, raw):
    left = np.flatnonzero(pos["only"] | pos["other"])
    right = np.flatnonzero(~(pos["only"] | pos["other"]))
    x, z = np.nonzero(abs(raw[left, None, 0] - raw[right, 0]) <= NEAR)
    i, j = left[x], right[z]
    gaps = raw[i] - raw[j]
    band = _bins(gaps[:, 0]).astype(int)
    kind = np.argmax(np.stack([neg[k][j] for k in NEG]), axis=0)

    def pool(mask, strata, groups, size):
        return _pool(i[mask], j[mask], strata[mask], groups[mask], size, gaps[mask])

    # Across types the same positive must meet all three types in the same signed bin.
    types = {p: pool(pos[p][i] & (kind < 3), band, kind, 3) for p in POS}
    controls = {}
    for name in REFS[:2]:
        ac, ref = gaps[:, 1], gaps[:, ARMS.index(name)]
        strict = (ac != 0) & (ref != 0)
        state = 2*(ac < 0).astype(int) + (ref < 0)
        # Within a type, match both disagreements to the SAME two common outcomes.
        rows = {}
        for key in MATCH:
            pp, nn = VIEWS[key]
            mask = strict & np.logical_or.reduce([pos[p][i] for p in pp])
            mask &= np.logical_or.reduce([neg[n][j] for n in nn])
            rows[key] = pool(mask, 9*kind+band, state, 4)
        controls[name] = rows
    return types, controls


def _fold(y, raw, outer):
    pos, neg = _labels(y)
    if (raw.shape != (len(y), len(ARMS)) or not np.isfinite(raw).all()
            or (pos["other"] & ~y[:, 2:].any(1)).any()):
        raise ValueError("Invalid AC scores or positive labels")
    trade, norm_bands, concordance = _endpoints(pos, neg, raw)
    types, controls = _matched(pos, neg, raw)
    return dict(outer=outer, trade=trade, norm_bands=norm_bands, concordance=concordance,
                types=types, controls=controls)


def _check_joint(rows, n, width):
    a = np.asarray(rows)
    if (a.shape != (9, width+1) or a.dtype.kind != "i" or np.any(a[:, 0] < 0)
            or a[:, 0].sum() != n or np.any(a[a[:, 0] == 0])):
        raise ValueError("Invalid sign table support")
    v = a[:, 1:]
    second = v[:, 1] if width == 2 else v[:, 1]+v[:, 2]
    expected = np.where(a[:, 0] > 0, np.arange(9), 4)
    if np.any(4 + 3*np.sign(v[:, 0]) + np.sign(second) != expected):
        raise ValueError("Inconsistent endpoint signs")
    return v.sum(0)


def _check_pool(row, ref=None):
    m, r = (np.asarray(row[k]) for k in ("margin", "loss"))
    size = 4 if ref else 3
    p, q, s = (row[k] for k in ("positives", "negatives", "strata"))
    counts = row["pairs"]
    if (not all(type(x) is int and x > 0 for x in (p, q, s, *counts)) or len(counts) != size
            or not p <= s <= min(counts) or not q <= sum(counts) <= p*q
            or m.shape != (size, len(ARMS)) or r.shape != m.shape or not np.isfinite(m).all()
            or not ((0 <= r) & (r <= 1)).all() or np.ptp(r[:, 0]) != 0
            or np.max(abs(m[:, 0])) > NEAR or np.ptp(m[:, 0]) > .00500000001):
        raise ValueError("Invalid AC matched strata or margins")
    if ref and (not np.array_equal(r[:, 1], [0, 0, 1, 1])
                or not np.array_equal(r[:, ARMS.index(ref)], [0, 1, 0, 1])):
        raise ValueError("Non-strict or reordered disagreement")
    if not ref:
        near, matched = (np.asarray(row[k]) for k in ("near_gain2", "matched_gain2"))
        n, c = np.asarray(row["near_pairs"]), np.asarray(counts)
        if (n.shape != (3,) or near.shape != (3, len(REFS)) or matched.shape != near.shape
                or any(v.dtype.kind != "i" for v in (n, near, matched))
                or np.any(abs(matched) > 2*c[:, None]) or np.any(abs(near-matched) > 2*(n-c)[:, None])):
            raise ValueError("Inconsistent near or matched half-pairs")


def check_public(report):
    cases = _read("cross_cases")["groups"]
    if (report["arms"] != list(ARMS) or report["refs"] != list(REFS) or report["states"] != list(STATES)
            or report["negatives"] != list(NEG) or report["near"] != NEAR):
        raise ValueError("Changed AC panel definitions")
    for i, row, old in zip(FOLDS, report["folds"], _read("aa_endpoints")["partitions"], strict=True):
        if row["outer"] != i:
            raise ValueError("Changed outer fold")
        sums = {}
        for p in POS:
            _check_pool(row["types"][p])
            for j, ref in enumerate(REFS):
                sums[p, ref] = _check_joint(row["trade"][p][ref], old["positive"][p], 4)
                bands = _check_joint(row["norm_bands"][p][ref], old["positive"][p], 2)
                if bands.sum() != sums[p, ref][0] or bands[0] != row["types"][p]["near_gain2"][0][j]:
                    raise ValueError("Changed NORM near or outside gains")
        for ref in REFS[:2]:
            for key in MATCH:
                _check_pool(row["controls"][ref][key], ref)
        for key, public in CHECKS.items():
            target = cases[public]["folds"][i]
            pp, nn = VIEWS[key]
            want = [2*(target["arms"][ref]["loss"]-target["arms"]["AC"]["loss"]) for ref in REFS]
            actual = [sum(sums[p, ref][NEG.index(n)] for p in pp for n in nn) for ref in REFS]
            if actual != want:
                raise ValueError("Trade-offs do not recover published AC gains")
            for side in ("positive", "negative"):
                v = _check_joint(row["concordance"][key][side], target[side], 2)
                if not np.array_equal(v, want[:2]):
                    raise ValueError("Shared endpoints do not recover published AC gains")


def analyze():
    folds = cross.locked()
    y, fold = index()
    rows = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(ARMS, i, labels.shape, folds)
        if any(folds[k][i]["chosen"] != [10., 10.] for k in ARMS):
            raise ValueError("Different AC selected grid")
        rows.append(_fold(labels, raw[:, :, 1].T, i))
    report = dict(arms=list(ARMS), refs=list(REFS), states=list(STATES), negatives=list(NEG), near=NEAR, folds=rows,
                  signs="--,-0,-+,0-,00,0+,+-,+0,++. First column counts endpoints, others are "
                        "twice the AC net gains over the refit comparator. No cross-fold pairs.",
                  trade="Same positive: pure NORM vs HYP+rest signs, gains in negatives order.",
                  norm_bands="Same positive vs pure NORM: near vs outside signs and gains.",
                  concordance="Same endpoint: AC vs ACdiag then AC vs ACcross signs and gains.",
                  matching="Signed ACoff bins of .005, upper bound inclusive, ties separate. "
                           "Means by cell, stratum, positive. Types: first three negative groups. "
                           "Controls: within type, all four strict AC/ref states. Columns in arms order. "
                           "Gain2 columns in refs order, unweighted half-pairs before/after common support.")
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ac_matched", analyze())
