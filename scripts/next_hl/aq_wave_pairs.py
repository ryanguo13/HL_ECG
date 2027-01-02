"""AQ versus its two controls on the same grouped-fit raw ranking pairs."""

import numpy as np

from .aq_wave import ARMS, FIELDS, REPEAT
from .constraint_pairs import _load


REPORT = ("total_mV", "net_fraction", "multi_net_fraction", "weak_cells", "noise",
          "boundary_sd_ms", "clock_rms", "sample_clipped", "trim_f_deg", "unaligned_f_deg",
          "AQflat_weighted_deg", "AQshift_weighted_deg", "AQflat_delta2", "AQshift_delta2")
HALVES = ("return_time", "net_time", "local", "wrong_phase", "weighted_angle_deg")


def _delta(raw, p, b):
    """Signed repair mass in half units, AQ minus reference, before aggregation."""
    def cost(s):
        gap = s[p, None]-s[None, b]
        return (gap < 0.).astype(np.int8) + (gap <= 0.)

    new, old = raw
    return cost(old)-cost(new)


def _net(d):
    return float(d.sum()/2)


def _ledger(d):
    return dict(n=d.size, won=_net(np.maximum(0, d)), lost=_net(np.maximum(0, -d)), net=_net(d))


def _endpoint(d, side):
    """Leave out the largest favorable or adverse endpoint on just this side."""
    score = d.sum(axis=side)
    return dict(n=len(score), best=float(score.max()/2), worst=float(score.min()/2),
                positive=int((score > 0).sum()), negative=int((score < 0).sum()))


def _quarters(d, x, count):
    """Partition endpoints by within-fold quartiles. Never split equal values."""
    if d.shape[0] != len(count):
        raise ValueError("Endpoint count mismatch")
    valid = count >= 5
    results = {}
    for key in ("total_mV", "noise", "clock_rms", "sample_clipped", "AQshift_delta2"):
        result = []
        for j in range(2):
            z = x[:, j, FIELDS.index(key)]
            lo, hi = np.quantile(z[valid], [.25, .75])
            groups = [valid & (z <= lo), valid & (lo < z) & (z < hi), valid & (z >= hi) & (z > lo)]
            if not np.array_equal(np.sum(groups, 0), valid):
                raise ValueError("Overlapping endpoint strata")
            result.append(dict(cuts=[float(lo), float(hi)], size=[int(g.sum()) for g in groups],
                               net=[_net(d[g]) for g in groups]))
        results[key] = result
    return results


def _matches(raw, p, b, labels, rows):
    """Hold one positive fixed, match strict flips to stable negatives within label."""
    if len(raw) != 2:
        raise ValueError("Expected AQ and one reference")
    ans = {}
    cols = [FIELDS.index(k) for k in REPORT]
    amplitude = np.log(.005+rows[:, :, FIELDS.index("total_mV")])
    for kind, sign in (("won", -1), ("lost", 1)):
        triples = []
        for a in np.flatnonzero(p):
            new, start = sign*(raw[:, a, None]-raw)
            eligible = b & (start > 0.)
            stable = eligible & (new > 0.)
            for x in np.flatnonzero(eligible & (new < 0.)):
                pool = np.flatnonzero(stable & (labels == labels[x]).all(1))
                if len(pool):
                    near = pool[np.argsort(abs(start[pool]-start[x]), kind="stable")[:12]]
                    y = near[np.argmin(((amplitude[near]-amplitude[x])**2).sum(1))]
                    triples.append((a, x, y))
        if not triples:
            ans[kind] = dict(n=0)
            continue
        a, x, y = np.array(triples).T
        diffs = (rows[x]-rows[y])[:, :, cols]
        gaps = np.abs(raw[1, a, None]-raw[1, np.column_stack((x, y))])
        ans[kind] = dict(n=len(a), positives=len(np.unique(a)), changed=len(np.unique(x)),
                         stable=len(np.unique(y)), gaps=np.median(gaps, 0).tolist(),
                         above=(diffs > 0.).sum(0).tolist(), below=(diffs < 0.).sum(0).tolist(),
                         median=np.median(diffs, 0).tolist())
    return ans


def _cohort(x, rep, n, mask):
    good, many = mask & (n >= 5), mask & (n >= 10)
    return dict(n=int(mask.sum()), supported=int(good.sum()), many=int(many.sum()),
                median=np.median(x[good], 0)[:, [FIELDS.index(k) for k in REPORT]].tolist(),
                halves=np.median(rep[many], 0)[:, [REPEAT.index(k) for k in HALVES]].tolist())


def endpoints(i, y, fold, locked, beats, rows, rep):
    test = fold == i
    labels = y[test].astype(bool)
    mi, s, cd, hyp = labels[:, 1:].T
    n, x, halves = beats[test], rows[test], rep[test]
    good = n >= 5
    scores, _ = _load(ARMS, i, labels.shape, locked)
    results = {}
    for key, output, p, flag in (("STTC", 2, s, mi), ("HYP", 4, hyp, s)):
        b = ~p
        # For STTC, both endpoints must have MI. For HYP neither can have STTC.
        eligible = mi if output == 2 else ~s
        small = p & eligible
        groups = dict(target=small)
        if output == 4:
            groups["H01"] = small & ~mi & cd
        data = dict(positive=_cohort(x, halves, n, p), negative=_cohort(x, halves, n, b))
        for name, cohort in groups.items():
            data[name] = _cohort(x, halves, n, cohort)
        for r, ref in enumerate(ARMS[1:], 1):
            raw = scores[[0, r], :, output]
            d = _delta(raw, p, b)
            z, w = flag[p], flag[b]
            cross = [_ledger(d[z == a][:, w == c]) for a in (0, 1) for c in (0, 1)]
            if sum(t["net"] for t in cross) != _net(d):
                raise ValueError("Stratum drift")
            row = dict(**_ledger(d), four=cross, pos=_endpoint(d, 1), neg=_endpoint(d, 0),
                       both=_ledger(d[good[p]][:, good[b]]))
            if ref == "AQshift":
                row["positive_quarters"] = _quarters(d, x[p], n[p])
                row["negative_quarters"] = _quarters(d.T, x[b], n[b])
            for name, cohort in groups.items():
                pos, neg = cohort & good, b & eligible & good
                sub = d[pos[p]][:, neg[b]]
                row[name] = dict(**_ledger(sub), matched=_matches(raw, pos, neg, labels, x))
            data[ref] = row
        results[key] = data
    return dict(fold=int(i), fields=REPORT, repeat_fields=HALVES, **results)
