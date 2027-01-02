"""Within-fold AP waveform comparisons. Labels select comparison pools only."""
import numpy as np
from scipy.stats import rankdata

from .an_local import _triples
from .ao_near import _dist
from .ap_wave import FIELDS, REPEAT, _describe, _turns
from .constraint_pairs import _load
from .split import FOLDS


HEADS = ("APbase", "AO", "AP", "APq", "APr", "APsort", "APabs")
DISTANCES = ("P_turn", "P_relative_turn", "Y_relative_turn", "U_relative_turn",
             "Y", "P", "U", "D", "AL", "H_phase", "H_area", "r", "qr", "amplitude",
             "noise", "drift", "boundary_sd", "net_fraction", "coincident", "voltage_peak")
REPORT = ("P_net_fraction", "P_extra_fraction", "P_coincident", "P_turn_fraction", "P_end_cos",
          "U_end_cos", "P_voltage_cos", "U_voltage_cos", "saturation", "sign_mass_reversed",
          "voltage_peak", "noise", "drift", "boundary_sd", "beats")


def _turn_distance(x, a, b, *, relative):
    """Distances between waveform turns, centered as in the split-half comparison."""
    t = _turns(x.swapaxes(0, 1)).swapaxes(0, 1)
    t -= t.mean(1, keepdims=True)
    if relative:
        t -= t.mean(2, keepdims=True)
    flat = t.reshape(len(t), -1)
    return _dist(flat[a], flat[b])


def _distances(a, b, rows, amp, sig, ap, h):
    out = []
    for j, block in enumerate((slice(0, 192), slice(192, 336))):
        y, p = sig[:, :, :15 if j == 0 else 26].swapaxes(0, 1)
        if j:
            y, p = y[:, 15:], p[:, 15:]
        src = ap[:, 336:][:, block].reshape(len(ap), -1, 12)
        u, d = src[:, :-1, :6], src[:, :-1, 6:]
        values = [_turn_distance(p, a, b, relative=False)]
        values.extend(_turn_distance(z, a, b, relative=True) for z in (p, y, u))
        for x in (y, p, u, d, ap[:, block], h[:, 93:285], h[:, 285:351], h[:, 351:495], h[:, 495:]):
            flat = x.reshape(len(x), -1)
            values.append(_dist(flat[a], flat[b]))
        values.append(abs(amp[a, j]-amp[b, j]).mean(1))
        for name in ("noise", "drift", "boundary_sd", "P_net_fraction", "P_coincident", "voltage_peak"):
            v = rows[:, j, FIELDS.index(name)]
            values.append(abs(v[a]-v[b]))
        out.append(np.column_stack(values))
    return np.stack(out, axis=1)


def _correlations(distances):
    """Spearman of the two P turn distances against the other measures, with ties."""
    ranks = rankdata(distances, axis=0)
    ranks -= ranks.mean(0)
    norm = np.linalg.norm(ranks, axis=0)
    z = np.divide(ranks, norm, out=np.zeros_like(ranks), where=norm > 0.)
    rho = z[:, :2].T @ z
    ok = (norm[:2, None] > 0.) & (norm[None] > 0.)
    return np.where(ok, rho, None).tolist()


def _comparison(tri, raw, start, rows, amp, sig, ap, h):
    """Triples share one positive. The two negatives have identical label vectors."""
    n = len(tri)
    if not n:
        return dict(n=0)
    a, x, y = tri.T
    d = _distances(np.r_[a, a], np.r_[x, y], rows, amp, sig, ap, h)
    first, second = np.split(d, 2)
    fields = [FIELDS.index(k) for k in REPORT]
    return dict(n=n, endpoints=len(np.unique(tri)), positives=len(np.unique(a)),
                gaps=np.median(abs(raw[start, a, None]-raw[start, tri[:, 1:]]), 0).tolist(),
                medians=np.median(rows[tri][..., fields], 0).tolist(),
                distance_medians=np.median([first, second], 1).tolist(),
                first_closer=(first < second).sum(0).tolist(), second_closer=(first > second).sum(0).tolist(),
                correlations=[_correlations(d[:, j]) for j in range(2)])


def _flips(raw, pos, neg, labels, amplitude):
    """AO to AP on both-supported pairs. Keep ties in the ledger but match strict orders."""
    # Bit order AL, AO, AP, with 1 meaning wrong. Use shared half-loss layers.
    scores = raw[:3]
    both = scores[:, pos, None] - scores[:, None, neg]
    hist = np.zeros(8, int)
    for op in (np.less, np.less_equal):
        al, ao, ap = op(both, 0.)
        hist += np.bincount((4*al+2*ao+ap).ravel(), minlength=8)
    matched = {"lost": [], "gained": []}
    for i in np.flatnonzero(pos):
        al, ao, ap = scores[:, i, None]-scores
        for key, sign in (("lost", 1), ("gained", -1)):
            base = neg & (sign*ao > 0.)
            stable = base & (sign*ap > 0.)
            for j in np.flatnonzero(base & (sign*ap < 0.)):
                # Require AL also to agree on the flip and control before AO.
                eligible = stable & (al*al[j] > 0.) & (labels == labels[j]).all(1)
                pool = np.flatnonzero(eligible)
                if len(pool):
                    near = pool[np.argsort(abs(ao[pool]-ao[j]), kind="stable")[:12]]
                    k = near[np.argmin(((amplitude[near]-amplitude[j])**2).mean(1))]
                    matched[key].append((i, j, k))
    return hist.tolist(), matched


def _cohort(rows, repeat, beats, pos):
    many = pos & (beats >= 10)
    return dict(n=int(pos.sum()), under_five=int((pos & (beats < 5)).sum()),
                supported=_describe(rows[pos & (beats >= 5)][:, :, [FIELDS.index(k) for k in REPORT]]),
                halves=_describe(repeat[many][:, :, [REPEAT.index(k) for k in
                    ("P_turns", "P_shift_turns", "P_lead_specific", "Y_lead_specific", "U_lead_specific")]]))


def matched(locked, y, fold, beats, rows, repeat, amp, sig, ap, h):
    folds = []
    logamp = np.log(amp+.005)
    for i in FOLDS:
        test = fold == i
        labels = y[test].astype(bool)
        mi, s, cd, hyp = labels[:, 1:].T
        scores, _ = _load(HEADS, i, labels.shape, locked)
        n = beats[test]
        data = rows[test], logamp[test], sig[test], ap[test], h[test]
        match = logamp[test].reshape(len(n), -1)
        part = {}
        for key, output, p, b in (("S", 2, s & mi, ~s & mi),
                                  ("H", 4, hyp & ~s, ~hyp & ~s),
                                  ("H01", 4, hyp & ~s & ~mi & cd, ~hyp & ~s)):
            raw = scores[:, :, output]
            cohort = _cohort(data[0], repeat[test], n, p)
            tri = list(_triples(raw, p & (n >= 10), b & (n >= 10), labels, match))
            cohort["near"] = _comparison(np.asarray(tri), raw, 0, *data)
            if key == "H01":
                hist, triples = _flips(raw, p & (n >= 5), b & (n >= 5), labels, match)
                cohort["rank2"] = hist
                cohort["both_positive"] = int((p & (n >= 5)).sum())
                cohort["both_negative"] = int((b & (n >= 5)).sum())
                for side, triples_for_side in triples.items():
                    cohort[side] = _comparison(np.asarray(triples_for_side), raw, 1, *data)
            part[key] = cohort
        folds.append(part)
    return dict(heads=HEADS, distances=DISTANCES, report_fields=REPORT,
                repeat_fields=["P_turns", "P_shift_turns", "P_lead_specific",
                               "Y_lead_specific", "U_lead_specific"], folds=folds)
