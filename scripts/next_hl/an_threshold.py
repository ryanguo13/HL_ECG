"""Grouped fit only. AN threshold crossings and incident ranks on frozen endpoints."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import steady, transport
from .af_threshold import _arm
from .ag_threshold import CD, HYP, MI, STTC
from .ai_threshold import _loss
from .aj_threshold import SPECIAL
from .al_threshold import _pools
from .am_threshold import _counts, _endpoints, _strict
from .c_cube import publish
from .observe import index
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

BASE = "ANbase"
ARMS = ("AN", "ANq", "ANr", "ANturn", "ANflat")
S = "STTC_MI"
H = "HYP_no_STTC"


def _incident(d, shared_p, shared_n):
    """Remove one endpoint per side separately, then both without double counting."""
    if not d.size:
        raise ValueError("No pairs")
    left, right = d.sum(1), d.sum(0)
    p, n = left.argmin(), right.argmin()
    both = (d.sum() - left[p] - right[n] + d[p, n]) / 2
    return dict(extremes=_endpoints(d), worst_shared=[bool(shared_p[p]), bool(shared_n[n])],
                intersection=float(d[p, n]/2), without_both=float(both),
                by_shared=[float(d[np.ix_(shared_p == a, shared_n == b)].sum()/2)
                           for a in (False, True) for b in (False, True)])


def _net(raw, a, b, col, p, n):
    return (_loss(raw[a][p, col], raw[a][n, col])
            - _loss(raw[b][p, col], raw[b][n, col]))


def _group(raw, prob, cut, col, p, n, shared, single, previous):
    old = np.stack([prob[k][:, col] for k in ("AC", "ALsame", "AJ")])
    take = p | n
    out = dict(corners={name: _strict(p[take], raw[BASE][take, col], raw[name][take, col],
                                     cut[BASE][col], cut[name][col]) for name in ARMS})
    for key, (pos, neg) in _pools(old, p, n, single).items():
        row = out[key] = dict(positive=int(pos.sum()), negative=int(neg.sum()),
                              pairs=int(pos.sum()*neg.sum()), arms={})
        if any(row[k] != previous[key][k] for k in ("positive", "negative", "pairs")):
            raise ValueError("Changed AJ pool")
        for name in ARMS:
            d = _net(raw, BASE, name, col, pos, neg)
            row["arms"][name] = _counts(d)
        d = _net(raw, BASE, "AN", col, pos, neg)
        for tag, delta in (("full", d), ("drop_r", _net(raw, "AN", "ANq", col, pos, neg))):
            row[tag] = dict(counts=_counts(delta),
                            **_incident(delta, shared[pos], shared[neg]))
        if key == "all":
            lo, hi = (prob[k][:, col] > .5 for k in (BASE, "AN"))
            low, crossed = ~(lo | hi), lo != hi
            both = low[p, None] & low[None, n]
            moves = crossed[p, None] | crossed[None, n]
            row["decisions"] = [_counts(d[m]) for m in (both, moves, ~(both | moves))]
    return out


def _common(y, raw, a, b):
    """MI+/STTC- records can play either HYP role, but only the STTC negative role."""
    mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
    out = {}
    for role, sign in (("pos", h), ("neg", ~h)):
        take = mi & ~s & sign
        u = (_net(raw, a, b, HYP, take, ~s & ~h).sum(1) if role == "pos"
             else _net(raw, a, b, HYP, ~s & h, take).sum(0))
        v = _net(raw, a, b, STTC, s & mi, take).sum(0)
        for flag in (0, 1):
            sel = cd[take] == flag
            x, z = u[sel], v[sel]
            out[f"{role}_{flag}"] = [len(x), float(x.sum()/2), float(z.sum()/2),
                                      int(((x > 0) & (z > 0)).sum()),
                                      int(((x < 0) & (z < 0)).sum()), int((x*z < 0).sum())]
    return out


def _queue(y, raw, prob, tracked):
    mi, s, h = y[:, [MI, STTC, HYP]].T
    j, k, old, new = (prob[b][:, HYP] > .5 for b in ("J", "K", BASE, "AN"))
    out = {}
    for label, mask in (("new_fn", j & ~k), ("recovered_fn", ~j & k)):
        q = mask & ~s & h
        ref = tracked[label]
        if (int(q.sum()) != ref["n"] or
                any(int((q & (prob[b][:, HYP] > .5)).sum()) != ref[b]["tp"]
                    for b in (BASE, *ARMS))):
            raise ValueError("J/K cohort changed")
        cells = out[label] = {}
        for state in ("00", "01", "10", "11"):
            pos = q & (old == (state[0] == "1")) & (new == (state[1] == "1"))
            row = cells[state] = dict(n=int(pos.sum()))
            for name, col, p, n in (("no_sttc", HYP, pos, ~s & ~h),
                                    ("with_sttc", HYP, pos, s & ~h),
                                    ("as_negative", STTC, mi & s, mi & pos)):
                d = _net(raw, BASE, "AN", col, p, n)
                row[name] = [d.size, *_counts(d), *_counts(_net(raw, "AN", "ANq", col, p, n))]
    return out


def audit():
    transport.locked()
    steady.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    prev = _read("am_threshold")["folds"]
    cases = _read("transport_cases")
    y_all, fold = index()
    rows = []
    for i in FOLDS:
        names = ("AC", "ALsame", "AJ", "J", "K", BASE, *ARMS)
        raw, prob, cut = [dict(zip(names, part, strict=True))
                          for part in zip(*(_arm(k, i) for k in names), strict=True)]
        for a, b in zip(_arm("AJsame", i), (raw, prob, cut), strict=True):
            if not np.array_equal(a, b["ALsame"]):
                raise ValueError("Changed common head")
        y = y_all[fold == i].astype(bool)
        mi, s, cd, h = y[:, [MI, STTC, CD, HYP]].T
        groups = {}
        for tag, col, p, n in ((H, HYP, h & ~s, ~h & ~s), (S, STTC, s & mi, ~s & mi),
                               (SPECIAL, HYP, h & ~s & ~mi & cd, ~h & ~s)):
            single = y[:, 0] & (y.sum(1) == 1) if col == HYP else None
            g = groups[tag] = _group(raw, prob, cut, col, p, n, mi & ~s, single,
                                      prev[i]["groups"][tag])
            if tag != SPECIAL:
                ref = cases["groups"][tag]["folds"][i]["arms"]
                for name in ARMS:
                    r = ref[name]["vs"][BASE]
                    if (g["all"]["arms"][name] != [r["fixed"], r["introduced"]] or
                            g["corners"][name][-1] != [ref[name]["fn"], ref[name]["fp"]]):
                        raise ValueError("AN ranking or calibration drift")
        rows.append(dict(groups=groups, full=_common(y, raw, BASE, "AN"),
                         drop_r=_common(y, raw, "AN", "ANq"),
                         queue=_queue(y, raw, prob, cases["tracked"]["folds"][i])))
    return dict(folds=rows, definitions=dict(
        source="Grouped fit, half ties, counts within folds. AJ pools frozen as in am_threshold.",
        arms="Fixed and added vs ANbase. Full: AN vs ANbase. Drop_r: ANq vs AN.",
        corners="FN/FP for base, score only, cut only, both. Strict probability > .5.",
        extremes="Positive then negative. Counts gaining, losing, max gain and min net. "
                 "Worst endpoint per side (first in row order on ties), paired intersection, "
                 "net after excluding the union. No refitting.",
        decisions="Full fixed and added: both always low, either crosses, rest.",
        shared="MI+ STTC-. by_shared nets in positive/negative bits 00 01 10 11. "
               "pos/neg denotes HYP role, suffix CD bit. Count, HYP net, STTC net, "
               "both gain, both lose, opposite. Do not add HYP roles.",
        queue="J/K HYP hits 10 or 01 without STTC, then ANbase/AN hit bits. "
              "Pairs, full fixed/added, drop_r fixed/added."))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("an_threshold", audit())
