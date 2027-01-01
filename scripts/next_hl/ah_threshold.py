"""Compare AH directions at the same held-out endpoints, without fitting a model."""

from collections import Counter

import numpy as np

from . import af_threshold as th, lag, observe
from .ag_threshold import CD, GROUPS, HYP, MI, STTC, _cohorts
from .c_cube import publish
from .metrics import _groups
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS

ARMS = ("AC", "AHsame", "AHrev", "AH", "AHjump", "AHq", "AHr")
COMPARISONS = ((2, 3), (1, 3), (1, 2), (0, 3))


def _net(x):
    return float(x.sum())


def _distribution(x):
    """Concentration of signed net repairs. No pair-level inference."""
    return dict(n=len(x), better=int((x > 0).sum()), worse=int((x < 0).sum()),
                gain=_net(x[x > 0]), damage=_net(x[x < 0]),
                highest=float(x.max(initial=0)), lowest=float(x.min(initial=0)),
                net=_net(x))


def _deltas(pos, neg):
    """First axis in both arrays is head. The index axes stay in original order."""
    def loss(a, b):
        diff = a[:, None] - b
        return (diff < 0).astype(np.int8) + (diff <= 0)
    return (loss(pos[0], neg[0]) - loss(pos[1], neg[1])) / 2


def _endpoints(labels, scores, p, group):
    label, keep = _groups(labels).get(group, (group, np.ones(len(labels), bool)))
    j = th.CLASSES.index(label)
    pos, neg = keep & labels[:, j], keep & ~labels[:, j]
    d = _deltas(scores[2:4, pos, j], scores[2:4, neg, j])
    # Fixed baseline bins so swapping the time direction never changes eligibility.
    low = (p[2:4, :, j] <= .5).all(0)
    extreme = low[pos] & (p[1, pos, j] <= .05)
    parts = {"all": np.ones(len(d), bool)}
    if group == "HYP_no_STTC":
        for mi in (0, 1):
            for cd in (0, 1):
                parts[f"mi{mi}_cd{cd}"] = (labels[pos, MI] == mi) & (labels[pos, CD] == cd)
    out = {}
    for key, take in parts.items():
        x = d[take]
        z = d[take & extreme][:, low[neg]]
        out[key] = dict(positive=_distribution(x.sum(1)), negative=_distribution(x.sum(0)),
                        extreme=_distribution(z.sum(1)), pairs=x.size, low_pairs=z.size,
                        selected_positive_score="AHsame <= .05")
    return out, d.sum(1), d.sum(0)


def _compare(labels, raw, prob, cuts, group, a, b, panel, i, names):
    label, keep = _groups(labels).get(group, (group, np.ones(len(labels), bool)))
    j = th.CLASSES.index(label)
    truth = labels[keep, j]
    scores = raw[[a, b]][:, keep, j]
    row = th._account(truth, scores, cuts[[a, b], j])
    ref, hist = panel["folds"][i], panel["patterns"][i]
    old, new = [names.index(ARMS[k]) for k in (a, b)]

    def count(key, pattern):
        return sum(n for bits, n in hist[key].items() if bits[old]+bits[new] == pattern)
    for col, bits in (("fixed", "10"), ("introduced", "01"), ("shared", "11")):
        if np.sum(row[col]) != count("rank2", bits) / 2:
            raise ValueError("AH pair bitmap mismatch")
    for side, key, codes in (("positive", "fn", ("11", "10", "01", "00")),
                             ("negative", "fp", ("00", "01", "10", "11"))):
        # Threshold histograms may omit records that no arm misclassified.
        for state, bits in zip(th.STATES, codes, strict=True):
            if bits != "00" and row[side][state]["n"] != count(key, bits):
                raise ValueError("AH decision bitmap mismatch")
        if sum(v["n"] for v in row[side].values()) != ref[side]:
            raise ValueError("AH support mismatch")
    for corner, k in (("old", a), ("new", b)):
        if any(v != ref["arms"][ARMS[k]][key] for key, v in row["corners"][corner].items()):
            raise ValueError("AH threshold mismatch")
    return row


def _roles(labels, h, s):
    hm = labels[~labels[:, STTC] & labels[:, HYP], MI]
    sm = labels[labels[:, MI] & ~labels[:, STTC], HYP]
    cd = labels[labels[:, MI] & ~labels[:, STTC] & labels[:, HYP], CD]
    if not (hm.sum() == sm.sum() == len(cd)):
        raise ValueError("Nonmatching dual-role support")

    def stats(mask):
        x, y = h[hm][mask], s[sm][mask]
        code = (np.sign(x)+1)*3 + np.sign(y)+1
        return dict(hyp=_distribution(x), sttc=_distribution(y),
                    signs=np.bincount(code.astype(int), minlength=9).reshape(3, 3).tolist())
    return dict(cd=stats(cd), no_cd=stats(~cd))


def audit():
    lag.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    ref = _read("lag_cases")
    y, fold = observe.index()
    groups, roles, tracked = {}, [], []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, prob, cuts = [np.stack(v) for v in zip(*(th._arm(k, i) for k in ARMS), strict=True)]
        joint = _cohorts(labels, prob, *(th._arm(k, i)[1][:, HYP] > .5 for k in ("J", "K")))
        for key, hist in joint.items():
            expected = Counter()
            for bits, n in ref["tracked"]["patterns"][i][key].items():
                expected["".join("1" if bits[ref["models"].index(k)] == "0" else "0" for k in ARMS)] += n
            if hist != dict(expected):
                raise ValueError("AH historical cohort drift")
        tracked.append(joint)
        endpoints = {}
        for name in GROUPS:
            panel = ref["groups"][name]
            g = groups.setdefault(name, dict(endpoints=[], comparisons={}))
            for a, b in COMPARISONS:
                key = ARMS[a] + "_to_" + ARMS[b]
                rows = g["comparisons"].setdefault(key, dict(folds=[]))["folds"]
                rows.append(_compare(labels, raw, prob, cuts, name, a, b, panel, i, ref["models"]))
            e, pos, neg = _endpoints(labels, raw, prob, name)
            if _net(pos) != _net(neg) or _net(pos) != th.summarize(
                    g["comparisons"]["AHrev_to_AH"]["folds"][-1:])["all"]["net"][0]:
                raise ValueError("Endpoint net mismatch")
            endpoints[name] = pos, neg
            g["endpoints"].append(e)
        roles.append(_roles(labels, endpoints["HYP_no_STTC"][0], endpoints["STTC_MI"][1]))
    for g in groups.values():
        for section in g["comparisons"].values():
            rows = section["folds"]
            section["summary"] = th.summarize(rows)
            section["corners"] = {k: [sum(r["corners"][k][f] for r in rows) for f in ("fn", "fp")]
                                  for k in rows[0]["corners"]}
            # Retain only aggregate threshold states and all five raw cut pairs.
            section["folds"] = [{k: row[k] for k in ("cuts", "corners")} for row in rows]
    return dict(arms=list(ARMS), tracked=tracked, roles=roles, groups=groups,
                definitions="Detection bits p>0.5. Corners [FN, FP]. Endpoints and roles: AHrev to AH. "
                            "Signs HYP rows STTC columns (-,0,+). Extreme: both low under both "
                            "directions, positive AHsame <=5%. Within-fold pair losses count ties by half.")


if __name__ == "__main__":
    publish("ah_threshold", audit())
