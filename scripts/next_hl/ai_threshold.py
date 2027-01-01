"""AI grouped-fit audit. Keep the same low-score pairs and shared records for both baselines."""

from itertools import product

import numpy as np

from . import af_threshold as th, bend, observe
from .ag_threshold import CD, HYP, MI, STTC
from .c_cube import publish
from .metrics import _groups
from .order_ledger import _read
from .split import FOLDS

ARMS = ("AC", "AIsame", "AI")
GROUPS = ("HYP", "HYP_no_STTC", "HYP_with_STTC", "HYP_CD", "STTC", "STTC_MI")


def _loss(x, y):
    """Twice the raw pair loss. Row is always the positive."""
    d = x[:, None] - y
    return (d < 0).astype(np.int8) + (d <= 0)


def _pair_cell(raw, prob, pos, neg, base):
    x, y = raw[:, pos, HYP], raw[:, neg, HYP]
    old, new = _loss(x[base], y[base]), _loss(x[2], y[2])
    d = (old - new) / 2
    # Cross-head scores are descriptive counterfactuals, never predictions.
    own = (old - _loss(x[2], y[base]) + _loss(x[base], y[2]) - new) / 4
    low = (prob[:, :, HYP] <= .5).all(0)
    tiny = low[pos] & (prob[1, pos, HYP] <= .05)
    select = np.ix_(tiny, low[neg])
    z = d[select]
    net, tail = d.sum(1), z.sum(1)
    return dict(positive=len(net), negative=d.shape[1], pairs=d.size,
                fixed=float(np.maximum(d, 0).sum()), introduced=float(np.maximum(-d, 0).sum()),
                net=float(net.sum()), positive_effect=float(own.sum()),
                better=int((net > 0).sum()), worse=int((net < 0).sum()),
                low=float(d[np.ix_(low[pos], low[neg])].sum()),
                tiny_n=len(tail), tiny_pairs=z.size, tiny_net=float(tail.sum()),
                tiny_fixed=float(np.maximum(z, 0).sum()), tiny_positive_effect=float(own[select].sum()),
                tiny_best=float(tail.max(initial=0)), tiny_worst=float(tail.min(initial=0))), net


def _overlap(h, s):
    """Same record in two tasks, never cross-multiply their pair denominators."""
    if h.shape != s.shape:
        raise ValueError("Mismatched endpoint shapes")
    code = ((np.sign(h) + 1) * 3 + np.sign(s) + 1).astype(int)
    def table(weights):
        return np.bincount(code, weights, minlength=9).reshape(3, 3).tolist()
    return dict(n=table(None), hyp=table(h), sttc=table(s))


def _strata(labels, raw, prob, base):
    """Split HYP positives by S/M/C, negatives by S. Same order for STTC roles."""
    mi, s, cd, h = labels[:, [MI, STTC, CD, HYP]].T
    cells, both = {}, {}
    for a, m, c in product((0, 1), repeat=3):
        key = f"{a}{m}{c}"
        pos = h & (s == a) & (mi == m) & (cd == c)
        h_net = []
        for b in (0, 1):
            neg = ~h & (s == b)
            row, net = _pair_cell(raw, prob, pos, neg, base)
            cells[key + str(b)] = row
            h_net.append(net)
        if m:
            # With STTC, this record is a positive. Without it, this record is a negative.
            x, y = raw[:, pos, STTC], raw[:, mi & (s != a), STTC]
            def loss(k):
                return _loss(x[k], y[k]) if a else _loss(y[k], x[k]).T
            s_net = (loss(base) - loss(2)).sum(1) / 2
            both[key] = dict(sttc_opponents=y.shape[1], by_sttc=_overlap(h_net[a], s_net),
                             full_hyp=_overlap(h_net[0] + h_net[1], s_net))
    return cells, both


def _sttc_cells(labels, raw, base):
    """Disjoint STTC-MI pairs. Shared HYP-positive records can occur on either or both sides."""
    mi, s, h = labels[:, [MI, STTC, HYP]].T
    cells = {}
    for a, b in product((0, 1), repeat=2):
        pos, neg = mi & s & (h == a), mi & ~s & (h == b)
        x, y = raw[:, pos, STTC], raw[:, neg, STTC]
        d = (_loss(x[base], y[base]) - _loss(x[2], y[2])) / 2
        cells[f"{a}{b}"] = dict(positive=d.shape[0], negative=d.shape[1], pairs=d.size,
                                 fixed=float(np.maximum(d, 0).sum()),
                                 introduced=float(np.maximum(-d, 0).sum()), net=float(d.sum()))
    return cells


def _group(labels, raw, cuts, group, base, ref):
    masks = _groups(labels)
    masks["HYP_with_STTC"] = ("HYP", labels[:, STTC])
    target, keep = masks.get(group, (group, np.ones(len(labels), bool)))
    j = th.CLASSES.index(target)
    truth = labels[keep, j]
    row = th._account(truth, raw[[base, 2]][:, keep, j], cuts[[base, 2], j])
    if ref:
        for name, corner in ((ARMS[base], "old"), ("AI", "new")):
            for key in ("fn", "fp"):
                if row["corners"][corner][key] != ref["arms"][name][key]:
                    raise ValueError("Changed decision errors")
        if ref["pairs"] != int(truth.sum() * (~truth).sum()):
            raise ValueError("Changed support")
        for key, name in (("fixed", ARMS[base]), ("introduced", "AI")):
            if np.sum(row[key]) + np.sum(row["shared"]) != ref["arms"][name]["loss"]:
                raise ValueError("Changed rank loss")
    return row


def _reduce(rows):
    out = []
    for row in rows:
        pos, neg = [sum(v["n"] for v in row[k].values()) for k in ("positive", "negative")]
        out.append(dict(positive=pos, negative=neg, pairs=pos*neg, cuts=row["cuts"],
                        corners=row["corners"]))
    return dict(folds=out, summary=th.summarize(rows))


def audit():
    bend.locked()
    ref = _read("bend_cases")
    y, fold = observe.index()
    result = {}
    for base, name in enumerate(ARMS[:2]):
        groups, cells, both, sttc = {g: [] for g in GROUPS}, [], [], []
        for i in FOLDS:
            labels = y[fold == i].astype(bool)
            raw, prob, cuts = [np.stack(v) for v in zip(*(th._arm(k, i) for k in ARMS), strict=True)]
            for g in GROUPS:
                expected = ref["groups"][g]["folds"][i] if g in ref["groups"] else None
                groups[g].append(_group(labels, raw, cuts, g, base, expected))
            rows, joint = _strata(labels, raw, prob, base)
            panel = _sttc_cells(labels, raw, base)
            for k, row in rows.items():
                if k[0] == k[-1] == "0":
                    check = ref["hyp_no_sttc_by_positive"][k[1:3]]["folds"][i]
                    if (row["pairs"] != check["pairs"] or any(row[v] != check["vs"][name][v]
                            for v in ("fixed", "introduced", "net"))):
                        raise ValueError("Changed HYP stratum")
            for field in ("fixed", "introduced"):
                if sum(r[field] for r in rows.values()) != np.sum(groups["HYP"][-1][field]):
                    raise ValueError("HYP cells do not reconstruct aggregate changes")
                if sum(r[field] for r in panel.values()) != np.sum(groups["STTC_MI"][-1][field]):
                    raise ValueError("STTC cells do not reconstruct aggregate changes")
            cells.append(rows)
            both.append(joint)
            sttc.append(panel)
        result[name] = dict(groups={k: _reduce(v) for k, v in groups.items()},
                            cells=cells, roles=both, sttc_mi=sttc)
    return dict(to="AI", comparisons=result, definitions=dict(
        groups="Strict p > .5. Low/high under both compared heads. Effects are signed error changes.",
        sttc_mi="STTC pairs with MI on both sides. Key: positive HYP, negative HYP.",
        cells="HYP pair key: positive STTC, MI, CD, negative STTC. Low requires both endpoints "
              "at or below .5 across AC, AIsame, AI. Tiny also requires positive AIsame <= .05. "
              "Net repairs count ties by half. Positive effect averages both replacement orders.",
        roles="Key: STTC, MI, CD for the same HYP positives with MI. HYP opponents match STTC "
              "in by_sttc, unrestricted in full_hyp. STTC opponents have MI and opposite STTC. "
              "Rows/columns are signs (-,0,+) of HYP/STTC net repairs per shared record."))


if __name__ == "__main__":
    publish("ai_threshold", audit())
