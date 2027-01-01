"""Same-pair AG audit on the locked grouped-fit scores, with AG-blind AF controls."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, alignment, orientation, transfer
from .ae_matched import _triples
from .ae_pairs import GROUPS, TYPES, _describe, _select
from .alignment_overlap import _project
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS
from .transfer_cases import CLASSES, _masks


ARMS = ("AC", "AE", "AF", "AG", "AGq", "AGr", "AGiso", "AGturn", "AGrank")
ALL = ARMS + af_pairs.ARMS[3:]
# Reuse AF's "first two agree, third reverses" selection with AC twice
# to get plain AC -> AG reversals. The other five AG arms restrict controls.
SELECT = {"AF": af_pairs.ARMS, "AG": ("AC", "AC", *ARMS[3:])}
TRACK = {"AG": "**1*****", "AG_only": "001*****", "AF_only": "01******",
         "AF_follow": "011*****", "AF_revert": "010*****",
         "AG_no_rank": "**1****0", "rank_no_AG": "**0****1",
         "AG_no_qr": "**100***", "AG_qr": "**111***", "AG_no_old_qr": "00100***",
         "AG_rank_no_iso": "**1**0*1"}
FOCUS = {"STTC_MI": "1**", "HYP_no_STTC": "0**",
         "HYP_no_STTC_no_MI_CD": "001", "HYP_no_STTC_MI_CD": "011"}
BITS = 1 << np.arange(8, -1, -1)
CODE = np.arange(512)
AC_WRONG = CODE >= 256
FLIPS = np.where(AC_WRONG, 511-CODE, CODE)
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, selectors=TRACK, positive_focus=FOCUS,
    rank2="Sparse flat indices and counts in an 8 x 8 x 512 array. Positive and negative "
          "companion labels, then error bits in arms order, MSB first. Shared <= and < layers.",
    selectors_order="Relative to AC, 1 reverses, 0 agrees, * unrestricted. Eight arms after AC.",
    endpoints="Positive then negative. Touched, both directions, net up, net down, fixed x2, "
              "introduced x2, minimum and maximum net x2 including zero. Both CD subgroups limit "
              "positives only, keeping all HYP negatives without STTC.",
    matched=dict(selection={k: list(v) for k, v in SELECT.items()}, columns=list(ALL),
                 rule="One fixed positive per comparison, identical five negative labels, strict "
                      "in selection heads. Same-side nearest AC gap or nearest unanimous bracket. "
                      "Require max absolute AC gap <= twice min after matching. Sums are signed "
                      "positive-minus-negative margins. Flips2 counts reversals vs AC in half units."))


def _dense(panel):
    slot, mass = map(np.asarray, panel["rank2"])
    if (slot.ndim != 1 or not slot.size or slot.shape != mass.shape
            or slot.dtype.kind != "i" or mass.dtype.kind != "i" or np.any(mass <= 0)
            or slot[0] < 0 or slot[-1] >= 8*8*512 or np.any(np.diff(slot) <= 0)):
        raise ValueError("Invalid sparse joint table")
    hist = np.zeros(8*8*512, dtype=np.int64)
    hist[slot] = mass
    return hist.reshape(8, 8, 512)


def _mass(hist, pattern):
    take = af_pairs._mask(pattern, 8)[FLIPS]
    return [int(hist[take & side].sum()) for side in (AC_WRONG, ~AC_WRONG)]


def summary(report, group, pattern=TRACK["AG"], positive="***", negative="***"):
    """Report selected AC reversals, within-cell change and contribution to group change."""
    target, common = GROUPS[group]
    mask = _select(common)
    sub = np.ix_(mask & _select(positive), mask & _select(negative))
    fixed, added, pairs, whole = [], [], [], []
    for row in report["folds"]:
        h = _dense(row[target])
        hist = h[sub].sum((0, 1))
        a, b = _mass(hist, pattern)
        fixed.append(a/2)
        added.append(b/2)
        pairs.append(int(hist.sum())//2)
        whole.append(int(h[np.ix_(mask, mask)].sum())//2)
    net = [a-b for a, b in zip(fixed, added, strict=True)]

    def mean(denom):
        if not all(denom):
            return None
        return float(sum(Fraction(x)/d for x, d in zip(net, denom, strict=True))/len(denom))

    return dict(fixed=fixed, added=added, net=net, pairs=pairs,
                delta=mean(pairs), contribution=mean(whole))


def _matched(labels, raw, group, selection):
    """Select on one generation, inspect all heads without reselecting the negative."""
    target, use = _masks(labels)[group]
    c = CLASSES.index(target)
    ref = raw[[ALL.index(k) for k in SELECT[selection]]]
    neg = np.flatnonzero(use & ~labels[:, c])
    exact = labels[neg] @ BITS[-5:]
    triples = dict(repair=[], loss=[])
    for p in np.flatnonzero(use & labels[:, c]):
        gap = (ref[:, p, None]-ref[:, neg]).T
        for items, pair in zip(triples.values(), af_pairs._controls(gap, exact), strict=True):
            if pair is not None:
                items.append((p, neg[pair[0]], neg[pair[1]]))
    triples["bracket"] = _triples(labels, c, ref, use)
    out = {}
    for key, items in triples.items():
        m = af_pairs._match(items, raw)
        p, a, b = np.asarray(items, int).reshape(-1, 3).T
        gaps = np.stack([raw[:, p]-raw[:, n] for n in (a, b)])
        distance = np.abs(gaps[:, 0])
        keep = distance.max(0) <= 2*distance.min(0)
        cost = (gaps < 0).astype(int) + (gaps <= 0)
        m["flips2"] = np.abs(cost-cost[:, :1])[:, :, keep].sum(2).tolist()
        out[key] = m
    return out


def _panel(labels, raw, target):
    if (labels.shape != (len(labels), 5) or labels.dtype != bool
            or raw.shape != (len(ARMS), len(labels)) or not np.isfinite(raw).all()):
        raise ValueError("Expected binary labels and finite aligned scores")
    truth = labels[:, CLASSES.index(target)]
    kind = labels[:, [CLASSES.index(k) for k in TYPES[target]]] @ np.array([4, 2, 1])
    p, n = np.flatnonzero(truth), np.flatnonzero(~truth)
    if not len(p) or not len(n):
        raise ValueError("Empty ranking support")
    hist = np.zeros(8*8*512, np.int64)
    ties = np.zeros((64, len(ARMS)), np.int64)
    events = []
    for start in range(0, len(p), 64):
        pos = p[start:start+64]
        cells = kind[pos, None]*8 + kind[n]
        a, b = raw.T[pos, None], raw.T[n]
        i, j, k = np.nonzero(a == b)
        np.add.at(ties, (cells[i, j], k), 1)
        for cmp in (np.less_equal, np.less):
            code = cmp(a, b) @ BITS
            hist += np.bincount((cells*512+code).ravel(), minlength=hist.size)
            i, j = np.nonzero(FLIPS[code])
            events.append(np.array([pos[i], n[j], code[i, j]]))
    where = np.flatnonzero(hist)
    panel = dict(positive=np.bincount(kind[p], minlength=8).tolist(),
                 negative=np.bincount(kind[n], minlength=8).tolist(),
                 ties=ties.reshape(8, 8, -1).tolist(), rank2=[where.tolist(), hist[where].tolist()])
    return panel, np.concatenate(events, axis=1), kind


def _endpoints(events, kind, pos_mask, neg_mask):
    p, n, code = events
    use = pos_mask[kind[p]] & neg_mask[kind[n]]
    p, n, code = events[:, use]
    out = {}
    for key, pattern in TRACK.items():
        take = af_pairs._mask(pattern, 8)[FLIPS[code]]
        out[key] = [_describe(np.column_stack([
            np.bincount(side[take & wrong[code]], minlength=len(kind))
            for wrong in (AC_WRONG, ~AC_WRONG)])) for side in (p, n)]
    return out


def _fold(labels, raw, outer):
    row = dict(outer=outer, endpoints={}, matched={})
    for target in TYPES:
        scores = raw[:, :, CLASSES.index(target)]
        row[target], events, kind = _panel(labels, scores[:len(ARMS)], target)
        for name, positive in FOCUS.items():
            group = "STTC_MI" if name == "STTC_MI" else "HYP_no_STTC"
            if GROUPS[group][0] != target:
                continue
            row["endpoints"][name] = _endpoints(events, kind, _select(positive), _select(GROUPS[group][1]))
            if group == name:
                row["matched"][name] = {arm: _matched(labels, scores, group, arm) for arm in SELECT}
    return row


def _check_matching(out, old, sizes, hist):
    if set(out) != set(SELECT):
        raise ValueError("Missing matched comparison")
    for arm, selection in SELECT.items():
        columns = [ALL.index(k) for k in selection]
        if set(out[arm]) != {"repair", "loss", "bracket"}:
            raise ValueError("Missing reversal or bracket")
        for key, m in out[arm].items():
            sizes2 = m["negatives"]
            n, eligible = m["n"], m["eligible"]
            sums, flips = np.asarray(m["sums"]), np.asarray(m["flips2"])
            a, b, union = sizes2
            if (not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                    or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                    or sums.shape != (2, len(ALL)) or sums.shape != flips.shape
                    or not np.isfinite(sums).all() or not n and sums.any()
                    or flips.dtype.kind != "i" or flips.min() < 0 or flips.max() > 2*n):
                raise ValueError("Invalid match support or margin")
            if arm == "AF":
                prior = {k: m[k] for k in ("eligible", "n", "negatives")}
                if dict(**prior, sums=sums[:, columns].tolist()) != old[key]:
                    raise ValueError("Changed AF matches")
            if key != "bracket":
                counts = _mass(hist, TRACK["AF_only" if arm == "AF" else "AG"])
                if eligible*2 > counts[int(key == "loss")]:
                    raise ValueError("More matched positives than reversals")
            both = np.array([1, -1] if key == "bracket" else [-1, -1] if key == "repair" else [1, 1])
            signed = sums[:, columns]*both[:, None]
            if (flips[1, columns].any() or flips[0, columns[:2]].any()
                    or (key == "bracket" and flips[0, columns].any())
                    or (key != "bracket" and flips[0, columns[2]] != 2*n)
                    or (signed[1] < 0).any() or (signed[0, :2] < 0).any()
                    or (key == "bracket" and (signed[0] < 0).any())
                    or (key != "bracket" and signed[0, 2] > 0)
                    or signed[:, 0].max() > 2*signed[:, 0].min()+2e-12):
                raise ValueError("Changed matched rank or distances")


def _check_endpoints(rows, hist, sizes):
    if set(rows) != set(TRACK):
        raise ValueError("Missing endpoint contrast")
    for key, sides in rows.items():
        counts = _mass(hist, TRACK[key])
        for side, r in zip(range(2), sides, strict=True):
            num, mixed, win, loss, fixed, added, lo, hi = r
            if (any(type(x) != int for x in r) or min(win, loss) < 0
                    or not 0 <= mixed <= num <= min(sizes[side], fixed+added)
                    or not num-mixed <= win+loss <= num or [fixed, added] != counts
                    or not -min(added, 2*sizes[1-side]) <= lo <= 0 <= hi <= min(fixed, 2*sizes[1-side])
                    or (lo < 0) != bool(loss) or (hi > 0) != bool(win)):
                raise ValueError("Invalid endpoint support or totals")


def check_public(report):
    """Join each release on its actual subset of arms, labels, folds and half-loss bits."""
    previous, ae, old_joint = (_read(k) for k in ("af_pairs", "ae_pairs", "alignment_overlap"))
    sources = [_read(k + "_cases") for k in ("transfer", "alignment", "orientation")]
    if report["definitions"] != META:
        raise ValueError("Different AG pair definitions")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        if (row["outer"] != i or set(row["endpoints"]) != set(FOCUS)
                or set(row["matched"]) != set(af_pairs.TYPES)):
            raise ValueError("Changed folds or focus groups")
        for target in TYPES:
            panel = row[target]
            p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
            h = _dense(panel)
            if (any(v.dtype.kind != "i" or v.min() < 0 for v in (p, n, ties))
                    or ties.shape != h.shape[:2]+(len(ARMS),)
                    or any(panel[k] != ae["folds"][i][target][k] for k in ("positive", "negative"))
                    or np.any(ties > p[:, None, None]*n[None, :, None])
                    or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
                raise ValueError("Changed label cells, ties or denominators")
            for group, (name, pattern) in GROUPS.items():
                if name != target:
                    continue
                mask = _select(pattern)
                sub = np.ix_(mask, mask)
                hist = h[sub].sum((0, 1))
                joint = {f"{j:09b}": int(hist[j]) for j in np.flatnonzero(hist)}
                prior = old_joint["groups"][group]["rank2"][i]
                if _project(joint, ARMS, ARMS[:3]) != _project(prior, old_joint["arms"], ARMS[:3]):
                    raise ValueError("Changed AC, AE, AF joint ranks")
                for source in sources:
                    models = source["models"]
                    part = source["groups"][group]["patterns"][i]
                    subset = [k for k in ARMS if k in models]
                    if (_project(joint, ARMS, subset) != _project(part["rank2"], models, subset)
                            or p[mask].sum() != part["positive"] or n[mask].sum() != part["negative"]
                            or ties[sub].sum((0, 1))[[ARMS.index(k) for k in subset]].tolist()
                            != [part["ties"][models.index(k)] for k in subset]):
                        raise ValueError("Changed public half-loss patterns, support or ties")
                if group in af_pairs.TYPES:
                    old = previous["folds"][i][group]
                    expected = np.asarray(old["rank2"]).reshape(4, 4, 8, 32).sum(3)
                    if not np.array_equal(h[sub].reshape(4, 4, 8, 64).sum(3), expected):
                        raise ValueError("Changed typed AC, AE, AF joint ranks")
                    _check_matching(row["matched"][group], old["matched"], [p[mask].sum(), n[mask].sum()], hist)
                    for key, pos in FOCUS.items():
                        if key.startswith(group):
                            take = _select(pos)
                            _check_endpoints(row["endpoints"][key], h[np.ix_(take, mask)].sum((0, 1)),
                                             [p[take].sum(), n[mask].sum()])
                    if row["endpoints"][group]["AF_only"] != old["endpoints"]["*****"]:
                        raise ValueError("Changed AF reversal endpoints")


def analyze():
    locks = {**orientation.locked(), **alignment.locked(), **transfer.locked()}
    y, fold = index()
    rows = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        if any(locks[k][i]["chosen"] != [10, 10] for k in ALL):
            raise ValueError("Changed inner selection")
        rows.append(_fold(labels, _load(ALL, i, labels.shape, locks)[0], i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ag_pairs", analyze())
