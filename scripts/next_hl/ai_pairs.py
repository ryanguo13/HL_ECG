"""Group-fit ranking intersections from AIsame, with matched negative controls."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import af_pairs, ag_pairs, ah_pairs, bend, bend_cases, lag
from .ae_matched import _triples
from .ae_pairs import GROUPS, TYPES, _check_shared, _describe, _select, _shared
from .alignment_overlap import _project
from .bend_cases import CLASSES
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .order_ledger import _read
from .split import FOLDS


# The nine-slot AG codec treats slot zero as the reference throughout.
ARMS = ("AIsame", "AI", "AIshift", "AIsym", "AH", "AHrev", "AC", "AIq", "AIr")
CURRENT = (*ARMS[:4], *ARMS[6:])
TRACK = {"common": "111*****", "back": "111**1**", "new": "111000**",
         "single": "11100000", "AI": "1*******"}
FOCUS = ag_pairs.FOCUS
META = dict(
    split="fit", arms=list(ARMS), types=TYPES, rank2=ag_pairs.META["rank2"],
    patterns=TRACK, positive_focus=FOCUS, endpoints=ag_pairs.META["endpoints"],
    bits="Flip relative to AIsame in remaining arm order. * permits either.",
    shared="Common changes among STTC_MI negatives and HYP_no_STTC positives. "
           "Touched in both, net ++,+-,-+,--, net half-units in each task on shared records.",
    matching="Within fold, fixed positive, identical five negative labels. Use only first "
             "four heads for strict selection. Joint repair or loss vs unanimous same-side "
             "control with closest AIsame margin. Bracket minimizes maximum absolute margin "
             "then sum for unanimous right vs wrong. One per positive then require margin "
             "ratio <= 2. Negative support per side and union. Signed margin sums and "
             "half-unit flips vs AIsame across all nine heads.")


def summary(report, group, pattern="111*****", positive="***", negative="***"):
    """A selector's net divided by the full cell or group denominator in each fold."""
    if "1" not in pattern:
        raise ValueError("Specify at least one flip")
    return ag_pairs.summary(report, group, pattern, positive, negative)


def _matched(labels, raw, group):
    target, pattern = GROUPS[group]
    c = CLASSES.index(target)
    use = np.ones(len(labels), bool)
    if pattern != "***":
        use = bend_cases._masks(labels)[group][1]
    neg = np.flatnonzero(use & ~labels[:, c])
    exact = labels[neg] @ (1 << np.arange(5))
    ref = raw[:4]
    triples = dict(repair=[], loss=[])
    for p in np.flatnonzero(use & labels[:, c]):
        gap = ref[:, p, None] - ref[:, neg]
        for key, sign in (("repair", -1), ("loss", 1)):
            same = sign*gap[0] > 0
            stable = same & (sign*gap[1:] > 0).all(0)
            options = []
            for a in np.flatnonzero(same & (sign*gap[1:] < 0).all(0)):
                pool = np.flatnonzero(stable & (exact == exact[a]))
                if pool.size:
                    d = np.abs(gap[0, pool]-gap[0, a])
                    j = d.argmin()
                    options.append((d[j], neg[a], neg[pool[j]]))
            if options:
                triples[key].append((p, *min(options)[1:]))
    triples["bracket"] = _triples(labels, c, ref, use)
    out = {}
    for key, rows in triples.items():
        m = af_pairs._match(rows, raw)
        p, a, b = np.asarray(rows, int).reshape(-1, 3).T
        gap = np.stack([raw[:, p]-raw[:, n] for n in (a, b)])
        distance = np.abs(gap[:, 0])
        keep = distance.max(0) <= 2*distance.min(0)
        cost = (gap < 0).astype(int) + (gap <= 0)
        m["flips2"] = np.abs(cost-cost[:, :1])[:, :, keep].sum(2).tolist()
        out[key] = m
    return out


def _endpoints(events, kind, positive, negative):
    p, n, code = events
    use = _select(positive)[kind[p]] & _select(negative)[kind[n]]
    out = {}
    for name, pattern in TRACK.items():
        hit = use & af_pairs._mask(pattern, 8)[ag_pairs.FLIPS[code]]
        counts = [np.column_stack([np.bincount(side[hit & wrong[code]], minlength=len(kind))
                                   for wrong in (ag_pairs.AC_WRONG, ~ag_pairs.AC_WRONG)])
                  for side in (p, n)]
        out[name] = [_describe(v) for v in counts]
        if name == "common":
            shared = counts
    return out, shared


def _fold(labels, raw, i):
    row = dict(outer=i, matched={}, endpoints={})
    shared = {}
    for target in TYPES:
        scores = raw[:, :, CLASSES.index(target)]
        row[target], events, kind = ag_pairs._panel(labels, scores, target)
        for group in ah_pairs.TASKS:
            if GROUPS[group][0] == target:
                row["matched"][group] = _matched(labels, scores, group)
        for name, positive in FOCUS.items():
            group = "STTC_MI" if name == "STTC_MI" else "HYP_no_STTC"
            if GROUPS[group][0] == target:
                row["endpoints"][name], shared[name] = _endpoints(
                    events, kind, positive, GROUPS[group][1])
    row["shared"] = _shared(shared["STTC_MI"][1], shared["HYP_no_STTC"][0])
    return row


def _check_matches(matches, hist, sizes):
    if set(matches) != {"repair", "loss", "bracket"}:
        raise ValueError("Missing comparison")
    for key, m in matches.items():
        a, b, union = m["negatives"]
        eligible, n = m["eligible"], m["n"]
        gaps, flips = (np.asarray(m[k]) for k in ("sums", "flips2"))
        if (any(type(v) != int for v in (a, b, union, eligible, n))
                or not 0 <= n <= eligible <= sizes[0] or not 0 <= min(a, b) <= max(a, b) <= n
                or not max(a, b) <= union <= min(a+b, sizes[1]) or n and min(a, b, union-1) < 1
                or gaps.shape != (2, 9) or flips.shape != gaps.shape or not np.isfinite(gaps).all()
                or not n and gaps.any() or flips.dtype.kind != "i" or flips.min() < 0
                or flips.max() > 2*n or flips[:, 0].any() or flips[1, :4].any()):
            raise ValueError("Inconsistent match support")
        bracket = key == "bracket"
        sign = {"repair": [-1, -1], "loss": [1, 1], "bracket": [1, -1]}[key]
        oriented = gaps[:, :4]*np.array(sign)[:, None]
        if not bracket:
            if 2*eligible > ag_pairs._mass(hist, TRACK["common"])[int(key == "loss")]:
                raise ValueError("Match count exceeds available reversals")
            oriented[0, 1:] *= -1
        if ((flips[0, 1:4] != (0 if bracket else 2*n)).any() or oriented.min() < 0
                or oriented[:, 0].max() > 2*oriented[:, 0].min()+2e-12):
            raise ValueError("Changed selection signs or margin ratio")


def _check_panel(panel, previous, source, target, i):
    h = ag_pairs._dense(panel)
    p, n, ties = (np.asarray(panel[k]) for k in ("positive", "negative", "ties"))
    if (any(panel[k] != previous[k] for k in ("positive", "negative"))
            or any(x.dtype.kind != "i" or x.min() < 0 for x in (p, n, ties))
            or ties.shape != (8, 8, 9) or np.any(ties > p[:, None, None]*n[None, :, None])
            or not np.array_equal(h.sum(2), 2*p[:, None]*n)):
        raise ValueError("Changed label cells, ties or denominator")
    old = ag_pairs._dense(previous)
    if (not np.array_equal(ah_pairs._projection(h, [0, 4, 5, 6]),
                           ah_pairs._projection(old, [0, 1, 2, 6]))
            or not np.array_equal(ties[:, :, [0, 4, 5, 6]],
                                  np.asarray(previous["ties"])[:, :, [0, 1, 2, 6]])):
        raise ValueError("Changed joint AH ranks")
    for group, (name, pattern) in GROUPS.items():
        if name != target:
            continue
        mask = _select(pattern)
        sub = np.ix_(mask, mask)
        part = source["groups"][group]["patterns"][i]
        hist = h[sub].sum((0, 1))
        joint = {f"{j:09b}": int(hist[j]) for j in np.flatnonzero(hist)}
        if (_project(joint, ARMS, CURRENT) != _project(part["rank2"], source["models"], CURRENT)
                or p[mask].sum() != part["positive"] or n[mask].sum() != part["negative"]
                or ties[sub].sum((0, 1))[[ARMS.index(k) for k in CURRENT]].tolist() !=
                [part["ties"][source["models"].index(k)] for k in CURRENT]):
            raise ValueError("Changed AI joint ranks or support")
    if target == "HYP":
        projected = ah_pairs._projection(h, [6, 0, 1])
        for k in range(4):
            expected = source["hyp_no_sttc_by_positive"][f"{k:02b}"]["folds"][i]
            if projected[k, :4].sum(0).tolist() != expected["rank2"]:
                raise ValueError("Different HYP stratum ranks")
    return h, p, n


def check_public(report):
    old, source = _read("ah_pairs"), _read("bend_cases")
    if (report["definitions"] != META or old["definitions"] != ah_pairs.META
            or source["models"] != list(bend_cases.MODELS)):
        raise ValueError("Wrong model order")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        previous = old["folds"][i]
        if (row["outer"] != i or previous["outer"] != i or set(row["matched"]) != set(ah_pairs.TASKS)
                or set(row["endpoints"]) != set(FOCUS)):
            raise ValueError("Wrong fold or tasks")
        for target in TYPES:
            h, p, n = _check_panel(row[target], previous[target], source, target, i)
            for group in ah_pairs.TASKS:
                if target != GROUPS[group][0]:
                    continue
                take = _select(GROUPS[group][1])
                _check_matches(row["matched"][group], h[np.ix_(take, take)].sum((0, 1)),
                               [p[take].sum(), n[take].sum()])
                for name, positive in FOCUS.items():
                    if group not in af_pairs.TYPES or not name.startswith(group):
                        continue
                    use = _select(positive)
                    hist = h[np.ix_(use, take)].sum((0, 1))
                    endpoint = row["endpoints"][name]
                    if set(endpoint) != set(TRACK):
                        raise ValueError("Missing endpoint contrast")
                    for key, pattern in TRACK.items():
                        mass = ag_pairs._mass(hist, pattern)
                        sizes = (p[use].sum(), n[take].sum())
                        for j, side in zip(range(2), endpoint[key], strict=True):
                            num, mixed, win, loss, fixed, added, lo, hi = side
                            bound = 2*sizes[1-j]
                            if (any(type(x) != int for x in side)
                                    or not 0 <= mixed <= num <= min(sizes[j], fixed+added)
                                    or min(win, loss) < 0 or not num-mixed <= win+loss <= num
                                    or [fixed, added] != mass
                                    or not -min(added, bound) <= lo <= 0 <= hi <= min(fixed, bound)
                                    or bool(loss) != (lo < 0) or bool(win) != (hi > 0)):
                                raise ValueError("Changed endpoint support or mass")
        _check_shared(row["shared"], row["endpoints"]["STTC_MI"]["common"][1],
                      row["endpoints"]["HYP_no_STTC"]["common"][0])


def analyze():
    locks = {**lag.locked(), **bend.locked()}
    labels, fold = index()
    rows = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        names = (*ARMS, "AHsame")
        if any(locks[k][i]["chosen"] != [10, 10] for k in names):
            raise ValueError("Changed grid")
        raw = _load(names, i, y.shape, locks)[0]
        if not np.array_equal(raw[0], raw[-1]):
            raise ValueError("Different AIsame and AHsame predictions")
        rows.append(_fold(y, raw[:-1], i))
    report = dict(definitions=META, folds=rows)
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ai_pairs", analyze())
