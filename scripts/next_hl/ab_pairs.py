"""Grouped fit only. Intersect AB changes before counting repairs and regressions."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np

from . import direction, direction_cases
from .aa_endpoints import NEG, POS, SIDES, VIEWS, _labels
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .observe import index
from .occupancy_sensitivity import _endpoint
from .order_ledger import _read
from .split import FOLDS
from .trajectory_pairs import _sum_counts

ARMS = ("ABoff", "AB", "ABs", "ABpool", "ABabs")
CHECKS = {"MI": "MI", "MI_only": "MI_only", "MI_norm": "MI_norm",
          "only/hyp": "MI_only_HYP_neg", "other/rest": "MI_other_rest"}
BITS = tuple(product((0, 1), repeat=len(ARMS)))


def _cell(pos, neg):
    """The first half charges ties as errors, the second as correct."""
    a, b = pos[:, :, None], neg[:, None, :]
    counts = _histogram(a <= b) + _histogram(a < b)
    return dict(rank2=counts.tolist(), ties=(a == b).sum((1, 2)).tolist())


def _partition(y, raw):
    pos, neg = _labels(y)
    if raw.shape != (len(ARMS), len(y)) or not np.isfinite(raw).all():
        raise ValueError("Expected aligned finite MI scores")
    if (pos["other"] & ~y[:, 2:].any(axis=1)).any():
        raise ValueError("MI plus NORM alone falls outside the two positive groups")
    cells = {p + "/" + n: _cell(raw[:, a], raw[:, b])
             for p, a in pos.items() for n, b in neg.items()}

    # Separate rank-counting algorithm for the original ABoff -> AB contrast.
    # A fixed positive has the same position in all three filtered arrays.
    def incident(b):
        use = pos["only"] | b
        truth = pos["only"][use]
        old, new = (_endpoint(truth, score[use]) for score in raw[:2])
        return (old - new)[truth], (old - new)[~truth]

    def hist(values):
        return {str(k): v for k, v in sorted(Counter(values.tolist()).items())}

    hyp = incident(neg["hyp"])
    norm = incident(neg["norm"])[0]
    abnormal = incident(neg["hyp"] | neg["rest"])[0]
    joint = {}
    for i, j in product((-1, 0, 1), repeat=2):
        mask = (np.sign(norm) == i) & (np.sign(abnormal) == j)
        joint["-0+"[i+1] + "-0+"[j+1]] = dict(
            n=int(mask.sum()), norm=int(norm[mask].sum()) / 2, abnormal=int(abnormal[mask].sum()) / 2)
    return dict(positive={k: int(v.sum()) for k, v in pos.items()},
                negative={k: int(v.sum()) for k, v in neg.items()},
                mi_with_norm=int((y[:, 0] & y[:, 1]).sum()), cells=cells, joint=joint,
                hyp_hist2={s: hist(v) for s, v in zip(SIDES, hyp, strict=True)})


def _row(part, name):
    pp, nn = VIEWS[name]
    positive = sum(part["positive"][p] for p in pp)
    negative = sum(part["negative"][n] for n in nn)
    if min(positive, negative) < 1:
        raise ValueError("Empty MI cell")
    cells = [part["cells"][p + "/" + n] for p, n in product(pp, nn)]
    pairs = positive * negative
    values = {}
    for field, size in (("rank2", len(BITS)), ("ties", len(ARMS))):
        rows = np.asarray([cell[field] for cell in cells])
        if (rows.shape != (len(cells), size) or rows.dtype.kind not in "iu"
                or np.any(rows < 0) or np.any(rows > 2 * pairs)):
            raise ValueError("Invalid half-pair counts")
        values[field] = rows.sum(axis=0).tolist()
    rank = values["rank2"]
    if sum(rank) != pairs * 2:
        raise ValueError("Half-pairs disagree with cell support")
    for j, t in enumerate(values["ties"]):
        loss = sum(n for bits, n in zip(BITS, rank, strict=True) if bits[j])
        if t > min(loss, 2 * pairs - loss) or (loss - t) % 2:
            raise ValueError("Inconsistent ties")
    return dict(positive=positive, negative=negative, pairs=pairs, **values)


def _project(pattern, models):
    """Marginalize the published eleven-arm error mask to the five audited bits."""
    indices = [models.index(k) for k in ARMS]
    rank = [0] * len(BITS)
    for bits, count in pattern["rank2"].items():
        rank[int("".join(bits[i] for i in indices), 2)] += count
    a, b = pattern["positive"], pattern["negative"]
    return dict(positive=a, negative=b, pairs=a*b, rank2=rank, ties=[pattern["ties"][i] for i in indices])


def _contrast(rank, base, targets):
    """Exact, disjoint flip masks. A common change can also undo the AB edit."""
    counts = {format(mask, f"0{len(targets)}b"): [0, 0, 0, 0]
              for mask in range(1, 1 << len(targets))}
    same = [0, 0]
    for bits, n in zip(BITS, rank, strict=True):
        wrong = bits[base]
        flipped = "".join(str(wrong ^ bits[j]) for j in targets)
        if flipped not in counts:
            same[wrong] += n
            continue
        counts[flipped][1 - wrong] += n
        if wrong != bits[0]:
            counts[flipped][3 - wrong] += n
    masks = {}
    for key, (fixed, added, undo_added, undo_fixed) in counts.items():
        row = dict(fixed=fixed / 2, introduced=added / 2, net=(fixed - added) / 2)
        if base:
            row.update(undo_added=undo_added / 2, undo_fixed=undo_fixed / 2)
        masks[key] = row
    return dict(masks=masks, all_correct=same[0] / 2, all_wrong=same[1] / 2)


def _summary(rows, mi_pairs):
    rank = [sum(v) for v in zip(*(r["rank2"] for r in rows), strict=True)]
    off = _contrast(rank, 0, (1, 2, 3, 4))
    masks = off["masks"]
    arms = {}
    for j, key in enumerate(ARMS[1:]):
        groups = [v for bits, v in masks.items() if bits[j] == "1"]
        retained = [v for bits, v in masks.items() if bits[j] == bits[0] == "1"]
        totals = _sum_counts(groups)
        net2 = [sum((b[0] - b[j+1]) * n for b, n in zip(BITS, r["rank2"], strict=True)) for r in rows]
        if sum(net2) != 2 * totals["net"]:
            raise ValueError("Joint changes do not restore marginal gain")

        def mean(dens):
            return float(sum(Fraction(n, 2*d) for n, d in zip(net2, dens, strict=True)) / len(rows))

        arms[key] = dict(**totals, retained_ab_fixed=sum(r["fixed"] for r in retained),
                         retained_ab_added=sum(r["introduced"] for r in retained),
                         net_by_fold=[n / 2 for n in net2], delta=mean(r["pairs"] for r in rows),
                         mi_contribution=mean(mi_pairs))
    return dict(pairs=sum(r["pairs"] for r in rows), pairs_by_fold=[r["pairs"] for r in rows],
                arms=arms, vs_off=off, vs_ab=_contrast(rank, 1, (2, 3)))


def _sensitivity(parts, rows, arm):
    """Delete complete folds or incident records with the held-out heads fixed."""
    net = [int(2 * n) for n in arm["net_by_fold"]]
    rates = [Fraction(n, 2*r["pairs"]) for r, n in zip(rows, net, strict=True)]
    mean = sum(rates) / len(rows)
    omit = [dict(net=(sum(net)-n) / 2, delta=float((sum(rates)-rate) / (len(rows)-1)))
            for n, rate in zip(net, rates, strict=True)]
    result = dict(delta=float(mean), pooled_delta=sum(net) / (2 * sum(r["pairs"] for r in rows)),
                  omit_fold=omit)
    for side in SIDES:
        changes, totals = Counter(), Counter()
        for p, r, n, rate in zip(parts, rows, net, rates, strict=True):
            bins = p["hyp_hist2"][side]
            hist = Counter({int(k): count for k, count in bins.items()})
            degree = r["pairs"] // r[side]
            if (r[side] < 2 or len(hist) != len(bins) or hist.total() != r[side]
                    or any(type(v) is not int or v < 1 or abs(k) > 2 * degree for k, v in hist.items())
                    or sum(k * v for k, v in hist.items()) != n):
                raise ValueError("Inconsistent endpoint histogram")
            for x, frequency in hist.items():
                delta = Fraction(n - x, 2 * (r["pairs"] - degree))
                changes[mean + (delta - rate) / len(rows)] += frequency
                totals[sum(net) - x] += frequency
        result[side] = dict(n=changes.total(), minimum=float(min(changes)), maximum=float(max(changes)),
                            reversed=sum(v for k, v in changes.items() if k * mean < 0), tied=changes[0],
                            net_min=min(totals) / 2, net_max=max(totals) / 2,
                            net_reversed=sum(v for k, v in totals.items() if k * sum(net) < 0),
                            net_tied=totals[0])
    return result


def _summarize(parts):
    rows = {k: [_row(p, k) for p in parts] for k in VIEWS}
    denominators = [r["pairs"] for r in rows["MI"]]
    views = {k: _summary(v, denominators) for k, v in rows.items()}
    for i, p in enumerate(parts):
        joint = p["joint"]
        if (set(joint) != {x + y for x, y in product("-0+", repeat=2)}
                or sum(r["n"] for r in joint.values()) != p["positive"]["only"]):
            raise ValueError("Different joint positive support")
        for j, (name, field) in enumerate((("only/norm", "norm"), ("MI_only", "abnormal"))):
            net = views[name]["arms"]["AB"]["net_by_fold"][i]
            if (sum(r[field] for r in joint.values()) != net
                    or any(type(r["n"]) is not int or r["n"] < 0 or not np.isfinite(r[field])
                           or np.sign(r[field]) != ("-0+".index(k[j])-1 if r["n"] else 0)
                           for k, r in joint.items())):
                raise ValueError("Joint positive changes disagree with half-pairs")
    return dict(views=views, joint=_sum_counts([p["joint"] for p in parts]),
                hyp=_sensitivity(parts, rows["only/hyp"], views["only/hyp"]["arms"]["AB"]))


def check_public(report):
    """Rebuild all five available projections and the summary without any private files."""
    cases = _read("direction_cases")
    direction_cases.check_public(cases, _read("grouped_direction")["folds"])
    if report["models"] != list(ARMS):
        raise ValueError("Wrong error bit order")
    parts = report["partitions"]
    for i, part, old in zip(FOLDS, parts, _read("aa_endpoints")["partitions"], strict=True):
        if (part["outer"] != i or any(part[k] != old[k] for k in (*SIDES, "mi_with_norm"))
                or set(part["cells"]) != set(old["cells"])):
            raise ValueError("Different grouped-fit MI support")
        for name, public in CHECKS.items():
            pattern = cases["groups"][public]["patterns"][i]
            if _row(part, name) != _project(pattern, cases["models"]):
                raise ValueError("Changed AB half-pairs, ties or denominator")
    if report["summary"] != _summarize(parts):
        raise ValueError("Changed AB intersections or sensitivity")


def analyze():
    folds = direction.locked()
    y, fold = index()
    parts = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(ARMS, i, labels.shape, folds)
        parts.append(dict(outer=i, **_partition(labels, raw[:, :, 1])))
    report = dict(models=list(ARMS), partitions=parts, summary=_summarize(parts),
                  definitions=dict(
                      scope="Grouped fit only. Within-fold MI raw rankings. Equal scores cost half.",
                      rank2="Two half-layers, loss > 0 and > 0.5, per pair. Error bits 00000 to 11111 in model order.",
                      vs_off="Exact flip masks from ABoff, in AB, ABs, ABpool, ABabs order. A one means a change.",
                      vs_ab="Exact ABs, ABpool flip masks from AB. Undo counts return to ABoff on an AB change.",
                      arms="From ABoff. Retained counts intersect an arm and AB on the same fixed or added errors.",
                      delta="Mean fold net/pairs. MI contribution uses each fold's total MI denominator instead.",
                      joint="MI-only positives. Sign of net AB gain vs pure NORM then vs non-NORM negatives.",
                      hyp_hist2="Twice each incident net on MI-only vs HYP without NORM. Frequencies per side.",
                      hyp="Fixed-head sensitivity. Reversed uses equal fold weights. net_reversed uses total counts."))
    check_public(report)
    return report


if __name__ == "__main__":
    result = analyze()
    publish("ab_pairs", result)
    print(result["summary"]["hyp"])
