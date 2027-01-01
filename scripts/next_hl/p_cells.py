"""Account for the grouped-fit MI ranking of P, including both sides of each pair."""

from fractions import Fraction
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from . import occupancy
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .metrics import _groups
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS
from .trajectory_pairs import _sum_counts

REFS = ("K", "T")
CONTROLS = ("Pscatter", "Pmass", "Pwhole")
MODELS = (*REFS, "P", *CONTROLS)
BITS = np.array(list(product((False, True), repeat=len(MODELS)))).T
POS = ("only", "only_norm", "other")
NEG = ("non_norm", "norm_only", "norm_mixed")
ROWS = {"single": POS[:2], "other": POS[2:]}
COLS = {"non_norm": NEG[:1], "norm": NEG[1:]}
CELLS = {p + "_" + n: (a, b) for p, a in ROWS.items() for n, b in COLS.items()}
VIEWS = {**CELLS, "MI": (POS, NEG), "MI_only": (POS[:1], NEG[:1]),
         **{p + "_" + n: (a, (n,)) for p, a in ROWS.items() for n in NEG[1:]}}


def _partition(y, raw):
    """Disjoint cells. Raw MI scores are in MODELS order, aligned to one fold."""
    if (y.ndim != 2 or y.shape[1] != 5 or y.dtype != bool or not y.any(1).all()
            or raw.shape != (len(MODELS), len(y)) or not np.isfinite(raw).all()):
        raise ValueError("Expected aligned binary labels and finite MI scores")
    norm, mi = y.T[:2]
    other = y[:, 2:].any(1)
    if not mi.any() or mi.all():
        raise ValueError("Missing MI class support")
    pos = dict(only=mi & ~other & ~norm, only_norm=mi & ~other & norm, other=mi & other)
    neg = dict(non_norm=~mi & ~norm, norm_only=~mi & norm & ~other, norm_mixed=~mi & norm & other)
    if not np.array_equal(pos["only"] | neg["non_norm"], _groups(y)["MI_only"][1]):
        raise ValueError("Registered MI target changed")
    ledger = {}
    # Each pair supplies two error bits per arm. Counting the two layers
    # separately preserves minimum shared losses and repairs, including ties.
    for p, n in product(POS, NEG):
        mask = pos[p] | neg[n]
        counts = np.zeros(BITS.shape[1], np.int64)
        ties = np.zeros(len(MODELS), np.int64)
        for _, cost in _loss_blocks(mi[mask], raw[:, mask]):
            counts += _histogram(cost > 0) + _histogram(cost > 1)
            ties += (cost == 1).sum((1, 2))
        ledger[p + "/" + n] = dict(half_units=counts.tolist(), ties=ties.tolist())

    # An independent rank-count check by pure NORM negative, across all MI positives.
    def incident(name):
        s = raw[MODELS.index(name)]
        a, b = np.sort(s[mi]), s[neg["norm_only"]]
        return a.searchsorted(b) + a.searchsorted(b, side="right")

    delta = incident("K") - incident("P")
    return dict(positive={k: int(v.sum()) for k, v in pos.items()}, mi_with_norm=int((mi & norm).sum()),
                negative={k: int(v.sum()) for k, v in neg.items()}, ledger=ledger,
                norm_only_records=dict(improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                                       unchanged=int((delta == 0).sum()), net=int(delta.sum()) / 2,
                                       worst=int(delta.min()) / 2 if delta.size else None))


def _view(part, a, b):
    positive = sum(part["positive"][k] for k in a)
    negative = sum(part["negative"][k] for k in b)
    values = [part["ledger"][p + "/" + n] for p, n in product(a, b)]
    counts = np.sum([v["half_units"] for v in values], axis=0)
    ties = np.sum([v["ties"] for v in values], axis=0)
    loss2 = BITS @ counts
    if (counts.shape != (BITS.shape[1],) or counts.dtype.kind not in "iu"
            or np.any(counts < 0) or counts.sum() != 2 * positive * negative
            or ties.shape != (len(MODELS),) or ties.dtype.kind not in "iu" or np.any(ties < 0)
            or np.any(ties > np.minimum(loss2, counts.sum() - loss2))
            or np.any((loss2 - ties) % 2)):
        raise ValueError("Invalid MI pair partition")

    def mass(mask):
        return int(counts[mask].sum()) / 2

    loss = dict(zip(MODELS, (loss2 / 2).tolist(), strict=True))
    vs = {}
    p = BITS[2]
    for name, ref in zip(REFS, BITS[:2], strict=True):
        fixed, added = ref & ~p, ~ref & p
        controls = {}
        for arm, c in zip(CONTROLS, BITS[3:], strict=True):
            # Stratify P -> control changes on all four reference/P outcomes.
            controls[arm] = dict(
                kept_fixed=mass(fixed & ~c), lost_fixed=mass(fixed & c),
                kept_introduced=mass(added & c), undone_introduced=mass(added & ~c),
                fixed_shared=mass(ref & p & ~c), broke_correct=mass(~ref & ~p & c),
                net_vs_reference=loss[name] - loss[arm])
        vs[name] = dict(fixed=mass(fixed), introduced=mass(added), net=mass(fixed) - mass(added),
                        shared=mass(ref & p), kept_correct=mass(~ref & ~p), controls=controls)
    return dict(positive=positive, negative=negative, pairs=positive * negative,
                ties=dict(zip(MODELS, ties.tolist(), strict=True)), loss=loss, vs=vs)


def _fold(part):
    pos, neg = part["positive"], part["negative"]
    if (not pos["only_norm"] <= part["mi_with_norm"] <= pos["only_norm"] + pos["other"]
            or any(sum(part["ledger"][p + "/" + n]["half_units"]) != 2 * pos[p] * neg[n]
                   for p, n in product(POS, NEG))):
        raise ValueError("Inconsistent MI label supports")
    views = {key: _view(part, a, b) for key, (a, b) in VIEWS.items()}
    denominator = views["MI"]["pairs"]
    if not denominator:
        raise ValueError("Missing MI pairs")
    for key, row in views.items():
        for ref in REFS:
            d = row["vs"][ref]
            d["mi_contribution"] = d["net"] / denominator
            if key == "MI" and any(d[k] != sum(views[c]["vs"][ref][k] for c in CELLS)
                                   for k in ("fixed", "introduced", "net", "shared", "kept_correct")):
                raise ValueError("MI cells do not reconstruct the full comparison")
    stats = part["norm_only_records"]
    if (sum(stats[k] for k in ("improved", "worse", "unchanged")) != part["negative"]["norm_only"]
            or stats["net"] != sum(views[p + "_norm_only"]["vs"]["K"]["net"] for p in ROWS)):
        raise ValueError("Pure NORM record totals differ from paired changes")
    return views


def _summarize(parts):
    folds = [_fold(part) for part in parts]
    totals = _sum_counts(folds)
    for key, row in totals.items():
        for ref in REFS:
            d = row["vs"][ref]
            del d["mi_contribution"]
            net = [Fraction(f[key]["vs"][ref]["net"]) for f in folds]

            def gain(denominator):
                den = [f[denominator]["pairs"] for f in folds]
                if not all(den):
                    return None
                return float(sum(n / m for n, m in zip(net, den, strict=True)) / len(net))

            d.update(mean_mi_contribution=gain("MI"), mean_cell_gain=gain(key))
    stats = [p["norm_only_records"] for p in parts]
    records = {k: sum(r[k] for r in stats) for k in ("improved", "worse", "unchanged", "net")}
    records["worst"] = min((r["worst"] for r in stats if r["worst"] is not None), default=None)
    return dict(folds=[dict(outer=i, **f) for i, f in enumerate(folds)], total=totals,
                mi_with_norm=sum(p["mi_with_norm"] for p in parts),
                norm_only_records=records)


def check_public(report):
    """Rebuild counts without private rows, then reconcile with the original P release."""
    published = _read("grouped_occupancy")
    pairs = _read("occupancy_pairs")["groups"]["MI_only"]["folds"]
    cases = _read("occupancy_cases")["groups"]["MI_only"]["folds"]
    summary = _summarize(report["partitions"])
    if report["models"] != list(MODELS) or report["summary"] != summary:
        raise ValueError("Changed MI summary or model order")
    for i, fold in zip(FOLDS, summary["folds"], strict=True):
        for name in MODELS:
            source = published["folds"][name][i]
            for key, section in (("MI", "classes"), ("MI_only", "groups")):
                lock, row = source[section][key], fold[key]
                if (source["fold"] != i or any(row[k] != lock[k] for k in ("positive", "negative", "pairs"))
                        or row["loss"][name] != lock["loss"] or row["ties"][name] != lock["ties"]
                        or 1 - row["loss"][name] / row["pairs"] != lock["auroc"]
                        or (name == "P" and any(row["vs"]["T"][k] != lock[k]
                                                for k in ("fixed", "introduced", "shared")))):
                    raise ValueError("Published MI ranking changed")
        for ref, d in fold["MI_only"]["vs"].items():
            base = pairs[i]["arms"]["P"]["vs"][ref]
            if any(base[k] != d[k] for k in ("fixed", "introduced", "kept_correct")):
                raise ValueError("Registered MI-only pair changes differ")
            for name, c in d["controls"].items():
                old = pairs[i]["arms"][name]["vs"][ref]
                if (c["kept_fixed"] + c["fixed_shared"] != old["fixed"]
                        or c["kept_introduced"] + c["broke_correct"] != old["introduced"]):
                    raise ValueError("Published MI-only control changes differ")
                if ref == "K":
                    arm = cases[i]["arms"]
                    direct = arm["P"]["vs"][name] if name == "Pwhole" else arm[name]["vs"]["P"]
                    change = (c["undone_introduced"] + c["fixed_shared"],
                              c["lost_fixed"] + c["broke_correct"])
                    if name == "Pwhole":
                        change = change[::-1]  # the published direction is Pwhole -> P
                    if (direct["retained_over_K"] != c["kept_fixed"]
                            or (direct["fixed"], direct["introduced"]) != change):
                        raise ValueError("Published MI-only repair intersection differs")
    for ref in REFS:
        expected = published["summary"]
        delta = expected["P"]["by_class"]["MI"] - expected[ref]["by_class"]["MI"]
        if abs(delta - summary["total"]["MI"]["vs"][ref]["mean_mi_contribution"]) > 1e-14:
            raise ValueError("Published MI mean differs")


def analyze():
    rows = {**occupancy.locked(), **occupancy._references()}
    y, fold = index()
    parts = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(MODELS, i, labels.shape, rows)
        parts.append(_partition(labels, raw[:, :, 1]))
    report = dict(
        models=list(MODELS), partitions=parts, summary=_summarize(parts),
        definitions=dict(
            scope="Grouped fit only. Ordered folds 0 to 4. P vs K and T. Raw ties cost half.",
            cells="MI positives single/other split on any STTC, CD or HYP. MI negatives split by "
                  "NORM, including mixed labels. MI_only excludes NORM on both sides and requires "
                  "no other abnormality on the positive side. Subslices overlap the main four cells.",
            ledger="Each half_units index is a six-bit error mask in models order, first most significant. "
                   "One half unit each for raw loss > 0 and > 0.5. Ties are full pair counts.",
            controls="Partition P repairs/new losses by whether control keeps them. Fixed_shared and "
                     "broke_correct are control changes on previously shared errors and correct ranks.",
            means="Sum within-fold counts. Average net / all MI pairs or net / cell pairs across folds "
                  "equally. Missing cell support gives null cell gain and zero MI contribution in that fold.",
            norm_only_records="Per pure NORM negative, K loss minus P loss against all same-fold MI "
                              "positives. Worst is the minimum signed net."))
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        result = analyze()
        publish("p_cells", result)
    print("P vs K, signed net repairs", {k: v["vs"]["K"]["net"]
                                          for k, v in result["summary"]["total"].items()})
