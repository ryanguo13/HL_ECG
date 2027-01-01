"""Read-only grouped fit audit of STTC ranking and HYP decision changes after K."""

import json

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, occupancy
from .c_cube import publish
from .constraint_pairs import _load
from .energy_overlap import _histogram
from .k_cases import _corners, _rank
from .k_voltage import LIMIT
from .metrics import _groups
from .morphology_cases import COHORTS, HYP
from .observe import index
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE
from .trajectory_pairs import _sum_counts

MODELS = ("K", "P", "Pmass", "Pscatter", "Pwhole", "Pshift")
GROUPS = ("STTC_MI", "HYP_no_STTC")
TABLES = ("rank", "near", "fn", "fp")
MASKS = tuple(f"{i:06b}" for i in range(64))
HITS = tuple(f"{i:05b}" for i in range(32))


def _bins(array):
    return dict(zip(MASKS, array.tolist(), strict=True))


def _ranking(truth, raw):
    """Use the same two half-loss layers in all six arms, including partial ties."""
    if (truth.dtype != bool or truth.ndim != 1 or not 0 < truth.sum() < len(truth)
            or raw.shape != (len(MODELS), len(truth)) or not np.isfinite(raw).all()):
        raise ValueError("Missing support or invalid scores")
    hist = np.zeros((2, len(MASKS)), dtype=np.int64)
    pos, neg = raw[0, truth], raw[0, ~truth]
    for start, cost in _loss_blocks(truth, raw):
        near = np.abs(pos[start:start + cost.shape[1], None] - neg[None, :]) <= LIMIT
        for level in (0, 1):
            wrong = cost > level
            hist[0] += _histogram(wrong)
            hist[1] += _histogram(wrong[:, near])
    return dict(rank=_bins(hist[0] / 2), near=_bins(hist[1] / 2))


def _flow(hist, old=0, new=1):
    """Error directions on identical pairs or records. Index zero is K."""
    fixed = added = shared = 0
    for key, n in hist.items():
        if key[old] == "1":
            if key[new] == "0":
                fixed += n
            else:
                shared += n
        elif key[new] == "1":
            added += n
    return dict(fixed=fixed, introduced=added, both_wrong=shared, net=fixed - added)


def _overlap(hist):
    """Relative to K. Count changes shared by P and each control, including larger sets."""
    result = {}
    for i, name in enumerate(MODELS[1:], 1):
        change = _flow(hist, 0, i)
        common = {k: n for k, n in hist.items() if k[1] == k[i]}
        shared = _flow(common)
        result[name] = dict(**change, shared_fixed_with_P=shared["fixed"],
                            shared_introduced_with_P=shared["introduced"])
    for name, mask in (("all_five", "100000"), ("P_only", "101111")):
        fixed = hist[mask]
        added = hist["".join("1" if d == "0" else "0" for d in mask)]
        result[name] = dict(fixed=fixed, introduced=added, net=fixed - added)
    return result


def _cuts(i, scores, prob):
    cuts = []
    for name, s, p in zip(MODELS, scores, prob, strict=True):
        with np.load(PRIVATE / "oof" / name / f"{i}.npz", allow_pickle=False) as head:
            slope, offset = head["slope"], head["offset"]
        if (slope.shape != (len(CLASSES),) or offset.shape != slope.shape
                or not np.isfinite([slope, offset]).all() or np.any(slope <= 0)
                or not np.allclose(expit(s * slope + offset), p, atol=2e-13, rtol=0)):
            raise ValueError("Invalid saved calibration")
        cut = -offset / slope
        if (not np.array_equal(s > cut, p > .5)
                or not np.array_equal(scores > cut, expit(scores * slope + offset) > .5)):
            raise ValueError("Inconsistent crossed calibration")
        cuts.append(cut)
    return np.stack(cuts)


def _track(ids, labels, raw, prob, cuts, old):
    """Verify historical local identities. Return only anonymous aggregate counts."""
    select = labels[:, HYP] & _groups(labels)["HYP_no_STTC"][1]
    hits = prob[:, :, HYP] > .5
    k, j = hits[0], hits[-1]
    cohorts = dict(new_fn=select & j & ~k, recovered_fn=select & ~j & k,
                   both_fn=select & ~j & ~k, both_tp=select & j & k)
    group = _groups(labels)["HYP_no_STTC"][1]
    ranks, _ = _rank(labels[group, HYP], raw[:2, group, HYP],
                     {key: mask[group] for key, mask in cohorts.items()})
    result = {}
    for key, mask in cohorts.items():
        if key in COHORTS:
            record = old[key]
            if (record["fit_index"] != ids[mask].tolist()
                    or any(record[name + "_fn"] != ids[mask & ~hits[i]].tolist()
                           for i, name in enumerate(MODELS[1:], 1))):
                raise ValueError("Historical HYP record identities changed")
        hist = _histogram(hits[1:-1, mask])
        result[key] = dict(n=int(mask.sum()), hits=dict(zip(HITS, hist.tolist(), strict=True)),
                           rank=ranks[key], cuts=_corners(labels[mask, HYP], raw[:2, mask, HYP],
                                                          cuts[:2, HYP]))
    return result


def _fold(group, labels, raw, prob, cuts):
    target, mask = _groups(labels)[group]
    c = CLASSES.index(target)
    t, s, p = labels[mask, c], raw[:, mask, c], prob[:, mask, c]
    wrong = (p > .5) != t
    row = dict(positive=int(t.sum()), negative=int((~t).sum()), **_ranking(t, s),
               fn=_bins(_histogram(wrong[:, t])), fp=_bins(_histogram(wrong[:, ~t])),
               cuts={name: _corners(t, s[[0, i]], cuts[[0, i], c])
                     for i, name in enumerate(MODELS[1:], 1)})
    if group == "STTC_MI":
        # The only records in both target sets are STTC negatives. Reverse the
        # sign and swap endpoints to account for each of these records once.
        hyp = labels[mask, HYP]
        k, candidate = prob[:2, mask, HYP] > .5
        strata = dict(no_HYP=~hyp, both_fn=hyp & ~k & ~candidate,
                      recovered=hyp & ~k & candidate, missed=hyp & k & ~candidate,
                      both_tp=hyp & k & candidate)
        row["negative_by_HYP"], _ = _rank(~t, -s[:2], strata)
    return row


def _summary(rows):
    total = _sum_counts(rows)
    comparison = {}
    for j, ref in enumerate(MODELS):
        if ref == "P":
            continue
        delta = [_flow(r["rank"], j)["net"] / sum(r["rank"].values()) for r in rows]
        omit = [(sum(delta) - d) / (len(rows) - 1) for d in delta]
        comparison[ref] = dict(delta_auroc=delta, mean=sum(delta) / len(delta), omit_fold=omit,
                               **{key: _flow(total[key], j) for key in TABLES})
    return dict(folds=rows, total=total, P_vs=comparison,
                vs_K={key: _overlap(total[key]) for key in TABLES})


def _check_cuts(corners, before, after, positive, negative):
    for key, limit in (("fn", positive), ("fp", negative)):
        o, s, c, a = (corners[k][key] for k in ("old", "score_only", "cut_only", "new"))
        if (o != before[key] or a != after[key] or not 0 <= s <= limit or not 0 <= c <= limit
                or corners["mean_score_effect"][key] != (s - o + a - c) / 2
                or corners["mean_cut_effect"][key] != (c - o + a - s) / 2):
            raise ValueError("Different cut attribution")


def _check_flow(row, original):
    """Check all published changes from K and direct P vs control comparisons."""
    for key in TABLES:
        scale = 2 if key in ("rank", "near") else 1
        if set(row[key]) != set(MASKS) or any(n < 0 or n * scale % 1 for n in row[key].values()):
            raise ValueError("Invalid mask or counts")
    if (row["positive"] != original["positive"] or row["negative"] != original["negative"]
            or sum(row["rank"].values()) != original["pairs"]
            or any(row["near"][k] > row["rank"][k] for k in MASKS)):
        raise ValueError("Invalid rank partition or support")
    for side, size in (("fn", "positive"), ("fp", "negative")):
        if sum(row[side].values()) != row[size]:
            raise ValueError("Incomplete decision partition")
    arms = original["arms"]
    for i, name in enumerate(MODELS):
        for t, field in (("rank", "loss"), ("fn", "fn"), ("fp", "fp")):
            if sum(n for k, n in row[t].items() if k[i] == "1") != arms[name][field]:
                raise ValueError("Different error counts")
        if not i:
            continue
        _check_cuts(row["cuts"][name], arms["K"], arms[name], row["positive"], row["negative"])
        for j in range(min(i, 2)):
            old, new = j, i
            if MODELS[old] not in arms[name]["vs"]:
                old, new = new, old
            ref = arms[MODELS[new]]["vs"][MODELS[old]]
            rank = _flow(row["rank"], old, new)
            dec = _sum_counts([_flow(row[t], old, new) for t in ("fn", "fp")])
            if (any(rank[k] != ref[k] for k in ("fixed", "introduced"))
                    or (dec["fixed"], dec["introduced"], dec["both_wrong"])
                    != (ref["wins"], ref["losses"], ref["both_wrong"])
                    or j == 1 and _overlap(row["rank"])[name]["shared_fixed_with_P"]
                    != ref["retained_over_K"]):
                raise ValueError("Different paired changes")


def check_public(report):
    cases = _read("occupancy_cases")
    if (report["order"] != list(MODELS) or report["near_limit"] != LIMIT
            or set(report["groups"]) != set(GROUPS)):
        raise ValueError("Wrong audit scope")
    for group, panel in report["groups"].items():
        for fold, row, old in zip(FOLDS, panel["folds"], cases["groups"][group]["folds"], strict=True):
            if old["outer"] != fold:
                raise ValueError("Fold order changed")
            _check_flow(row, old)
            if group == "STTC_MI":
                _check_strata(row["negative_by_HYP"], row, "negative")
        if _summary(panel["folds"]) != panel:
            raise ValueError("Pair summary changed")
    tracked = report["tracked"]
    hyp = report["groups"]["HYP_no_STTC"]["folds"]
    for row, old, base in zip(tracked["folds"], cases["tracked"]["folds"], hyp, strict=True):
        if set(row) != {*COHORTS, "both_fn", "both_tp"}:
            raise ValueError("Missing J/K cohort")
        _check_strata({k: v["rank"] for k, v in row.items()}, base, "positive")
        missed = {k: 0 for k in MASKS}
        for key, cohort in row.items():
            h = cohort["hits"]
            if (set(h) != set(HITS) or sum(h.values()) != cohort["n"]
                    or any(n < 0 or not isinstance(n, int) for n in h.values())):
                raise ValueError("Invalid HYP pattern")
            lost = key in ("new_fn", "both_fn")
            old_fn = cohort["n"] if lost else 0
            new_fn = sum(n for k, n in h.items() if k[0] == "0")
            _check_cuts(cohort["cuts"], dict(fn=old_fn, fp=0), dict(fn=new_fn, fp=0), cohort["n"], 0)
            for bits, n in h.items():
                missed[str(int(lost)) + "".join(str(1-int(b)) for b in bits)] += n
            if key in COHORTS:
                for j, name in enumerate(MODELS[1:]):
                    ref = old[key][name]
                    if (cohort["n"] != old[key]["n"]
                            or any(sum(n for k, n in h.items() if k[j] == b and (not pair or k[0] == b))
                                   != ref[field] for field, b, pair in (
                                       ("tp", "1", False), ("both_tp_with_P", "1", True),
                                       ("both_fn_with_P", "0", True)))):
                        raise ValueError("Changed HYP cohort intersection")
        if missed != base["fn"] or any(
                sum(v["cuts"][k]["fn"] for v in row.values()) != ref["fn"]
                for k, ref in base["cuts"]["P"].items()):
            raise ValueError("HYP strata do not reconstruct decisions")
    if tracked["total"] != _sum_counts(tracked["folds"]):
        raise ValueError("Tracked totals changed")


def _check_strata(strata, row, side):
    total = _sum_counts(list(strata.values()))
    changes = _flow(row["rank"])
    if (any(v["fixed"] - v["introduced"] != v["net"] for v in strata.values())
            or sum(total[k] for k in ("better", "worse", "unchanged")) != row[side]
            or any(total[k] != changes[k] for k in ("fixed", "introduced", "net"))):
        raise ValueError("Endpoint strata do not reconstruct ranks")


def analyze():
    folds = {**constraint.published()["folds"], **occupancy.locked()}
    ledger = json.loads((PRIVATE / "occupancy_cases.json").read_bytes())
    y, fold = index()
    groups, tracked = {g: [] for g in GROUPS}, []
    for i, old in zip(FOLDS, ledger, strict=True):
        if old["outer"] != i:
            raise ValueError("Wrong original HYP fold")
        ids = np.flatnonzero(fold == i)
        labels = y[ids].astype(bool)
        raw, prob = _load((*MODELS, "J"), i, labels.shape, folds)
        cuts = _cuts(i, raw[:-1], prob[:-1])
        tracked.append(_track(ids, labels, raw, prob, cuts, old["tracked"]))
        for group in GROUPS:
            groups[group].append(_fold(group, labels, raw[:-1], prob[:-1], cuts))
    report = dict(order=list(MODELS), near_limit=LIMIT,
                  groups={key: _summary(rows) for key, rows in groups.items()},
                  tracked=dict(folds=tracked, total=_sum_counts(tracked)),
                  definitions=dict(
                      scope="Fixed grouped-fit heads. Folds 0..4 in order. Pool counts, average fold AUROC gains.",
                      masks="Six error bits in model order. Rank ties split across two half-loss layers. "
                            "Near restricts to absolute K raw gap <= near_limit. FN/FP use strict p > 0.5.",
                      tracked="HYP positives without STTC by J to K decision. Five hit bits omit K. "
                              "Records, not distinct patients. Rank compares each positive with all group negatives.",
                      negative_by_HYP="STTC negatives with MI, grouped by HYP truth and K to P HYP decisions.",
                      cuts="Replace scores and -offset/slope thresholds in both orders. Effects are mean changes "
                           "in errors. No refitting, threshold selection or diagnosis by subgroup."))
    check_public(report)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("p_secondary", analyze())
    print("Verified both grouped-fit targets and historical HYP records.")
