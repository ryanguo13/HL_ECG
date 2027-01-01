"""Replay fit-only J→K and T→K score, calibration and matched decision changes."""

from hashlib import sha256
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import constraint, neighbors, nested, observe
from .c_cube import publish
from .i_cases import SIDES, STATES, _average, _states, _sum
from .metrics import _groups
from .overlap import _loss_blocks
from .split import FOLDS, PRIVATE

REFS = ("J", "T")
GROUPS = ("HYP_no_STTC", "HYP_CD", "STTC_MI")
BLOCKS = dict(morphology=583, fisher=768, odd=272, even=272, Hloop=351, r=144, qr=144)
PROXIES = ("anchor_missing", "qrs_100ms", "sokolow_lyon_3mv", "cornell_2mv",
           "lateral_strain", "lateral.st_down_pair", "lateral.t_inv_pair")


def _read(name, outer, x, z, lock):
    out = neighbors._read(name, outer, x, None if name == "T" else z)
    for field, digest in (("scores", "scores_sha256"), ("prob", "probabilities_sha256")):
        if sha256(out[field].astype("<f8").tobytes()).hexdigest() != lock[digest]:
            raise ValueError(f"Changed {field} for {name}")
    with np.load(nested.OOF / name / f"{outer}.npz", allow_pickle=False) as data:
        slope, offset = data["slope"], data["offset"]
    cut = -offset / slope
    if (not np.isfinite(cut).all() or not np.array_equal(out["scores"] > cut, out["prob"] > .5)
            or lock["fold"] != outer or (name != "T" and lock["chosen"] != [10, 10])):
        raise ValueError("Cutpoint, fold or selected grid drift")
    if name == "T":
        out["coef"] = np.pad(out["coef"], ((0, z.shape[1]), (0, 0)))
    return dict(**out, cut=cut, slope=slope, offset=offset)


def _corners(truth, raw, cuts):
    """Keep all four cells. Signed error changes are path dependent."""
    def errors(score, cut):
        wrong = (score > cut) != truth
        return dict(fn=int((wrong & truth).sum()), fp=int((wrong & ~truth).sum()))

    old, by_score, by_cut, new = (errors(raw[i], cuts[j]) for i, j in
                                 ((0, 0), (1, 0), (0, 1), (1, 1)))
    score = {k: (by_score[k] - old[k] + new[k] - by_cut[k]) / 2 for k in old}
    cut = {k: new[k] - old[k] - score[k] for k in old}
    return dict(old=old, score_only=by_score, cut_only=by_cut, new=new,
                mean_score_effect=score, mean_cut_effect=cut)


def _rank(truth, raw, states):
    """Allocate each within-group pair to the decision state of its positive."""
    pos = np.flatnonzero(truth)
    loss = np.zeros((len(pos), 2), dtype=np.int64)
    changes = np.zeros_like(loss)
    for start, costs in _loss_blocks(truth, raw):
        delta = costs[0] - costs[1]
        block = slice(start, start + len(delta))
        loss[block] = costs.sum(2).T
        changes[block] = np.column_stack((np.maximum(delta, 0).sum(1),
                                          np.maximum(-delta, 0).sum(1)))
    ranks = {}
    for state, selected in states.items():
        take = selected[pos]
        fixed, introduced = (changes[take].sum(0) / 2).tolist()
        net = loss[take, 0] - loss[take, 1]
        ranks[state] = dict(fixed=fixed, introduced=introduced, net=fixed - introduced,
                            better=int((net > 0).sum()), worse=int((net < 0).sum()),
                            unchanged=int((net == 0).sum()))
    return ranks, (loss.sum(0) / 2).tolist()


def _account(truth, raw, prob, cuts, locks):
    if not np.array_equal(raw > cuts[:, None], prob > .5):
        raise ValueError("Raw cut disagrees with calibrated decision")
    states = _states(truth, *prob)
    counts = {side: {k: int((s & (truth == sign)).sum()) for k, s in states.items()}
              for side, sign in SIDES.items()}
    rank, losses = _rank(truth, raw, states)
    corners = _corners(truth, raw, cuts)
    pairs = int(truth.sum()) * int((~truth).sum())
    for i, key in enumerate(("old", "new")):
        actual = dict(positive=int(truth.sum()), negative=int((~truth).sum()), pairs=pairs,
                      loss=losses[i], **corners[key])
        if any(locks[i][k] != v for k, v in actual.items()):
            raise ValueError("Registered group counts changed")
    if sum(r["net"] for r in rank.values()) != losses[0] - losses[1]:
        raise ValueError("Incomplete positive-state accounting")
    return dict(pairs=pairs, counts=counts, errors=corners, positive_ranking=rank,
                net=losses[0] - losses[1]), states


def _nearest(x, cases, pool):
    """RMS using training-scaled T. Inputs are in fit order, ties prefer first."""
    ids = np.flatnonzero(pool)
    if not len(ids) or not x.shape[1] or not len(cases):
        return {}
    distance = cdist(x[cases], x[ids], "sqeuclidean")
    best = distance.argmin(1)
    return {i: (ids[j], float(np.sqrt(distance[k, j] / x.shape[1])))
            for k, (i, j) in enumerate(zip(cases, best, strict=True))}


def _contrast(x, i, j, arms, c):
    dx = x[i] - x[j]
    change = dx * (arms[1]["coef"][:, c] - arms[0]["coef"][:, c])
    before, after = (float(a["scores"][i, c] - a["scores"][j, c]) for a in arms)
    starts = np.cumsum([0, *BLOCKS.values()])
    if len(dx) != starts[-1]:
        raise ValueError("Wrong column layout")
    parts = {k: float(change[starts[b]:starts[b+1]].sum()) for b, k in enumerate(BLOCKS)}
    if not np.allclose([before, after], [dx @ arms[0]["coef"][:, c], before + sum(parts.values())],
                       rtol=0, atol=1e-10):
        raise ValueError("Matched score gaps did not reconstruct")
    return dict(old=before, new=after, **parts)


def _matches(ids, x, scaled, obs, arms, c, truth, states):
    """All flips plus shared misses. Controls must be correct in both arms."""
    select = states["wins"] | states["losses"] | (truth & states["both_wrong"])
    queries = np.flatnonzero(select)
    pools = {role: _nearest(scaled, queries, states["both_correct"] & (truth == sign))
             for role, sign in (("tp", True), ("tn", False))}

    def record(i):
        return dict(fit_index=int(ids[i]), observations=obs[i].tolist(),
                    scores=[a["scores"][i].tolist() for a in arms],
                    prob=[a["prob"][i].tolist() for a in arms])

    rows = []
    for i in queries:
        row = dict(state=next(k for k in STATES if states[k][i]),
                   side="positive" if truth[i] else "negative", target=c, case=record(i))
        for role, pairs in pools.items():
            row[role] = None
            if i in pairs:
                j, d = pairs[i]
                row[role] = dict(**record(j), distance=d, gap=_contrast(x, i, j, arms, c))
        rows.append(row)
    return rows


def _summary(rows):
    def values(r, role):
        rec = r[role]
        details = {name + "_" + field: rec[field][i][r["target"]]
                   for i, name in enumerate(("old", "new")) for field in ("scores", "prob")}
        details.update(zip(PROXIES, rec["observations"], strict=True))
        return details

    result = dict(n=len(rows), case=_average([values(r, "case") for r in rows]))
    for role in ("tp", "tn"):
        pairs = [r for r in rows if r[role] is not None]
        distinct = len({r[role]["fit_index"] for r in pairs})
        visible = pairs if distinct >= 5 else []
        result[role] = dict(n=len(pairs), distinct=distinct, gap=_average([r[role]["gap"] for r in visible]),
                            mean=_average([dict(**values(r, role), distance=r[role]["distance"])
                                           for r in visible]))
    return result


def _fold(outer, y, fold, design, columns, locks):
    valid = np.flatnonzero(fold == outer)
    train = observe.training_indices(fold, (outer,))
    t = nested.t_matrix((outer,), fold)
    if t.shape != (len(y), 1895) or not np.isfinite(t).all():
        raise ValueError("Invalid training-partition T")
    scale = neighbors._scale(t[train])
    x, z = t[valid], design[valid]
    del t
    active = scale > 0
    scaled = x[:, active] / scale[active]
    outputs = {k: _read(k, outer, x, z, locks[k][outer]) for k in (*REFS, "K")}
    full = np.column_stack((x, z))
    labels = y[valid].astype(bool)
    groups = _groups(labels)
    public, private = {}, {}
    for ref in REFS:
        public[ref], private[ref] = {}, {}
        for group in GROUPS:
            target, mask = groups[group]
            c = CLASSES.index(target)
            truth = labels[mask, c]
            arms = [dict(a, scores=a["scores"][mask], prob=a["prob"][mask])
                    for a in (outputs[ref], outputs["K"])]
            raw, prob = (np.stack([a[k][:, c] for a in arms]) for k in ("scores", "prob"))
            cuts = np.array([a["cut"][c] for a in arms])
            for score in raw:
                for cut, a in zip(cuts, arms, strict=True):
                    if not np.array_equal(score > cut, expit(score*a["slope"][c] + a["offset"][c]) > .5):
                        raise ValueError("Crossed calibration disagrees with raw threshold")
            saved = [locks[k][outer]["groups"][group] for k in (ref, "K")]
            public[ref][group], states = _account(truth, raw, prob, cuts, saved)
            private[ref][group] = _matches(valid[mask], full[mask], scaled[mask], x[mask][:, columns],
                                           arms, c, truth, states)
    cutpoints = {k: {c: float(a["cut"][CLASSES.index(c)]) for c in ("HYP", "STTC")}
                 for k, a in outputs.items()}
    return dict(outer=outer, cutpoints=cutpoints, comparisons=public), dict(outer=outer, cases=private)


def analyze():
    design = constraint.audited_inputs(False)
    locks = constraint.published()["folds"]
    y, fold = observe.index()
    with observe.package() as mod:
        columns = [mod.inference.FEATURE_NAMES.index("f3." + k) for k in PROXIES]
    folds, private = zip(*[_fold(i, y, fold, design, columns, locks) for i in FOLDS], strict=True)
    total = _sum([f["comparisons"] for f in folds])
    for ref in REFS:
        for group in GROUPS:
            rows = [r for f in private for r in f["cases"][ref][group]]
            summary = total[ref][group]
            subset = [f["comparisons"][ref][group] for f in folds]
            summary["mean_delta_auroc"] = (float(np.mean([f["net"]/f["pairs"] for f in subset]))
                                            if all(f["pairs"] for f in subset) else None)
            summary["matched"] = {
                side: {state: _summary([r for r in rows if r["side"] == side and r["state"] == state])
                       for state in STATES[:3 if sign else 2]} for side, sign in SIDES.items()}
    definitions = dict(
        comparisons="Fit only. Reference J or T is old, K is new. Groups overlap. Totals sum fold counts. "
                    "Mean delta AUROC weights each fold equally. Strict calibrated p > 0.5.",
        errors="cutpoints = -offset/slope. score_only uses K scores at old cuts. cut_only uses old scores "
               "at K cuts. Effects average error-count changes over both replacement orders. This is "
               "descriptive accounting, not recalibration or an estimate of causal effects.",
        positive_ranking="Every within-fold raw positive-negative pair is assigned to its positive's "
                         "decision state. Ties cost half. Net = fixed minus introduced. Better/worse "
                         "count positives with lower/higher total rank loss against all group negatives.",
        matched="All decision changes and shared false negatives vs nearest stable TP and TN in the same "
                "group and outer fold. RMS over 1895 common T columns divided by outer training population "
                "SD, omitting constants. First fit row wins ties. Controls may recur. No balanced pools.",
        means="Each selected case or pair has equal weight. Fewer than five cases or distinct controls "
              "suppresses its means. F3 observations use stored scales (100 ms QRS, 3 mV Sokolow, "
              "2 mV Cornell and 0.1 mV lateral ST depression). Includes missing-value placeholders.",
        gap="Case minus control raw score. New minus old gap equals the sum of seven changes in block "
            "contributions with absent coefficients set to zero. Outcome-selected associations only.")
    return dict(definitions=definitions, folds=list(folds), total=total), private


def main():
    with threadpool_limits(1):
        report, private = analyze()
    path = PRIVATE / "k_cases.json"
    text = json.dumps(private, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing private K review changed")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    publish("k_cases", report)


if __name__ == "__main__":
    main()
