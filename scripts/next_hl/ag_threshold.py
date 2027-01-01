"""Grouped-fit threshold changes and the same ECG in two ranking roles."""

from collections import Counter

import numpy as np

from . import af_threshold as threshold, alignment, observe, orientation, transfer
from .c_cube import publish
from .metrics import _groups
from .order_ledger import _read
from .repolarization import _check_predictions
from .split import FOLDS


GROUPS = ("HYP", "HYP_no_STTC", "HYP_CD", "STTC", "STTC_MI")
ARMS = ("AC", "AE", "AF", "AG", "AGiso", "AGrank", "AGq", "AGr")
MI, STTC, CD, HYP = (threshold.CLASSES.index(k) for k in ("MI", "STTC", "CD", "HYP"))


def validate(row, ref):
    # Use the existing two-head validator with its new-head slot bound to AG.
    threshold._validate(row, {**ref, "arms": {"AC": ref["arms"]["AC"], "AF": ref["arms"]["AG"]}})
    cuts, c = row["cuts"], row["corners"]
    if not np.isfinite(cuts).all() or any(
            c["mean_score_effect"][k] != (c["score_only"][k] - c["old"][k]
                                           + c["new"][k] - c["cut_only"][k]) / 2
            or c["mean_cut_effect"][k] + c["mean_score_effect"][k] != c["new"][k] - c["old"][k]
            for k in ("fn", "fp")):
        raise ValueError("Inconsistent cut attribution")


def _role(x, y, sign):
    """One row per shared endpoint. sign +1 for HYP positives, -1 for STTC negatives."""
    def loss(a, b):
        d = sign * (a[:, None] - b[None, :])
        return (d < 0).astype(np.int8) + (d <= 0)

    base = loss(x[0], y[0])
    ae, af = loss(x[1], y[1]), loss(x[2], y[2])
    # Both halves must use the same comparison (strict or weak) for all heads.
    unique = np.zeros_like(base)
    involved = np.zeros(len(x[0]), bool)
    for cut in (0, 1):
        delta = (base > cut).astype(np.int8) - (af > cut)
        delta[(base > cut) != (ae > cut)] = 0
        unique += delta
        involved |= (delta != 0).any(1)
    results = {}
    for k, name in enumerate(ARMS[2:], 2):
        new = loss(x[k], y[k])
        delta = base - new
        own = (base - loss(x[k], y[0]) + loss(x[0], y[k]) - new).sum(1) / 4
        results[name] = np.column_stack([np.maximum(delta, 0).sum(1) / 2,
                                         np.maximum(-delta, 0).sum(1) / 2,
                                         delta.sum(1) / 2, own])
    return involved, unique.sum(1) / 2, results


def _shared(labels, raw, previous):
    """Same record, same held-out fold. Other endpoints stay in their own task."""
    mi, sttc, cd, hyp = labels[:, [MI, STTC, CD, HYP]].T
    shared = hyp & mi & ~sttc
    def role(j, mask, sign):
        return _role(raw[:, shared, j], raw[:, mask, j], sign)

    in_h, old_h, h = role(HYP, ~hyp & ~sttc, 1)
    in_s, old_s, s = role(STTC, sttc & mi, -1)
    both = in_h & in_s
    if [both.sum(), 2 * old_s[both].sum(), 2 * old_h[both].sum()] != [
            previous[0], *previous[-2:]]:
        raise ValueError("Different AF dual-role records or rank changes")

    def describe(mask):
        panel = {}
        for name in h:
            a, b = h[name][mask], s[name][mask]
            code = 3 * (1 + np.sign(a[:, 2])) + 1 + np.sign(b[:, 2])
            panel[name] = dict(hyp=a.sum(0).tolist(), sttc=b.sum(0).tolist(),
                               signs=np.bincount(code.astype(int), minlength=9).reshape(3, 3).tolist())
        return dict(n=int(mask.sum()), arms=panel)
    return {key: describe(mask) for key, mask in {
        "all": np.ones_like(both), "cd": cd[shared], "no_cd": ~cd[shared],
        "af_both": both, "af_hyp_down": both & (old_h < 0),
        "af_hyp_down_sttc_up": both & (old_h < 0) & (old_s > 0)}.items()}


def _hist(hit, mask):
    return dict(sorted(Counter("".join(map(str, row)) for row in hit[:, mask].T.astype(int)).items()))


def _cohorts(labels, p, j, k):
    eligible = labels[:, HYP] & ~labels[:, STTC]
    return {name: _hist(p[:, :, HYP] > .5, eligible & change)
            for name, change in (("new_fn", j & ~k), ("recovered_fn", ~j & k))}


def _check_hist(joint, references):
    for name, hist in joint.items():
        if any(len(key) != len(ARMS) or set(key) - set("01") or count <= 0 for key, count in hist.items()):
            raise ValueError("Invalid detection pattern")
        for data in references:
            common = [arm for arm in ARMS if arm in data["models"]]
            def project(values, source, invert):
                counts = Counter()
                for bits, n in values.items():
                    counts[tuple(int(bits[source.index(arm)]) ^ invert for arm in common)] += n
                return counts
            if project(hist, ARMS, 0) != project(data["patterns"][name], data["models"], 1):
                raise ValueError("Changed HYP cohort or intersections")


def audit():
    transfer.locked()
    alignment.locked()
    orientation.locked()
    _check_predictions(_read("grouped_constraint")["folds"], ("J", "K"))
    refs = [_read(k + "_cases") for k in ("transfer", "alignment", "orientation")]
    prev = _read("af_pairs")["folds"]
    y, fold = observe.index()
    panels = {key: [] for key in GROUPS}
    roles, tracked = [], []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, prob, cuts = [np.stack(v) for v in zip(*(threshold._arm(k, i) for k in ARMS), strict=True)]
        for group, panel in panels.items():
            target, keep = _groups(labels).get(group, (group, np.ones(len(labels), bool)))
            j = threshold.CLASSES.index(target)
            truth, scores = labels[keep, j], raw[[0, 3]][:, keep, j]
            row = threshold._account(truth, scores, cuts[[0, 3], j])
            row["low_by_positive"] = threshold._low(truth, scores, prob[[0, 3]][:, keep, j])
            validate(row, refs[0]["groups"][group]["folds"][i])
            panel.append(row)
        roles.append(_shared(labels, raw, prev[i]["cross"]["*****"][0]))
        hist = _cohorts(labels, prob, *(threshold._arm(k, i)[1][:, HYP] > .5 for k in ("J", "K")))
        _check_hist(hist, [dict(models=r["models"], patterns=r["tracked"]["patterns"][i]) for r in refs])
        tracked.append(hist)
    return dict(arms=list(ARMS), detection_bits="1 if probability > 0.5, in arms order",
                dual_roles="HYP positive without STTC, also STTC negative with MI. "
                           "Columns: fixed, introduced, net, own endpoint net. "
                           "Signs: HYP rows, STTC columns, each negative/zero/positive.",
                thresholds="AC to AG, positive rows and negative columns, states 00,01,10,11",
                upper_inclusive=list(threshold.UPPER), groups=panels, roles=roles, tracked=tracked,
                summary={k: threshold.summarize(v) for k, v in panels.items()})


if __name__ == "__main__":
    publish("ag_threshold", audit())
