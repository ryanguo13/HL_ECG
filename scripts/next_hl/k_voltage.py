"""Descriptive fit-only voltage contrasts around the published K HYP score."""

from hashlib import sha256
from io import BytesIO
import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from . import nested, observe
from .c_cube import publish
from .metrics import _groups
from .split import FOLDS, PUBLIC

HYP = SUPERCLASS_NAMES.index("HYP")
GROUPS = ("HYP_no_STTC", "HYP_CD")
FIELDS = ("sokolow_lyon_3mv", "cornell_2mv", "lateral_strain", "voltage_strain",
          "anchor_missing", "axis_missing", "vcg_missing", "V1.missing", "V3.missing",
          "aVL.missing", "V5.missing", "V6.missing")
COLS = (314, 315, 318, 319, 294, 305, 310, 336, 338, 334, 340, 341)
LIMIT = .02


def _measurements(x):
    """F3 multiplies before clipping individual coordinates to [-6, 6]."""
    if (x.ndim != 2 or x.shape[1] != len(COLS) or not np.isfinite(x).all()
            or np.any((x < 0) | (x > 6)) or np.any(x[:, 2] > 1)
            or not np.isin(x[:, 4:], [0, 1]).all()):
        raise ValueError("Invalid F3 voltage or missing flag")
    s, c, lateral, product = x[:, :4].T
    maximum = np.maximum(s, c)
    lower = np.clip(lateral * maximum, -6., 6.)
    exact = (maximum < 6) | (lateral == 0)
    if (np.any(product < lower - 1e-12)
            or not np.allclose(product[exact], lower[exact], rtol=0., atol=1e-12)):
        raise ValueError("F3 voltage_strain identity failed")
    valid = ~(x[:, 4:10].any(1) | x[:, 10:].all(1))
    return np.column_stack((3 * s, 2 * c)), lateral > 0, valid, int((~exact).sum())


def _fixed(fold):
    with observe.package() as package:
        names = package.inference.FEATURE_NAMES
        if tuple(names[i] for i in COLS) != tuple("f3." + k for k in FIELDS):
            raise ValueError("Changed T morphology order")
    manifest = json.loads((observe.OBS / "manifest.json").read_bytes())
    if manifest["inputs"] != observe.observation_inputs():
        raise ValueError("Changed T observation sources")
    x = np.empty((len(fold), len(COLS)))
    for key, ids in observe.chunks(fold):
        raw = (observe.OBS / (key + ".npz")).read_bytes()
        if sha256(raw).hexdigest() != manifest["hashes"][key]:
            raise ValueError("Changed T observation shard")
        with np.load(BytesIO(raw), allow_pickle=False) as f:
            x[ids] = f["fixed"][:, COLS]
    return _measurements(x)


def _predictions(y, fold):
    rows = json.loads((PUBLIC / "grouped_constraint.json").read_bytes())["folds"]
    score = np.empty(len(y))
    positive = {k: np.zeros(len(y), dtype=bool) for k in ("J", "K")}
    for i in FOLDS:
        held = fold == i
        labels = y[held]
        for name in positive:
            row = rows[name][i]
            with np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as f:
                raw, prob = f["scores"], f["prob"]
            for field, a in (("scores", raw), ("probabilities", prob)):
                if (row["fold"] != i or a.shape != labels.shape or not np.isfinite(a).all()
                        or sha256(a.astype("<f8").tobytes()).hexdigest() != row[field + "_sha256"]):
                    raise ValueError("Drift in published J/K " + field)
            if name == "K":
                score[held] = raw[:, HYP]
            hit = prob[:, HYP] > .5
            positive[name][held] = hit
            for key in GROUPS:
                mask = _groups(labels)[key][1]
                truth = labels[:, HYP]
                counts = dict(positive=(mask & truth).sum(), negative=(mask & ~truth).sum(),
                              fn=(mask & truth & ~hit).sum(), fp=(mask & ~truth & hit).sum())
                if any(row["groups"][key][k] != v for k, v in counts.items()):
                    raise ValueError("Changed diagnosis group or decisions")
    return score, positive["J"], positive["K"]


def _match(score, fold, truth, eligible):
    """Bracket each positive with a higher and lower negative in its own fold."""
    matches = []
    for i in FOLDS:
        keep = eligible & (fold == i)
        neg = np.flatnonzero(keep & ~truth)
        neg = neg[np.argsort(score[neg], kind="stable")]
        values = score[neg]
        for p in np.flatnonzero(keep & truth):
            hi = values.searchsorted(score[p], "right")
            lo = values.searchsorted(score[p], "left") - 1
            if (lo >= 0 and hi < len(neg)
                    and max(score[p] - values[lo], values[hi] - score[p]) <= LIMIT):
                matches.append((p, neg[hi], neg[lo]))
    return np.array(matches, dtype=int).reshape(-1, 3).T


def _median(a):
    return float(np.median(a)) if len(a) > 1 else None


def _contrast(p, n, voltage, fold):
    out = dict(pairs=len(p))
    for key, v in zip(("S", "C"), voltage.T, strict=True):
        delta = v[p] - v[n]
        signs = np.sign(delta)
        votes = [signs[fold[p] == i].sum() for i in np.unique(fold[p])]
        out[key] = dict(median_delta_mv=_median(delta),
                        higher_fraction=float((1 + signs.mean()) / 2) if len(p) else None,
                        folds_positive=int(np.sum(np.array(votes) > 0)),
                        folds_negative=int(np.sum(np.array(votes) < 0)), folds_supported=len(votes))
    return out


def _group(mask, truth, j, k, scores, fold, voltage, strain, valid):
    pos = mask & truth
    matches = _match(scores, fold, truth, mask & valid)
    result = dict(negative=int((mask & ~truth).sum()))
    for key, subset in (("all", pos), ("shared_FN", pos & ~j & ~k), ("new_FN", pos & j & ~k)):
        p, higher, lower = matches[:, subset[matches[0]]]
        row = dict(positive=int(subset.sum()), matched=len(p), median_S_mv=_median(voltage[p, 0]),
                   median_C_mv=_median(voltage[p, 1]))
        for side, n in (("higher_negative", higher), ("lower_negative", lower)):
            cell = dict(distinct_negatives=len(np.unique(n)),
                        median_abs_score_gap=_median(np.abs(scores[p] - scores[n])),
                        all=_contrast(p, n, voltage, fold))
            if key != "new_FN":
                both, neither = strain[p] & strain[n], ~strain[p] & ~strain[n]
                for label, keep in (("both_positive", both), ("both_zero", neither),
                                    ("mixed", ~(both | neither))):
                    cell[label] = _contrast(p[keep], n[keep], voltage, fold)
            row[side] = cell
        result[key] = row
    return result


def analyze():
    labels, fold = observe.index()
    y = labels.astype(bool)
    score, j, k = _predictions(y, fold)
    voltage, strain, valid, bounded = _fixed(fold)
    masks = _groups(y)
    return dict(
        held_out_fit_records=len(y), voltage_strain_lower_bound_only=bounded,
        groups={key: _group(masks[key][1], y[:, HYP], j, k, score, fold, voltage, strain, valid)
                for key in GROUPS},
        definitions=dict(
            scope="Exploratory fit contrasts only. No model fitting or new scores. Groups overlap. "
                  "FN means a HYP positive with calibrated probability <= 0.5. Shared means J and K "
                  "both missed it. New means J detected it and K missed it.",
            eligibility="Both members require an anchor, axis and vector, usable V1, V3 and aVL "
                        "and at least one usable V5 or V6. Positive and negative counts precede filtering.",
            matches="Same fold and diagnosis group. Retain a positive only with two eligible negatives "
                    "at strictly higher (inverted) and lower (correct) K raw scores within 0.02. Take "
                    "the nearest on each side. Stable ascending order, first higher and last lower. "
                    "Negatives can recur. Voltage summaries use only matched records.",
            voltage="S and C are stored Sokolow-Lyon and Cornell voltages restored to mV. F3 stores "
                    "lateral strain times max(S/3,C/2), with each output clipped separately to [-6,6]. "
                    "Check equality except when a voltage reached the cap with positive strain. "
                    "There the product of stored values is only a lower bound.",
            strata="Both positive, both zero and mixed refer to lateral strain >0 versus zero. "
                   "Delta is positive minus negative voltage. Higher fraction gives ties half weight. "
                   "Fold directions compare that fraction to 0.5 in each supported fold. "
                   "Medians with fewer than two observations are null. Empty fractions are null.",
        ))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("k_voltage", analyze())
