"""Descriptive audit of the five existing MI triplets. No fitting or rematching."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth
from policies.candidates.next_c.features import _C_LEFT, _C_RIGHT, features as c_features
from . import neighbors
from .blocks import load_blocks
from .c_cube import SLICES, locked_rows, publish
from .observe import index, raw_data, training_indices, verify_raw
from .split import FOLDS, PUBLIC

ROLES = ("fn", "tp", "tn")


def _longest(lead):
    """Reference scan of a bounded lead, returning a half-open sample interval."""
    best = (-1, -1)
    count = 0
    for i, voltage in enumerate(lead[:30]):
        if voltage > .035:
            break
        count = count + 1 if voltage < -.025 else 0
        if count >= 6 and count > best[1] - best[0]:
            best = (i + 1 - count, i + 1)
    return best


def _intervals(x):
    """Follow C's preprocessing. Read only observed, valid QRS windows."""
    x = np.asarray(x, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    if not centers.size:
        return np.empty((0, 12, 2), int)
    idx = centers[:, None] + np.arange(-80, 81)
    beats = np.ascontiguousarray(x[:, idx].transpose(1, 0, 2))
    beats[:, ~ok] = 0.
    beats = _a_smooth(beats, 3, axis=2)
    beats -= beats[:, :, 25:41].mean(axis=2, keepdims=True)
    spans = [[_longest(lead[a:b]) for lead in beat]
             for beat, (a, b) in zip(beats, _a_bounds(beats, ok)) if a >= 0]
    return np.asarray(spans, dtype=int).reshape(-1, 12, 2)


def _lags(spans, shifted=False):
    """Shift the entire right-hand sequence, keeping missing beats in place in that sequence."""
    left, right = spans[:, _C_LEFT], spans[:, _C_RIGHT]
    if shifted:
        right = np.roll(right, 1, axis=0)
    present = (left[:, :, 0] >= 0) & (right[:, :, 0] >= 0)
    return [2 * (right[m, j] - left[m, j]) for j, m in enumerate(present.T)]


def _coverage(records):
    slots = [a for row in records for a in row]
    repeated = [a for a in slots if len(a) >= 2]
    return dict(paired_beats=sum(map(len, slots)), supported_slots=sum(len(a) > 0 for a in slots),
                repeated_slots=len(repeated),
                records_with_repeated_slot=sum(any(len(a) >= 2 for a in row) for row in records),
                **{name + "_all_strictly_same_direction":
                   sum(bool((a[:, j] > 0).all() or (a[:, j] < 0).all()) for a in repeated)
                   for j, name in enumerate(("entry", "exit"))})


def _change(before, after, sync_equal=None):
    """Compare only repeated slots in both strips or alignments. No missing-to-zero conversion."""
    both = changed = records = equal = equal_changed = 0
    medians = np.zeros(2, int)
    directions = np.zeros(2, int)
    for i, (row, other) in enumerate(zip(before, after, strict=True)):
        count = 0
        for j, (a, b) in enumerate(zip(row, other, strict=True)):
            if min(len(a), len(b)) < 2:
                continue
            both += 1
            med = np.median(a, axis=0) != np.median(b, axis=0)
            signs = ((a > 0).mean(0) != (b > 0).mean(0)) | ((a < 0).mean(0) != (b < 0).mean(0))
            medians += med
            directions += signs
            differs = bool((med | signs).any())
            count += differs
            if sync_equal is not None and sync_equal[i, j]:
                equal += 1
                equal_changed += differs
        records += count > 0
        changed += count
    result = dict(both_repeated=both, changed_slots=changed, comparisons_with_change=records,
                  entry_median_changed=int(medians[0]), exit_median_changed=int(medians[1]),
                  entry_direction_changed=int(directions[0]), exit_direction_changed=int(directions[1]))
    if sync_equal is not None:
        result.update(c_sync_equal=equal, changed_despite_equal_sync=equal_changed)
    return result


def _distance(vectors, scale):
    keep = scale > 0
    if not keep.any():
        raise ValueError("No variable C measurements")
    delta = (vectors[1:, keep] - vectors[0, keep]) / scale[keep]
    return np.sqrt(np.square(delta).mean(axis=1))


def _measure(samples, raw, c, fold):
    distances = {"T": []}
    spans = {role: [] for role in ROLES}
    matched = []
    for outer, row in zip(FOLDS, samples, strict=True):
        ids = [row[key]["fit_index"] for key in ROLES]
        if len(set(ids)) != 3 or not (fold[ids] == outer).all():
            raise ValueError("Triplet is not within one held-out fold")
        distances["T"].append([row[key]["distance"] for key in ROLES[1:]])
        scale = neighbors._scale(c[training_indices(fold, (outer,))])
        matched.append(c[ids])
        for block, cols in {"C93": slice(None), **SLICES}.items():
            distances.setdefault(block, []).append(_distance(c[ids, cols], scale[cols]))
        for key, i in zip(ROLES, ids):
            x = raw[i]
            np.testing.assert_array_equal(c_features(x)[0], c[i])
            spans[key].append(_intervals(x))
    rms = {}
    for key, pairs in distances.items():
        tp, tn = np.asarray(pairs).T
        rms[key] = dict(median_tp=float(np.median(tp)), median_tn=float(np.median(tn)),
                        closer_tp=int((tp < tn).sum()), closer_tn=int((tp > tn).sum()))
    sync = np.array(matched)[:, :, SLICES["s"]].reshape(len(samples), 3, 8, 2)
    real = {role: [_lags(a) for a in rows] for role, rows in spans.items()}
    roles = {}
    for key, rows in spans.items():
        shifted = [_lags(a, True) for a in rows]
        positives = {model: sum(row[key]["prob"][model] > .5 for row in samples) for model in ("T", "C")}
        roles[key] = dict(mi_positive=positives, valid_beats=sum(map(len, rows)),
                          same=_coverage(real[key]), shifted=_coverage(shifted),
                          shift_change=_change(real[key], shifted))
    controls = {}
    for k, key in enumerate(ROLES[1:], 1):
        same = (sync[:, 0] == sync[:, k]).all(axis=2)
        controls[key] = _change(real["fn"], real[key], same)
        controls[key]["fn_ranked_higher"] = {
            model: sum(row["fn"]["prob"][model] > row[key]["prob"][model] for row in samples)
            for model in ("T", "C")}
    return dict(distances=rms, roles=roles, fn_vs_control=controls)


def analyze():
    verify_raw()
    locked_rows()
    public, details = neighbors.analyze()  # verifies fold-local inputs and replays the six existing heads
    saved = json.loads((PUBLIC / "neighbors.json").read_bytes())["groups"]["MI_only"]
    if public["groups"]["MI_only"] != saved or saved["totals"]["matched_both"] != len(FOLDS):
        raise ValueError("MI neighbor replay mismatch")
    samples = [row["groups"]["MI_only"] for row in details]
    report = _measure(samples, raw_data(), load_blocks(["C"])["C"], index()[1])
    return dict(triplets=len(samples), selection="Five fit MI_only triplets locked by neighbors.json. "
                "FN shared by T/A/B/C/D/E, nearest T-correct TP and TN within each fold. MI positive if p > 0.5.",
                distance="FN to each original control. RMS in T or the indicated C columns alone, "
                "scaled by outer training population SD without constants. t, p, s as in c_preregister.md.",
                interval="C preprocessing. Earliest longest run below -0.025 mV, >=6 samples before "
                "first >0.035 mV or 60 ms or QRS end. Half-open endpoints may be clipped.",
                order="One slot per strip and C lead pair. Sum paired beats across slots. Repeated means "
                ">=2 paired beats. Shift right lead by +1 valid QRS beat cyclically including missing runs. "
                "Compare median right-minus-left lags and fractions >0 and <0 only in slots repeated in both. "
                "Equal C sync requires exact equality of both same-pair C synchronization columns.",
                scope="Outcome-selected examples only. No prevalence or diagnostic performance inference.",
                **report)


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("order_cases", analyze())
