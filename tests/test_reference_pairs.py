"""Synthetic MyCAD archive members only. No reference or PTB-XL assets."""

import json

import numpy as np
import pytest

from harness import metrics
from scripts.reference_pairs import HYBRID, LATE_CLASS, LATE_SCALAR, OPT12, OPT24, OPT36, reference_pairs


def _inputs(rows=(27, 31)):
    rng = np.random.default_rng(905)
    reference = {}
    weights = {
        c: {"w_36": .02, "w_12": .48, "w_24": .5, "val_auroc": .8}
        for c in metrics.SUPERCLASS_NAMES
    }
    args = dict(reference=reference, class_names=list(metrics.SUPERCLASS_NAMES),
                hybrid_weights=weights, expected_rows=rows, n_bootstrap=4)
    for part, hl, n in zip(("val", "test"), ("dev", "test"), rows, strict=True):
        y = ((np.arange(n)[:, None] + np.arange(5)) % 5 < 2).astype(np.int64)
        reference[f"fold10__y_{part}_true"] = y.astype(np.int8)
        args[hl + "_y"] = y
        args[hl + "_p"] = rng.random(y.shape)
        ps = {k: rng.random(y.shape, dtype=np.float32) for k in (OPT36, OPT12, OPT24)}
        # float32(.3) > .3, but it does not exceed the rounded stored threshold.
        ps[OPT12][:, 0] = np.where(y[:, 0], .3, .2)
        # The true Hybrid positives exceed .5 but serialize to exactly .5.
        for k in ps:
            above = np.nextafter(np.float32(.5), np.float32(1)) if k == OPT36 else .5
            ps[k][:, 1] = np.where(y[:, 1], above, .4)
        ps[HYBRID] = (ps[OPT36].astype(float) * .02 + ps[OPT12].astype(float) * .48
                      + ps[OPT24].astype(float) * .5)
        for k, p in ps.items():
            reference[f"{k}__y_{part}_prob"] = p.astype(np.float32)
            if part == "val":
                reference[k + "__val_tuned_thr"] = metrics.tune_thresholds_f1(y, p).astype(np.float32)
    args["thresholds"] = metrics.tune_thresholds_f1(args["dev_y"], args["dev_p"])
    return args


def test_shared_draws_exact_pairing_and_separate_equal_weight_b3(monkeypatch):
    args = _inputs()
    ref = args["reference"]
    y, p, t = args["test_y"], args["test_p"], args["thresholds"]
    val12, test12 = ref["opt_fold10_12__y_val_prob"], ref["opt_fold10_12__y_test_prob"]
    t12 = metrics.tune_thresholds_f1(args["dev_y"], val12)
    assert t12[0] == .3 < float(ref["opt_fold10_12__val_tuned_thr"][0])
    assert metrics.tune_thresholds_f1(args["dev_y"], ref[HYBRID + "__y_val_prob"])[1] == .495
    assert ref[HYBRID + "__val_tuned_thr"][1] == .5
    b3_t = metrics.tune_thresholds_f1(args["dev_y"], .5 * (args["dev_p"] + val12))
    expected = metrics.paired_bootstrap(y, p, test12, t, t12, n_bootstrap=4)
    b3 = metrics.paired_bootstrap(y, .5 * (p + test12), test12, b3_t, t12, n_bootstrap=4)
    original = metrics.compute_bootstrap_draws
    calls = []

    def observe(y_true, y_prob, thresholds, indices):
        calls.append((y_prob, indices))
        return original(y_true, y_prob, thresholds, indices)

    monkeypatch.setattr(metrics, "compute_bootstrap_draws", observe)
    for a in (*args.values(), *ref.values()):
        if isinstance(a, np.ndarray):
            a.flags.writeable = False
    result = reference_pairs(**args, include_b3=True)
    assert len(calls) == 6 and sum(q is p for q, _ in calls) == 1
    assert all(i is calls[0][1] for _, i in calls)
    np.testing.assert_array_equal(calls[0][1], metrics.bootstrap_indices(len(y), 4, 2026))
    a = result["track_a"]
    assert not a["unavailable"]
    assert set(a["references"]) == {OPT12, OPT24, OPT36, HYBRID}
    assert a["references"][HYBRID]["f1_05_MI"]["point"] == 1.
    assert a["references"][OPT12]["f1_vt_NORM"]["point"] == 1.
    assert a["hl"] == expected["model_a"]
    assert a["references"][OPT12] == expected["model_b"]
    assert result["track_b3"]["b3"] == b3["model_a"]
    assert result["track_b3"]["dev_thresholds"] == dict(zip(metrics.SUPERCLASS_NAMES, b3_t))
    monkeypatch.setattr(metrics, "compute_bootstrap_draws", original)
    mixed = .5 * (p + test12)
    vs_hl = metrics.paired_bootstrap(y, mixed, p, b3_t, t, n_bootstrap=4)

    def hybrid(part):
        return sum(ref[k + "__y_" + part + "_prob"].astype(float) * w
                   for k, w in zip((OPT36, OPT12, OPT24), (.02, .48, .5)))

    ht = metrics.tune_thresholds_f1(args["dev_y"], hybrid("val"))
    vs_hybrid = metrics.paired_bootstrap(y, mixed, hybrid("test"), b3_t, ht, n_bootstrap=4)
    for field in ("metrics", "n_valid_pairs"):
        assert a["hl_minus_reference"][OPT12][field] == expected[field]
        assert result["track_b3"]["b3_minus_opt_fold10_12"][field] == b3[field]
        assert result["track_b3"]["b3_minus_hl"][field] == vs_hl[field]
        assert result["track_b3"]["b3_minus_hybrid"][field] == vs_hybrid[field]
    json.dumps(result, allow_nan=False)


def test_b3_still_compares_with_both_components_without_hybrid():
    args = _inputs()
    del args["hybrid_weights"]
    result = reference_pairs(**args, include_b3=True)
    assert HYBRID in result["track_a"]["unavailable"]
    assert "b3_minus_hybrid" not in result["track_b3"]
    assert {"b3_minus_opt_fold10_12", "b3_minus_hl"} <= result["track_b3"].keys()


@pytest.mark.parametrize("key", [LATE_SCALAR, LATE_CLASS])
def test_optional_two_way_fusions_replay_before_pairing(key):
    args = _inputs()
    ref = args["reference"]
    w = .975 if key == LATE_SCALAR else np.array([.97, .92, .93, 1., .99])
    pairs = [{"w_12": float(v), "w_24": round(1. - float(v), 6)} for v in np.atleast_1d(w)]
    weights = pairs[0] if key == LATE_SCALAR else dict(zip(metrics.SUPERCLASS_NAMES, pairs))
    args["late_weights"] = {key: weights}
    for part in ("val", "test"):
        suffix = f"__y_{part}_prob"
        p = w * ref[OPT12 + suffix] + (1. - w) * ref[OPT24 + suffix]
        ref[key + suffix] = p.astype(np.float32)
        if part == "val":
            thr = metrics.tune_thresholds_f1(args["dev_y"], p)
            ref[key + "__val_tuned_thr"] = thr.astype(np.float32)
    expected = metrics.paired_bootstrap(args["test_y"], args["test_p"], p,
                                        args["thresholds"], thr, n_bootstrap=4)
    result = reference_pairs(**args)["track_a"]
    assert result["references"][key] == expected["model_b"]
    assert result["hl_minus_reference"][key]["metrics"] == expected["metrics"]
    ref[key + "__y_test_prob"][0, 0] = 1.
    assert "probabilities" in reference_pairs(**args)["track_a"]["unavailable"][key]
    pairs[0]["w_24"] = .033
    assert "0.005" in reference_pairs(**args)["track_a"]["unavailable"][key]


@pytest.mark.parametrize("part", ["val", "test"])
def test_labels_checked_before_resampling(part):
    args = _inputs()
    y = args["reference"][f"fold10__y_{part}_true"]
    y[[0, 1]] = y[[1, 0]]
    with pytest.raises(ValueError, match="row/column order"):
        reference_pairs(**args)


@pytest.mark.parametrize("case", ["classes", "width", "counts", "empty", "nan", "range",
                                  "key", "precision", "ref_thr", "hl_thr"])
def test_reject_alignment_and_threshold_errors(case):
    args = _inputs()
    ref = args["reference"]
    if case == "classes":
        args["class_names"].reverse()
    elif case == "width":
        args["dev_p"] = args["dev_p"][:, :-1]
    elif case == "counts":
        del args["expected_rows"]
    elif case == "empty":
        args["test_y"][0] = 0
    elif case == "nan":
        args["test_p"][0, 0] = np.nan
    elif case == "range":
        ref[OPT36 + "__y_test_prob"][-1, 3] = 1.1
    elif case == "key":
        del ref[OPT12 + "__y_val_prob"]
    elif case == "precision":
        ref[OPT24 + "__y_val_prob"] = ref[OPT24 + "__y_val_prob"].astype(np.float64)
    elif case == "ref_thr":
        t = ref[OPT24 + "__val_tuned_thr"]
        t[1] = np.nextafter(t[1], np.float32(1.))
    else:
        args["thresholds"][0] += .005
    with pytest.raises(ValueError):
        reference_pairs(**args)


@pytest.mark.parametrize(("case", "reason"), [("missing", "Missing original"), ("weight", "simplex"),
                                               ("test", "test probabilities"), ("dev", "dev thresholds")])
def test_hybrid_ambiguity_does_not_contaminate_single_models(case, reason):
    args = _inputs()
    ref = args["reference"]
    if case == "missing":
        del args["hybrid_weights"]
    elif case == "weight":
        args["hybrid_weights"]["MI"]["w_36"] = .01
    elif case == "test":
        ref[HYBRID + "__y_test_prob"][-1, 2] = 0.
    else:
        ref[HYBRID + "__val_tuned_thr"][0] = 0.
    report = reference_pairs(**args)
    assert "track_b3" not in report
    assert set(report["track_a"]["hl_minus_reference"]) == {OPT12, OPT24, OPT36}
    assert reason in report["track_a"]["unavailable"][HYBRID]


def test_undefined_intervals_use_json_null_without_dropping_draws():
    args = _inputs((5, 5))
    args["n_bootstrap"] = 8
    report = reference_pairs(**args)
    pair = report["track_a"]["hl_minus_reference"][OPT12]
    assert pair["n_valid_pairs"]["macro_auroc"] < 8
    assert pair["metrics"]["macro_auroc"]["ci95_low"] is None
    json.dumps(report, allow_nan=False)
