"""Synthetic score swaps, pair ties and training-only matching for the K review."""

import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import k_cases as review


def _example():
    truth = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    raw = np.array([[.50, .65, .20, .68, .20, .60],
                    [.55, .40, .35, .60, .30, .35]])
    cuts = np.array([.5, .4])
    prob = expit(raw - cuts[:, None])
    locks = [dict(positive=4, negative=2, pairs=8, fn=2, fp=1, loss=2.5),
             dict(positive=4, negative=2, pairs=8, fn=2, fp=0, loss=.5)]
    return truth, raw, prob, cuts, locks


def test_strict_threshold_and_both_replacement_orders():
    row, _ = review._account(*_example())
    errors = row["errors"]
    assert errors["old"] == dict(fn=2, fp=1)
    assert errors["score_only"] == dict(fn=2, fp=0)
    assert errors["cut_only"] == dict(fn=1, fp=1)
    assert errors["new"] == dict(fn=2, fp=0)
    assert errors["mean_score_effect"] == dict(fn=.5, fp=-1)
    assert errors["mean_cut_effect"] == dict(fn=-.5, fp=0)
    assert row["counts"]["positive"] == dict(wins=1, losses=1, both_wrong=1, both_correct=1)
    assert row["counts"]["negative"] == dict(wins=1, losses=0, both_wrong=0, both_correct=1)


def test_same_positive_ranking_includes_fp_controls_and_half_loss():
    row, _ = review._account(*_example())
    ranks = row["positive_ranking"]
    assert ranks["both_wrong"] == dict(fixed=1., introduced=0., net=1., better=1, worse=0, unchanged=0)
    assert ranks["wins"]["net"] == 1.
    assert ranks["losses"]["unchanged"] == 1
    assert row["net"] == 2.
    # Two equally costly ties can be broken on different pairs, with zero net.
    raw = np.array([[.2, .2, .5], [.2, .5, .2]])
    states = review._states(np.array([True, False, False]), *raw)
    rank, losses = review._rank(np.array([True, False, False]), raw, states)
    assert rank["both_wrong"]["fixed"] == rank["both_wrong"]["introduced"] == .5
    assert losses == [1.5, 1.5]


def test_decision_and_release_drift_are_rejected():
    truth, raw, prob, cuts, locks = _example()
    with pytest.raises(ValueError, match="cut"):
        review._account(truth, raw, prob, cuts - .01, locks)
    locks[1]["loss"] += .5
    with pytest.raises(ValueError, match="Registered"):
        review._account(truth, raw, prob, cuts, locks)


def test_matching_is_stable_and_handles_no_eligible_control():
    pool = np.array([False, True, True])
    x = np.array([[0., 0.], [1., 1.], [-1., -1.]])
    assert review._nearest(x, [0], pool) == {0: (1, 1.)}
    assert review._nearest(x, [0], np.zeros(3, bool)) == {}
    assert review._nearest(x[:, :0], [0], pool) == {}


def test_fold_local_scaling_correct_controls_and_private_ledger(monkeypatch):
    truth, raw, _, cuts, bounds = _example()
    fold = np.repeat(review.FOLDS, 8)
    ids = np.flatnonzero(fold == 2)
    labels = np.zeros((len(fold), 5), bool)
    labels[:, 3] = True  # All rows are in HYP_CD.
    labels[ids[:6], 4] = truth
    labels[ids[6:], 2] = True  # Very close controls, outside HYP_no_STTC.
    labels[ids[6], 4] = True
    t = np.zeros((len(fold), 1895))
    z = np.zeros((len(fold), 639))
    t[ids, 0] = np.r_[raw[0], .7, .2]
    z[ids, -1] = np.r_[raw[1], .65, .1]
    t[ids, 1] = [3, 0, 1, 8, 1, 2, 3, 3]
    t[fold != 2, 1] = np.tile([0., 2.], 16)  # Only training-variable column, SD = 1.
    monkeypatch.setattr(review.nested, "t_matrix", lambda held, f: t)

    def read(name, outer, x, extra, lock):
        new = int(name == "K")
        coeff = np.zeros((2534, 5))
        coeff[-new, 4] = 1.
        scores = np.column_stack((x, extra)) @ coeff
        cut = np.full(5, cuts[new])
        return dict(scores=scores, prob=expit(scores - cut), coef=coeff, cut=cut,
                    slope=np.ones(5), offset=-cut)

    monkeypatch.setattr(review, "_read", read)
    empty = dict(positive=0, negative=0, pairs=0, fn=0, fp=0, loss=0.)
    locks = {}
    for name in ("T", "J", "K"):
        bound = bounds[int(name == "K")]
        cd = dict(bound, positive=5, negative=3, pairs=15)
        # The extra negative ties the old .2 positive.
        cd["loss"] += .5 if name != "K" else 0.
        locks[name] = {2: dict(groups=dict(HYP_no_STTC=bound, HYP_CD=cd, STTC_MI=empty))}
    args = (2, labels, fold, z, list(range(len(review.PROXIES))), locks)
    public, audit = review._fold(*args)
    assert "fit_index" not in json.dumps(public)
    rows = audit["cases"]["J"]["HYP_no_STTC"]
    assert [r["case"]["fit_index"] for r in rows] == [16, 17, 18, 21]
    assert rows[0]["tp"]["fit_index"] == 19 and rows[0]["tp"]["distance"] == 5
    assert rows[0]["tn"]["fit_index"] == 20 and rows[0]["tn"]["distance"] == 2
    assert audit["cases"]["J"]["HYP_CD"][0]["tp"]["fit_index"] == 22
    gap = rows[0]["tn"]["gap"]
    assert gap["morphology"] == pytest.approx(-.3)
    assert gap["qr"] == pytest.approx(.25)
    assert gap["new"] == pytest.approx(.25)
    assert review._summary(rows)["case"] is None
    summary = review._summary([rows[0]] * 5)
    assert summary["case"]["new_scores"] == .55
    assert summary["tp"]["mean"] is summary["tp"]["gap"] is None
    assert "fit_index" not in json.dumps(summary)
    t[fold != 2, 1] = 0.
    assert all(row["tp"] is None and row["tn"] is None
               for row in review._fold(*args)[1]["cases"]["J"]["HYP_no_STTC"])
