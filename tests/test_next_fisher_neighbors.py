"""Check exact matching against explicit subsets and independently published totals."""

from itertools import combinations
import json

import numpy as np
import pytest

from scripts.next_hl import fisher_neighbors as fn


@pytest.mark.parametrize("draw", [1, 2, 4, 5])
@pytest.mark.parametrize("exclude", [None, [1., 0, 0, 0, 0, 0], [0, .3, .1, 0, .2, 0]])
def test_balanced_minimum_matches_enumeration(draw, exclude):
    excluded = None if exclude is None else np.array(exclude)
    mass = [] if exclude is None else list(enumerate(exclude))
    result = np.zeros(6)
    for partner, weight in [*mass, (-1, 1 - sum(exclude or []))]:
        choices = list(combinations([i for i in range(6) if i != partner], draw))
        for subset in choices:
            result[subset[0]] += weight / len(choices)
    np.testing.assert_allclose(fn._balanced(6, draw, excluded), result, rtol=0, atol=2e-15)


def test_invalid_sampling_and_training_columns():
    with pytest.raises(ValueError, match="draw"):
        fn._balanced(3, 4)
    with pytest.raises(ValueError, match="exclusion"):
        fn._balanced(3, 1, np.array([.7, .5, 0.]))
    with pytest.raises(ValueError, match="scale"):
        fn._scaled(np.ones((3, 2)), [0, 1], [2])


def test_scale_uses_training_only_and_equal_block_weight():
    t, z = np.zeros((4, 1895)), np.zeros((4, 639))
    t[:, [0, 1351]] = [[-1, -1], [1, 1], [2, 2], [4, 4]]
    t[:, 583] = [-1, 1, 0, 6]
    t[:, 967] = [-2, 2, 0, 2]
    t[-1, 584] = 1e9  # constant in training
    z[:, 0] = [-1, 1, 0, 4]
    z[:, 351] = [-1, 1, 0, 1e8]  # repolarization excluded
    base, first, second = fn._views(t, z, [0, 1], [2, 3])
    distances = [np.linalg.norm(v[1] - v[0]) for v in (base, first, second)]
    np.testing.assert_allclose(distances, [np.sqrt((4 + 16) / 2), 6., 1.])


def test_tie_order_self_and_partner_exclusion_and_rescoring():
    # The query is itself a stable TP. TN 2 is the original partner. The two
    # remaining TN tie on the base view, but have different Fisher coordinates.
    distances = np.array([[0., 0., 0.], [2., 3., 5.], [1., 0., 1.],
                          [3., 6., 2.], [3., 1., 5.], [4., 1., 3.]])
    scores = np.zeros((2, 6, 3))
    scores[1, 0] = [1., -2., 3.]
    scores[1, 2] = [2., 0., 5.]
    scores[1, 3] = [0., 1., 4.]
    scores[1, 4] = [2., -4., 2.]
    result = fn._match(0, distances, scores, np.array([0, 1]), np.array([2, 3, 4]),
                       np.array([0., 0., 1., 0., 0., 0.]))
    assert result["tp_rms"]["match"] == 2
    assert result["tn_rms"] == dict(match=3., first=3.5, second=3.5)
    assert result["tp_closer"] == dict(match=1., first=.5, second=.25)
    assert result["turns_to_tn"] == dict(first=.5, second=.5)
    assert result["paired_gap"]["K_raw"] == -2.
    assert result["tn_gap"]["K_raw"] == 0.
    assert result["tn_gap"]["first_alone"] == result["tn_gap"]["second_alone"] == .5
    # Two retained TP imply a two-TN draw, forcing the tie to resolve by input order.
    r = fn._match(0, distances, scores, np.array([0, 1, 5]), np.array([2, 3, 4]),
                  np.array([0., 0., 1., 0., 0., 0.]))
    assert r["tn_rms"]["first"] == 6.


def test_shared_mass_half_ties_and_flips_have_different_denominators():
    truth = np.arange(10) < 4
    raw = np.array([[0., .6, .8, .9, .4, 0., -.1, -.2, .1, .7],
                    [0., .3, .8, .9, .4, .1, -.1, -.2, .1, .7]])
    v = np.arange(10.)[:, None]
    values = np.stack([raw * .1, raw * .2, raw], axis=-1)
    events, counts = fn._queries(truth, raw, raw > .5, [v] * 3, values, True)
    assert counts == dict(tp=2, tn=5)
    assert [mass for mass, _ in events["shared_pairs"]] == [3.5, 1.]
    assert len(events["shared_fn"]) == len(events["new_fn"]) == 1
    totals = fn._summary(events["shared_pairs"])
    assert totals["mass"] == 4.5
    assert totals["paired_gap"]["J_raw"] == pytest.approx(-1.3 / 4.5)
    with pytest.raises(ValueError, match="mass"):
        fn._audit(totals, {"mass": 5})


def test_released_pair_and_miss_accounting():
    result = json.loads((fn.PUBLIC / "fisher_neighbors.json").read_bytes())
    prior = json.loads((fn.PUBLIC / "k_attribution.json").read_bytes())["groups"]
    assert [f["outer"] for f in result["folds"]] == list(fn.FOLDS)
    for g, count in zip(fn.GROUPS, (564, 272, 646), strict=True):
        totals = result["groups"][g]
        fn._audit(totals["shared_pairs"], prior[g]["total"]["shared"])
        assert totals["shared_fn"]["mass"] == count
        folds = [f["groups"][g] for f in result["folds"]]
        for kind in ("shared_pairs", "shared_fn"):
            weight = np.array([f[kind]["mass"] for f in folds])
            assert totals[kind]["mass"] == weight.sum()
            for view in fn.VIEWS:
                rates = [f[kind]["tp_closer"][view] for f in folds]
                assert totals[kind]["tp_closer"][view] == pytest.approx(np.average(rates, weights=weight))
    assert result["groups"]["HYP_no_STTC"]["new_fn"]["mass"] == 43
