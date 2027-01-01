"""Exact balanced matching, same-draw local/background turns and aggregate-only release."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.next_hl import energy_neighbors, p_neighbors as audit, p_shards


@pytest.mark.parametrize("sizes", [(2, 4), (4, 2), (3, 3)])
def test_common_draw_matches_enumeration_and_previous_energy_marginals(sizes):
    a, b = sizes
    n = 2 + a + b
    ids = np.arange(n)
    query, pos, neg = ids < 2, (ids >= 2) & (ids < 2 + a), ids >= 2 + a
    # Repeated matching and diagnostic distances exercise original-order and half ties.
    match = np.array([0, 4, 1, 1, 3, 4, 2, 2], float)[:, None]
    rng = np.random.default_rng(571)
    views = {k + "_" + g: rng.integers(-2, 3, (n, 2)) for k in ("Q", "S") for g in audit.REGIONS}
    result = audit._balanced(match, views, query, pos, neg)
    reference = energy_neighbors._balanced_distances(match, views.values(), query, pos, neg)
    assert list(result["tp_closer"].values()) == pytest.approx(reference.mean(0))
    audit._check_rates(result)
    joint = {k: {x + "_" + y: 0 for x, y in product(audit.OUTCOMES, repeat=2)} for k in audit.PAIRS}
    draws = 0
    for i, tp, tn in product(ids[query], combinations(ids[pos], min(a, b)), combinations(ids[neg], min(a, b))):
        p = min(tp, key=lambda j: abs(match[j, 0] - match[i, 0]))
        m = min(tn, key=lambda j: abs(match[j, 0] - match[i, 0]))

        def closer(key):
            x = views[key]
            d = ((x[p] - x[i]) ** 2).sum() - ((x[m] - x[i]) ** 2).sum()
            return "tp" if d < 0 else "tn" if d > 0 else "tie"

        for k, (left, right) in audit.PAIRS.items():
            joint[k][closer(left) + "_" + closer(right)] += 1
        draws += 1
    for k, counts in joint.items():
        assert result["joint"][k] == pytest.approx({key: value / draws for key, value in counts.items()})


def test_tied_marginals_do_not_imply_independent_or_identical_turns():
    match = np.arange(4)[:, None]
    ids = np.arange(4)
    views = {k + "_" + g: match for k in ("Q", "S") for g in audit.REGIONS}
    views["Q_local"] = np.array([0., 1., 0., 2.])[:, None]
    views["Q_background"] = np.array([0., 1., 2., 0.])[:, None]
    r = audit._balanced(match, views, ids == 0, ids == 1, ids >= 2)
    assert r["tp_closer"]["Q_local"] == r["tp_closer"]["Q_background"] == .5
    assert r["joint"]["Q"]["tp_tn"] == r["joint"]["Q"]["tn_tp"] == .5
    assert r["joint"]["Q"]["tp_tp"] == r["joint"]["Q"]["tn_tn"] == 0
    empty = audit._balanced(match, views, ids < 0, ids == 1, ids >= 2)
    assert empty == dict(n=0, tp_closer=None, joint=None)
    assert audit._pool([dict(**empty, omitted=2), dict(**r, omitted=1)]) == dict(**r, omitted=3)
    with pytest.raises(ValueError, match="pools"):
        audit._balanced(match, views, ids == 1, ids == 1, ids >= 2)
    with pytest.raises(ValueError, match="pools"):
        audit._balanced(match, views, ids == 0, ids < 0, ids >= 2)


def test_mixed_labels_and_positive_control_eligibility():
    y = np.array([[0, 1, 0, 0, 0], [0, 1, 0, 0, 1], [1, 1, 0, 1, 0], [1, 0, 0, 0, 0],
                  [1, 0, 0, 1, 0], [0, 0, 0, 1, 0], [1, 1, 0, 0, 0]], bool)
    groups = audit._masks(y)
    assert np.flatnonzero(groups["MI_only"][1]).tolist() == [0, 5]
    assert np.flatnonzero(groups["MI_vs_NORM"][1]).tolist() == [0, 1, 2, 3, 6]
    assert np.flatnonzero(groups["MI_single_vs_NORM"][1]).tolist() == [0, 3, 6]
    assert np.flatnonzero(groups["MI_other_vs_NORM"][1]).tolist() == [1, 2, 3]


def test_each_query_has_one_vote_even_when_folds_differ_in_size():
    match = np.array([[0.], [1.], [1.], [0.], [1.]])
    ids = np.arange(len(match))
    views = {k + "_" + g: match for k in ("Q", "S") for g in audit.REGIONS}
    rows = [dict(omitted=0, **audit._balanced(match, views, q, ids == 3, ids == 4))
            for q in (ids == 0, (ids == 1) | (ids == 2))]
    pooled = audit._pool(rows)
    assert pooled["n"] == 3
    assert pooled["tp_closer"]["Q_background"] == 1 / 3
    assert pooled["joint"]["S"]["tn_tn"] == 2 / 3


def test_original_shifted_and_missing_background_distances():
    q = np.array([[[1., 0.], [.5, .5], [0., 1.]], [[0., 0.]] * 3])
    strips = p_shards.Strips(np.arange(2), np.array([[True, False], [False, False]]),
                             q, q[..., None], np.array([.5, .5]))
    views = audit._views(strips)
    for k in ("Q", "S"):
        np.testing.assert_array_equal(views[k + "_local"], views[k + "_shift_background"])
        np.testing.assert_array_equal(views[k + "_background"], views[k + "_shift"])
        np.testing.assert_array_equal(views[k + "_local"][0], [1., 0.])
        np.testing.assert_allclose(views[k + "_full"][0], np.full(2, 1 / np.sqrt(2)))
    assert not any(a[1].any() for a in views.values())


def test_release_counts_and_turn_reconciliation():
    report = audit._read("p_neighbors")
    audit.check_public(report)
    for key, panel in report["groups"].items():
        audit._check_rates(panel["total"])
        assert panel["total"]["n"] == sum(r["n"] for r in panel["folds"])
    report["groups"]["MI_only"]["folds"][0]["joint"]["S"]["tp_tn"] += .01
    with pytest.raises(ValueError, match="joint"):
        audit.check_public(report)
