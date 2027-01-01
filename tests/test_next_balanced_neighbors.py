"""Synthetic checks for the equal-pool diagnostic, without reading fit caches."""

from itertools import combinations, combinations_with_replacement, product
import json

import numpy as np
import pytest

from scripts.next_hl import balanced_neighbors as b


def test_probabilities_match_every_subset_including_duplicate_distances():
    pools = [p for size in range(1, 5) for p in combinations_with_replacement(range(3), size)]
    for tp, tn in product(pools, repeat=2):
        k = min(len(tp), len(tn))
        counts = np.zeros(3)
        for pos, neg in product(combinations(tp, k), combinations(tn, k)):
            counts[1 + np.sign(min(neg) - min(pos))] += 1
        np.testing.assert_array_equal(b.probabilities(tp, tn), counts / counts.sum())


def test_combination_counts_may_exceed_float_range():
    tp, tn = np.ones(1000), np.full(2000, 2.)
    tn[0] = 0
    assert b.probabilities(tp, tn) == (.5, 0., .5)
    # A rare tie must survive even if the strict-win probability rounds to 1.
    tn[:80] = 0
    tn[80] = 1
    assert b.probabilities(tp, tn)[1] > 0.


@pytest.mark.parametrize("bad", [[], [[.1]], [-.1], [np.nan], [np.inf]])
def test_invalid_pool_is_not_a_tie(bad):
    with pytest.raises(ValueError, match="distance"):
        b.probabilities([.2], bad)


def test_original_anchor_both_neighbors_and_all_misses():
    # Row 2 is rescued by E, row 8 lacks CD. A column constant in training
    # would otherwise move the negative neighbors far away.
    y = np.zeros((9, 5), int)
    y[:8, 3] = y[:5, 4] = y[8, 1] = 1
    x = np.column_stack(([0., .5, .1, 2., 3., -1., -2., -4., .1], [0.] * 5 + [50.] * 4))
    p = np.zeros((9, 5))
    p[:, 4] = [.5, .4, .4, .6, .7, .3, .4, .5, .1]
    prob = {name: p.copy() for name in b.MODELS}
    prob["E"][2, 4] = .51
    prior = dict(shared_fn=2, t_tp=2, t_tn=3, active_columns=1, fn=dict(fit_index=0),
                 tp=dict(fit_index=30, distance=2.), tn=dict(fit_index=50, distance=1.))
    args = y, np.arange(9) * 10, x, np.array([1., 0.]), prob, "HYP_CD"
    rows = b._group(*args, prior)
    assert rows == [(True, True, False, 2/3, 1/3, 0.), (False, False, True, 0., 2/3, 1/3)]
    result = b._summary(rows)
    assert result["full_closer_tn"] == result["full_ties"] == 1
    assert result["balanced_p_closer_tn"] == 1/3
    assert result["balanced_p_tie"] == .5
    assert result["balanced_p_closer_tp"] == 1/6
    with pytest.raises(ValueError, match="anchor or pool"):
        b._group(*args, {**prior, "fn": dict(fit_index=10)})
    with pytest.raises(ValueError, match="nearest neighbor"):
        b._group(*args, {**prior, "tn": dict(fit_index=60, distance=2.)})
    with pytest.raises(ValueError, match="aggregate"):
        b._summary(rows[:1])


def test_cli_replays_each_held_group_and_refuses_drift(tmp_path, monkeypatch):
    private, public = tmp_path / "private", tmp_path / "public"
    private.mkdir()
    public.mkdir()
    monkeypatch.setattr(b, "PRIVATE", private)
    monkeypatch.setattr(b, "PUBLIC", public)
    monkeypatch.setattr(b, "ARMS", {"HYP_CD": "A"})
    monkeypatch.setattr(b, "verify_inputs", lambda: None)
    fold = np.repeat(b.FOLDS, 5)
    y = np.zeros((len(fold), 5), int)
    y[:, 3] = 1
    y[:, 4] = np.tile([1, 1, 1, 0, 0], 5)
    monkeypatch.setattr(b, "index", lambda: (y, fold))
    seen = []

    def matrix(held, assignment):
        assert assignment is fold and len(held) == 1
        seen.append(held[0])
        x = np.zeros((len(fold), 1895))
        x[fold == held[0], 0] = [0., .5, 2., -1., -4.]
        x[fold != held[0], 0] = [1., -1.] * 10
        return x

    monkeypatch.setattr(b, "t_matrix", matrix)
    p = np.zeros((5, 5))
    p[:, 4] = [.5, .4, .6, .5, .1]
    shared = {"probabilities_sha256": "test"}
    monkeypatch.setattr(b, "prediction", lambda name, i: (None, p, shared))
    priors = []
    for i in b.FOLDS:
        prior = dict(shared_fn=2, t_tp=1, t_tn=2, active_columns=1, fn=dict(fit_index=5*i),
                     tp=dict(fit_index=5*i+2, distance=2.), tn=dict(fit_index=5*i+3, distance=1.))
        priors.append(dict(outer=i, groups={"HYP_CD": prior}))
    (private / "neighbors.json").write_text(json.dumps(priors), encoding="utf-8")
    records = {k: [dict(fold=i, **shared) for i in b.FOLDS] for k in b.MODELS}
    for stage in ("first", "second"):
        (public / f"grouped_{stage}.json").write_text(json.dumps({"folds": records}), encoding="utf-8")
    b.main()
    assert tuple(seen) == b.FOLDS
    path = public / "balanced_neighbors.json"
    text = path.read_text(encoding="utf-8")
    report = json.loads(text)
    assert report["overall"]["original_anchors"]["balanced_p_closer_tn"] == .5
    assert report["overall"]["all_shared_fn"]["events"] == 10
    assert report["overall"]["all_shared_fn"]["balanced_p_closer_tn"] == .25
    assert all(f["draw_each"] == 1 for f in report["groups"]["HYP_CD"]["folds"])
    assert all(key not in text for key in ('"fit_index"', '"prob"', '"scores"', '"fn"'))
    assert list(private.iterdir()) == [private / "neighbors.json"]
    b.main()
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        b.main()
    assert path.read_text(encoding="utf-8") == "changed"
    shared["probabilities_sha256"] = "drift"
    with pytest.raises(ValueError, match="probabilities changed"):
        b.main()
