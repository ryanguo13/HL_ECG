"""Independent synthetic and public checks of MI same-pair interactions."""

from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import ab_margins as m


def _wins(truth, score):
    margin = score[truth, None] - score[None, ~truth]
    return (margin > 0).sum() + .5*(margin == 0).sum()


def test_orders_equal_exhaustive_permutations_with_ties():
    truth = np.array([1, 0, 1, 0, 0], bool)
    start = np.array([1., 1., 0., -1., 2.])
    x = np.array([[1., -1., 0., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.],
                  [-1., 2., 0., 1.], [-2., 1., 0., -1.]])
    end = start + x.sum(1)
    all_paths = []
    for order in permutations(range(x.shape[1])):
        scores, gain = start.copy(), np.zeros(x.shape[1])
        for j in order:
            gain[j] = _wins(truth, scores+x[:, j]) - _wins(truth, scores)
            scores += x[:, j]
        all_paths.append(gain)
    np.testing.assert_allclose(m._orders(truth, start, end, x)*6, np.mean(all_paths, axis=0), atol=1e-14)
    with pytest.raises(AssertionError):
        m._orders(truth, start, end+.1, x)


def test_fixed_marginals_are_not_refitted_marginals():
    truth = np.array([True, False, False])
    start = np.array([0., 1., 3.])
    a = np.zeros((3, 7))
    a[0, [0, 2, 5, 6]] = [-2, 1, 2, 2]
    result = m._effects(truth, start, start+a.sum(1), a)
    assert result["net"] == 1.5 and result["fixed"] == [1., 1., 1.5]
    for key in ("three", "joined", "seven"):
        assert sum(result[key]) == pytest.approx(1.5, abs=4e-8)


def test_patterns_match_direct_tied_pair_accounting():
    rng = np.random.default_rng(132)
    truth = np.arange(137) % 2 == 0
    scores = rng.integers(-2, 3, (len(truth), 6)).astype(float)/64
    parts = np.zeros((*scores.shape, 7))
    parts[:, :, 1] = scores-scores[:, :1]
    table, ties = m._patterns(truth, scores, parts)
    expected = np.zeros_like(table)
    count = np.zeros(6)
    for p in np.flatnonzero(truth):
        for n in np.flatnonzero(~truth):
            gap = scores[p]-scores[n]
            count += gap == 0
            margin = np.r_[gap, gap[1]+gap[2]-gap[0]]
            for bad in (margin < 0, margin <= 0):
                key = int("".join(map(str, bad.astype(int))), 2) + 128*int(abs(gap[0]) <= .02)
                expected[key, 0] += .5
                if key:
                    expected[key, 1:] += .5*np.r_[gap, (parts[p, 1:]-parts[n, 1:]).ravel()]
    np.testing.assert_array_equal(ties, count)
    np.testing.assert_array_equal(table, expected)
    wins = [_wins(truth, s) for s in scores.T]
    additive = _wins(truth, scores[:, 1]+scores[:, 2]-scores[:, 0])
    result = m._interaction(table)
    assert result["coefficient"] == wins[3]-additive
    assert result["ranks"] == wins[0]+additive-wins[1]-wins[2]
    assert result["positive"]-result["negative"] == wins[0]+wins[3]-wins[1]-wins[2]
    with pytest.raises(ValueError, match="Invalid"):
        m._patterns(truth.astype(int), scores, parts)
    with pytest.raises(AssertionError):
        m._patterns(truth, scores, -parts)


def test_public_folds_match_published_loss_and_agree_on_endpoints():
    data = m._read("ab_margins")
    cases = m._read("direction_cases")
    assert data["models"] == list(m.MODELS) and data["terms"] == list(m.TERMS)
    assert data["split"] == "fit" and data["n"] == 17072 and data["grid"] == [10, 10]
    assert data["folds"] == list(range(5)) and len(data["score_errors"]) == 5
    assert max(data["score_errors"]) < 2e-10
    rms = np.array(data["outer_rms"])
    assert rms.shape == (5, 6) and np.all((rms > 0) & (rms < 1))
    assert set(data["groups"]) == set(m.GROUPS)
    for key, group in data["groups"].items():
        source = cases["groups"][key]
        for fold, prior in zip(group["folds"], source["folds"], strict=True):
            assert fold["pairs"] == prior["pairs"]
            assert list(fold["arms"]) == list(m.ARMS)
            loss = {k: prior["arms"][k]["loss"] for k in m.MODELS}
            for k, row in fold["arms"].items():
                assert row["net"] == loss["ABoff"]-loss[k]
                for width, variant in ((7, "seven"), (6, "joined"), (3, "three")):
                    v = row[variant]
                    assert len(v) == width
                    assert sum(v) == pytest.approx(row["net"], abs=4e-8)
                    if k == "ABq":
                        assert v[-1] == 0 and row["fixed"][1] == 0
                    if k == "ABs":
                        assert v[-2] == 0 and row["fixed"][0] == 0
            effect = fold["interaction"]
            delta = loss["ABq"]+loss["ABs"]-loss["ABoff"]-loss["AB"]
            assert effect["positive"]-effect["negative"] == effect["ranks"]+effect["coefficient"] == delta
            assert effect["fixed_by_refit"]-effect["added_by_refit"] == effect["coefficient"]


def test_public_pair_means_and_each_flip_pattern():
    groups = m._read("ab_margins")["groups"]
    cases = m._read("direction_cases")
    idx = [cases["models"].index(k) for k in m.MODELS]
    for g, group in groups.items():
        pooled = group["pooled"]
        near = [r["near"] for r in group["folds"]]
        weights = [r["n"] for r in near]
        assert pooled["near"]["n"] == sum(weights)
        np.testing.assert_allclose(np.average([r["mean"] for r in near], weights=weights, axis=0),
                                   pooled["near"]["mean"], atol=1.1e-10, rtol=0)
        expected = {k: 0 for k in pooled if not k.startswith("near")}
        for fold in cases["groups"][g]["patterns"]:
            for mask, count in fold["rank2"].items():
                off, q, s, ab, pool, absolute = (int(mask[i]) for i in idx)
                if off and ab:
                    expected["shared"] += count/2
                    expected["pool_not_AB"] += (1-pool)*count/2
                    expected["abs_not_AB"] += (1-absolute)*count/2
                if off != ab:
                    change = "fixed" if off else "introduced"
                    suffix = ("neither", "q", "s", "both")[int(q == ab)+2*int(s == ab)]
                    expected[change] += count/2
                    expected[change+"_"+suffix] += count/2
        assert expected == {k: pooled[k]["n"] for k in expected}
        for row in [*pooled.values(), *near]:
            a = np.array(row["mean"])
            assert a.shape == (41,) and np.isfinite(a).all()
            terms = a[6:].reshape(5, 7)
            np.testing.assert_allclose(terms.sum(1), a[1:6]-a[0], atol=4.6e-10, rtol=0)
            assert terms[0, -1] == terms[1, -2] == 0
