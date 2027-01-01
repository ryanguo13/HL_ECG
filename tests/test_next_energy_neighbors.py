"""Balanced matching and cohorts use only one held-out fit partition."""

from itertools import combinations
import json

import numpy as np
import pytest

from scripts.next_hl import energy_neighbors as en
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("reverse", [True, False])
def test_balanced_nearest_exact_over_subsets(reverse):
    match = np.array([0., 1., 3., -1., 1., 5., 2.])[:, None]
    other = np.array([0., -3., 5., 1., 8., 1., 3.])[:, None]
    ids = np.arange(len(match))
    a, b = (ids == 1) | (ids == 2), ids >= 3
    expected = []
    for subset in combinations(ids[b], 2):
        candidate = min(subset, key=lambda k: abs(match[k, 0]))
        expected.append([float(abs(v[1, 0]) < abs(v[candidate, 0]))
                         + .5 * (abs(v[1, 0]) == abs(v[candidate, 0])) for v in (match, other)])
    target = np.mean(expected, 0)
    if reverse:
        a, b = b, a
        target = 1 - target
    actual = en._balanced_distances(match, [other], ids == 0, a, b)
    np.testing.assert_allclose(actual[0], target)
    with pytest.raises(ValueError, match="stable pools"):
        en._balanced_distances(match, [other], ids <= 1, a, b)


def test_cohorts_exclude_unsupported_and_negative_controls():
    hit = np.array([[0, 0, 1, 0, 0], [1, 0, 0, 1, 0], [0, 0, 1, 0, 0]], bool)
    actual = en._cohorts(np.arange(5) != 3, hit, np.arange(5) != 4)
    assert [np.flatnonzero(x).tolist() for x in actual] == [[0, 1], [1], [0], [2]]
    assert en._summary(np.empty((0, 6))) == {"n": 0, "tp_closer": None}


def test_stable_controls_are_matched_using_training_statistics_only():
    rng = np.random.default_rng(58)
    t = rng.normal(size=(10, 1895))
    z = rng.normal(size=(10, 639))
    train = np.arange(10) < 6
    a = en._matching(t, z, train, ~train)
    z[9] *= 1e4
    t[9] *= 1e4
    b = en._matching(t, z, train, ~train)
    for width in (351, 639):
        np.testing.assert_array_equal(a[width][:3], b[width][:3])
        assert a[width].shape == (4, 1895 + width)
    z[:, 351:] *= -1
    c = en._matching(t, z, train, ~train)
    np.testing.assert_array_equal(b[351], c[351])
    assert not np.array_equal(b[639], c[639])


def test_published_matches_close_with_original_rankings_and_fn_counts():
    data = json.loads((PUBLIC / "energy_neighbors.json").read_bytes())
    old = json.loads((PUBLIC / "grouped_coherence.json").read_bytes())["folds"]
    assert tuple(data["arms"]) == en.ARMS
    assert set(data["groups"]) == {"CD", *en.constraint.GROUPS}
    for group, table in data["groups"].items():
        section = "classes" if group == "CD" else "groups"
        assert [r["outer"] for r in table["folds"]] == list(en.FOLDS)
        for i, row in enumerate(table["folds"]):
            base, arm = [old[k][i][section][group] for k in ("K", "Oenergy")]
            assert row["K_fn"]["n"] + row["omitted_K_fn"] == base["fn"]
            assert row["all_fn"]["n"] + row["energy_recovered"]["n"] <= row["K_fn"]["n"]
            assert min(row["tp"], row["tn"]) > 0
            assert sum(table["rank_means"][i]) == pytest.approx(arm["auroc"] - base["auroc"], abs=2e-14)
        for key in en.COHORTS:
            values = [row[key] for row in table["folds"] if row[key]["n"]]
            total = table["total"][key]
            assert total["n"] == sum(r["n"] for r in values)
            if total["n"]:
                for name in en.VIEWS:
                    ratio = sum(r["tp_closer"][name] * r["n"] for r in values) / total["n"]
                    assert 0 <= ratio <= 1 + 1e-14
                    assert total["tp_closer"][name] == pytest.approx(ratio, abs=1e-13)
        np.testing.assert_allclose(np.mean(table["rank_order_means"], 0),
                                   np.mean(table["rank_means"], 0), rtol=0, atol=2e-14)
