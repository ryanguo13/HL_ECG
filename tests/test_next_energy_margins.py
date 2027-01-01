"""Check the O vs K fit-margin decomposition with synthetic and public data only."""

import json

import numpy as np
import pytest

from scripts.next_hl import energy_margins as em


def test_feature_order_and_centered_replay():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(12, 8))
    added = rng.normal(size=(12, 3))
    k, arm = rng.normal(size=(8, 5)), rng.normal(size=(11, 5))
    prior = rng.random(5)
    design = np.column_stack((x[:, :5], added, x[:, 5:]))
    before = x[7:] @ k + (prior - x[:7].mean(0) @ k)
    after = design[7:] @ arm + (prior - design[:7].mean(0) @ arm)
    old = x[7:] - x[:7].mean(0)
    code = added[7:] - added[:7].mean(0)
    blocks = (slice(1, 3), slice(3, 5), np.r_[0, 5:8])
    parts = em._components(old, code, k, arm, 5, blocks)
    np.testing.assert_allclose(parts.sum(-1), after - before, atol=1e-14)
    np.testing.assert_allclose(parts[..., 0], code @ arm[5:8])
    np.testing.assert_allclose(parts[..., 2], old[:, 3:5] @ (arm[3:5] - k[3:5]))
    np.testing.assert_allclose(parts[..., 3], old[:, :1] @ (arm[:1] - k[:1])
                               + old[:, 5:] @ (arm[8:] - k[5:]))


@pytest.mark.parametrize("n", [3, 71])
def test_half_losses_near_pairs_and_moments_match_direct_enumeration(n):
    rng = np.random.default_rng(29)
    truth = np.arange(n + 11) < n
    parts = rng.integers(-4, 5, (len(truth), 4)) / 128
    k = rng.integers(-6, 7, len(truth)) / 128
    raw = np.stack([k, k + parts.sum(1)])
    result = em._finish(em._fold(truth, raw, parts))
    pairs = []
    for p in np.flatnonzero(truth):
        for neg in np.flatnonzero(~truth):
            a, b = raw[:, p] - raw[:, neg]
            before, after = (1 - np.sign([a, b])) / 2
            new, first, second, other = parts[p] - parts[neg]
            weights = [max(0., before - after), max(0., after - before),
                       min(before, after), float(abs(a) <= em.LIMIT)]
            pairs.append((weights, [a, b, b - a, new, first + second + other, first, second, other]))
    weights, values = (np.array(c) for c in zip(*pairs, strict=True))
    assert result["near_net"] == weights[:, 3] @ (weights[:, 0] - weights[:, 1])
    for column, key in enumerate(em.CELLS):
        stats = result[key]
        w = weights[:, column]
        assert stats["mass"] == w.sum()
        if not w.sum():
            assert stats["mean"] is None
            continue
        np.testing.assert_allclose(stats["mean"], np.average(values, weights=w, axis=0),
                                   rtol=0, atol=6e-11)
        change, new, refit = values[:, 2:5].T
        assert stats["opposite"] == pytest.approx(np.average(new * refit < 0, weights=w))
        ratio = (w @ np.abs(change)) / (w @ (np.abs(new) + np.abs(refit)))
        assert stats["cancellation"] == pytest.approx(1 - ratio)
        expanded = np.repeat(np.stack([new, refit]), (2 * w).astype(int), axis=1)
        if np.all(np.ptp(expanded, axis=1)):
            assert stats["correlation"] == pytest.approx(np.corrcoef(expanded)[0, 1])
        else:
            assert stats["correlation"] is None


def test_near_boundary_and_complete_cancellation():
    truth = np.array([True, False, False, False])
    k = np.array([0., em.LIMIT, -em.LIMIT, np.nextafter(em.LIMIT, 1.)])
    new = np.arange(4.)
    parts = np.column_stack((new, -new, np.zeros((4, 2))))
    row = em._finish(em._fold(truth, np.stack([k, k]), parts))
    assert row["near_K"]["mass"] == 2 and row["near_net"] == 0
    assert row["near_K"]["cancellation"] == 1 and row["near_K"]["correlation"] == -1
    assert row["fixed"]["mean"] is None and row["introduced"]["opposite"] is None
    assert row["shared"]["mass"] == 2


def test_empty_sides_do_not_create_cross_fold_pairs_or_nan():
    rows = [em._fold(np.repeat(label, 2), np.zeros((2, 2)), np.zeros((2, 4)))
            for label in (True, False)]
    total = em._finish(em._sum_counts(rows))
    assert total["positive"] == total["negative"] == 2 and total["pairs"] == 0
    assert all(total[k]["mass"] == 0 for k in em.CELLS)
    json.dumps(total, allow_nan=False)


def test_reject_drift_in_parts_or_pair_losses():
    truth = np.array([False, True])
    raw, parts = np.zeros((2, 2)), np.zeros((2, 4))
    with pytest.raises(ValueError, match="decomposition"):
        em._fold(truth, raw, parts + 1.)
    row = em._fold(truth, raw, parts)
    row["loss"][1] = 0.
    with pytest.raises(ValueError, match="pair loss"):
        em._finish(row)
    row["shared"]["sums"][3] = 1.
    with pytest.raises(ValueError, match="margin identity"):
        em._stats(row["shared"])


def test_public_fold_support_replay_gains_and_weighted_totals():
    data = json.loads((em.PUBLIC / "energy_margins.json").read_bytes())
    locks = json.loads((em.PUBLIC / "grouped_coherence.json").read_bytes())["folds"]
    repairs = json.loads((em.PUBLIC / "coherence_pairs.json").read_bytes())["groups"]
    assert data["held_out_fit_records"] == 17072 and data["folds"] == list(em.FOLDS)
    assert data["fields"] == list(em.FIELDS) and data["near_limit"] == .02
    for errors in data["max_abs_replay_error"]:
        assert set(errors) == {"K", *em.ARMS} and max(errors.values()) < em.ATOL
    for arm in em.ARMS:
        result = data["comparisons"][arm]
        expected = [a["macro"]["auroc"] - k["macro"]["auroc"]
                    for a, k in zip(locks[arm], locks["K"], strict=True)]
        np.testing.assert_allclose(result["macro_deltas"], expected, atol=1e-14, rtol=0)
        assert result["mean_macro_delta"] == pytest.approx(np.mean(expected), abs=1e-14)
        for key in em.GROUPS:
            group = result["groups"][key]
            rows, total = group["folds"], group["total"]
            for i, row in zip(em.FOLDS, rows, strict=True):
                em._check(row, key, arm, i, locks, repairs)
                assert row["fixed"]["mass"] - row["introduced"]["mass"] == row["net_fixed"]
                assert row["net_fixed"] == row["loss"][0] - row["loss"][1]
                assert abs(row["near_net"]) <= row["near_K"]["mass"] <= row["pairs"]
            for key_net, metric in (("net_fixed", "mean_delta_auroc"), ("near_net", "near_delta_auroc")):
                assert sum(r[key_net] for r in rows) == total[key_net]
                gain = np.mean([r[key_net] / r["pairs"] for r in rows])
                assert group[metric] == pytest.approx(gain, abs=1e-14)
            for cell in em.CELLS:
                masses = [r[cell]["mass"] for r in rows]
                assert sum(masses) == total[cell]["mass"]
                means = np.average([r[cell]["mean"] for r in rows], weights=masses, axis=0)
                np.testing.assert_allclose(total[cell]["mean"], means, atol=1.1e-10, rtol=0)
                for r in [*rows, total]:
                    stats = r[cell]
                    assert 0 <= stats["opposite"] <= 1 and 0 <= stats["cancellation"] <= 1
                    assert -1 <= stats["correlation"] <= 1
                    k, after, delta, new, old, first, second, other = stats["mean"]
                    np.testing.assert_allclose([after - k, new + old, new + first + second + other],
                                               delta, rtol=0, atol=3e-10)
