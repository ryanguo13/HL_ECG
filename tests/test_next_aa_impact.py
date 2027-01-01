"""Synthetic and aggregate-only checks of the grouped-fit MI score decomposition."""

import json

import numpy as np
import pytest

from scripts.next_hl import aa_impact as impact
from scripts.next_hl.split import PUBLIC


def test_signed_energy_and_mse_gain():
    z = np.array([1., -2., 3., -4.])
    residual = np.array([2., 1., 0., 3.])
    parts = np.column_stack((z, -.8*z, .1*z))
    rms = np.sqrt(np.mean((.3*z)**2))
    gain = np.mean(residual**2 - (residual - .3*z)**2)
    np.testing.assert_allclose(impact._energy(parts, residual),
                               [7.5, .49*7.5, .09*7.5, np.sqrt(7.5), rms, .7, .09,
                                gain, np.mean(.3*z*residual)/rms, .8, -.1], rtol=1e-13)
    with pytest.raises(ValueError, match="normalization"):
        impact._energy(np.zeros_like(parts), residual)


def test_projection_uses_training_center_and_scaled_h_only():
    rng = np.random.default_rng(422)
    x = np.zeros((29, impact.H.stop))
    old = [1, 750, 1400, 2000, impact.H.start]
    held_out = 19
    x[:, old + [impact.Z.start]] = rng.normal(size=(len(x), 6))
    x[held_out:] += 2
    train = np.arange(held_out)
    a = x[train][:, old]
    scale = np.r_[np.ones(4), .1/a[:, -1].std()]
    a = (a - a.mean(0))*scale
    w = np.zeros((x.shape[1], 5))
    w[impact.Z.start, 1:] = [1., -2., .25, 3.]
    z = x[:, impact.Z] @ w[impact.Z, 1:]
    w[old, 1:] = -scale[:, None] * np.linalg.solve(
        a.T @ a + np.diag([10., 10., 10., 10., 100.]), a.T @ z[train])
    parts, error = impact._parts(x, w, train)
    assert error < 1e-12
    np.testing.assert_allclose(parts[:, :, 0], z-z[train].mean(0), atol=1e-14)
    np.testing.assert_allclose(parts.sum(2), (x-x[train].mean(0)) @ w[:, 1:], atol=1e-14)
    w[old[0], 1] += .1
    with pytest.raises(ValueError, match="projection"):
        impact._parts(x, w, train)
    w[-1, 1] = .2
    with pytest.raises(ValueError, match="forbidden"):
        impact._parts(x, w, train)


def test_pair_means_match_direct_layer_enumeration():
    truth = np.array([True, False, True, True, False])
    raw = np.array([[0, 0, -.01, .02, .5], [0, .02, .01, .02, .1], [.02, 0, 0, 0, .01]])
    parts = np.zeros((len(truth), 2, len(impact.BLOCKS)))
    parts[:, :, 0] = (raw[1:].T - raw[0, :, None])*2
    parts[:, :, 2] = -.5*parts[:, :, 0]
    table, ties = impact._pairs(truth, raw, parts)
    expected = np.zeros_like(table)
    counts = np.zeros_like(ties)
    for i in np.flatnonzero(truth):
        for j in np.flatnonzero(~truth):
            gap = raw[:, i] - raw[:, j]
            counts += gap == 0
            values = [1., *gap]
            for row in parts[i] - parts[j]:
                values.extend([*row, abs(row[0]), abs(row.sum()), row[0]*row[2] < 0])
            for bad in (gap < 0, gap <= 0):
                k = int(bad @ np.array([4, 2, 1])) + 8*int(abs(gap[0]) <= .02)
                expected[k, 0] += .5
                if k:
                    expected[k, 1:] += np.asarray(values[1:])*.5
    np.testing.assert_allclose(table, expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(ties, counts)
    with pytest.raises(AssertionError):
        impact._pairs(truth, raw, -parts)


def test_public_energy_and_all_partitions():
    data = json.loads((PUBLIC / "aa_impact.json").read_bytes())
    assert data["split"] == "fit" and data["n"] == 17072
    assert data["grid"] == [10., 10.] and data["reference"] == "AAmi0"
    assert data["arms"] == list(impact.ARMS) and data["energy_fields"] == list(impact.ENERGY)
    rows = data["partitions"]
    assert impact._summary(rows) == data["summary"]
    assert [data["summary"][k]["n"] for k in ("train", "outer", "inner")] == [15, 5, 20]
    assert max(r["projection_error"] for r in rows) < 1e-7
    assert max(r["score_error"] for r in rows) < 2e-10
    replay = json.loads((PUBLIC / "subspace_replay.json").read_bytes())
    for row, source in zip(rows, replay["partitions"], strict=True):
        assert row["held"] == source["held"] and row["n_train"] == source["train"]
    with pytest.raises(ValueError, match="Incomplete"):
        impact._summary(rows[:-1])
    rows[2]["values"]["train"]["energy"][1][0] *= .75
    with pytest.raises(AssertionError):
        impact._summary(rows)


def test_public_same_pair_margins_and_counts():
    data = json.loads((PUBLIC / "aa_impact.json").read_bytes())
    tie = json.loads((PUBLIC / "subspace_tie.json").read_bytes())
    assert data["pair_fields"] == list(impact.PAIR) and data["near_limit"] == .02
    assert set(data["groups"]) == set(tie["groups"])
    for g, group in data["groups"].items():
        rows, near = group["pooled"], group["near_folds"]
        assert len(near) == 5
        for key in impact.subspace_tie.KEYS[1:]:
            assert rows[key]["n"] == tie["groups"][g]["total"][key]
        n = np.array([r["n"] for r in near])
        assert n.sum() == rows["near"]["n"]
        np.testing.assert_allclose(np.average([r["mean"] for r in near], weights=n, axis=0),
                                   rows["near"]["mean"], atol=1.1e-10, rtol=0)
        assert 0 < rows["near_correct"]["n"] <= n.sum()
        for row in [*rows.values(), *near]:
            v = np.array(row["mean"])
            assert v.shape == (len(impact.PAIR),) and np.isfinite(v).all()
            for i, arm in enumerate(impact.ARMS[:2], 1):
                j = impact.PAIR.index(arm + ".Z")
                assert abs(v[j:j+6].sum() - (v[i]-v[0])) < 4.1e-10
                assert v[j+6]+1e-10 >= abs(v[j])
                assert v[j+7]+2e-10 >= abs(v[i]-v[0])
                assert 0 <= v[j+8] <= 1
