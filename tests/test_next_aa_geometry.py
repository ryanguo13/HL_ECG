"""Training-design geometry, ridge degrees of freedom and saved aggregate checks."""

import json

import numpy as np
import pytest

from scripts.next_hl import aa_geometry as ag
from scripts.next_hl.split import PUBLIC


def test_raw_and_whitened_shares_differ_while_rotation_changes_neither():
    b = np.diag([9., 1., 2.])
    p = np.diag([.9, .2, .01])
    a, m = b @ p, b @ (np.eye(3) - p)**2
    u = np.eye(3)[:, :2]
    stats, rho = ag._measure(b, a, m, u, 20)
    np.testing.assert_allclose(rho, [.2, .9])
    assert stats["shared"] == pytest.approx(.83)
    assert stats["whitened"] == pytest.approx(.55)
    assert stats["variance"] == pytest.approx(.5)
    assert stats["retained"] == pytest.approx(10 / 12)
    assert stats["effective_rank"] == pytest.approx(100 / 82)
    v = u @ np.array([[.6, .8], [.8, -.6]])
    assert ag._measure(b, a, m, v, 20)[0] == pytest.approx(stats)
    assert ag._overlap(u, v, b) == pytest.approx(1.)
    assert ag._overlap(u, np.eye(3)[:, 1:], b) == pytest.approx(.5)


def test_training_residual_and_extra_df_match_direct_hat_matrices():
    rng = np.random.default_rng(743)
    x = rng.normal(size=(25, 6))
    z = x[:, :4] + .2 * rng.normal(size=(25, 4))
    ag._center(x)
    ag._center(z)
    d = np.array([10., 10., 10., 10., 100., 100.])
    u = np.linalg.qr(rng.normal(size=(4, 3)))[0]
    b, a, m, *_ = ag._moments(x, z, d)
    stat, _ = ag._measure(b, a, m, u, len(x))

    def hat(design, penalty):
        return design @ np.linalg.solve(design.T @ design + np.diag(penalty), design.T)

    old = hat(x, d)
    joint = hat(np.column_stack((x, z @ u)), np.r_[d, 10., 10., 10.])
    np.testing.assert_allclose(a, z.T @ old @ z, atol=1e-12)
    residual = z - old @ z
    np.testing.assert_allclose(m, residual.T @ residual, atol=1e-12)
    assert stat["extra_df"] == pytest.approx(np.trace(joint - old))
    assert stat["residual_variance"] == pytest.approx(np.square(residual @ u).sum() / len(z))


def test_only_visible_irel_scaled_and_constants_zeroed():
    rng = np.random.default_rng(30)
    t, f, h = (rng.normal(size=(8, width)) for width in (1895, 408, 639))
    h[:, 1] = .3
    x, d = ag._design(t, f, h)
    assert x.shape == (8, 2654)
    np.testing.assert_array_equal(d, np.r_[np.full(2303, 10.), np.full(351, 100.)])
    np.testing.assert_allclose(x.mean(0), 0., atol=1e-14)
    np.testing.assert_allclose(x.std(0)[:2303], np.r_[t.std(0), f.std(0)])
    np.testing.assert_allclose(x.std(0)[2303:], np.r_[.1, 0., np.full(349, .1)])
    h[:, 351:] *= -1000
    np.testing.assert_array_equal(x, ag._design(t, f, h)[0])


def test_saved_basis_permutation_is_checked_up_to_rotation_and_all_grid_weights():
    rng = np.random.default_rng(74)
    q = np.linalg.qr(rng.normal(size=(408, 48)))[0]
    aa = q[:, :24]
    shift = np.vstack((np.roll(aa[:24], 12, axis=0), np.roll(aa[24:], 192, axis=0)))
    bases = dict(AA=aa, AAhalf=aa[:, :12], AAperm=-shift[:, ::-1], AAlow=q[:, 24:])
    heads = {name: (np.zeros((6, 3350, 5)), None) for name in bases}
    heads["AA"][0][-1, ag.Z, ag.MI] = aa[:, 0]
    assert ag._verify(bases, heads) < 1e-12
    with pytest.raises(ValueError, match="permutation"):
        ag._verify(dict(bases, AAperm=aa), heads)
    heads["AA"][0][-1, ag.Z, ag.MI] = q[:, -1]
    with pytest.raises(ValueError, match="coefficients"):
        ag._verify(bases, heads)


def test_public_aa_geometry_rebuilds_from_all_training_partitions():
    result = json.loads((PUBLIC / "aa_geometry.json").read_bytes())
    replay = json.loads((PUBLIC / "subspace_replay.json").read_bytes())
    rows = result["partitions"]
    assert result["grid"] == [10., 10.]
    assert result["widths"] == {"AA": 24, "AAlow": 24, "AAperm": 24, "AAhalf": 12}
    assert result["means"] == ag.summarize(rows)
    report = (PUBLIC / "aa_geometry.md").read_text(encoding="utf-8").splitlines()
    for arm, s in result["means"].items():
        expected = (f"| {arm} | {ag.RANKS[arm]} | {s['variance']:.5f} | {s['retained']:.2%} | "
                    f"{s['effective_rank']:.2f} | {s['shared']:.2%} | {s['whitened']:.2%} | "
                    f"{s['residual_variance']:.5f} | {s['extra_df']:.2f} |")
        assert expected in report
    for row, ref in zip(rows, replay["partitions"], strict=True):
        assert row["held"] == ref["held"] and row["train"] == ref["train"]
        for key in ("coefficient_overlap", "observation_overlap"):
            assert 0 <= row[key] <= 1
        a, half, low, perm = (row["arms"][k] for k in ("AA", "AAhalf", "AAlow", "AAperm"))
        assert a["variance"] >= half["variance"] and a["extra_df"] >= half["extra_df"]
        assert half["whitened"] > a["whitened"] > perm["whitened"] > low["whitened"]
        assert perm["variance"] < a["variance"] and perm["rho_max"] > .89
        assert 1.73 <= perm["residual_variance"] / a["residual_variance"] < 2.715
        assert a["extra_df"] < min(low["extra_df"], perm["extra_df"])
        assert a["rho_max"] == half["rho_max"] == pytest.approx(ref["spectrum"]["rho_max"], abs=1e-9)
        assert low["rho_min"] == pytest.approx(ref["spectrum"]["rho_min"], abs=1e-9)
    with pytest.raises(ValueError, match="Incomplete"):
        ag.summarize(rows[1:])
    rows[1]["arms"]["AAperm"]["fisher"] += .01
    with pytest.raises(ValueError, match="sharing"):
        ag.summarize(rows)
