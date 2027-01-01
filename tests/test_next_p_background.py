"""Independent P window, complement and within-fold distance diagnostics."""

import json

import numpy as np
import pytest

from scripts.next_hl import p_background as bg
from scripts.next_hl.p_shards import Strips


def _fixture():
    rng = np.random.default_rng(15)
    ticks = np.array([0, 2, 4, 7, 9])
    mask = np.arange(9) < ticks[:, None]
    shifted = np.roll(mask, 40, axis=1)
    q = rng.dirichlet(np.ones(3), (5, 9))
    square = rng.uniform(0, 3, size=(5, 9, 3, 2))
    rows = [bg._means(*args) for args in zip(q, square, mask, shifted, strict=True)]
    Q, S = map(np.stack, zip(*rows, strict=True))
    stored_q, stored_s = Q[:, :3].copy(), S[:, :3].copy()
    stored_q[0], stored_s[0] = 0., 0.
    strips = Strips(np.arange(5), mask, stored_q, stored_s, np.full(3, 1 / 3))
    return strips, Q, S, (mask & shifted).sum(1), q, square


def test_complements_are_direct_and_unsupported_full_is_real():
    strips, Q, S, common, q, square = _fixture()
    for i, mask in enumerate(strips.mask):
        moved = np.roll(mask, 40)
        for j, keep in enumerate((mask, np.ones_like(mask), moved, ~mask, ~moved)):
            if keep.any():
                np.testing.assert_allclose(Q[i, j], q[i, keep].mean(0))
                np.testing.assert_allclose(S[i, j], (q[i, keep, :, None] * (square[i, keep] - 1)).mean(0))
            else:
                assert not Q[i, j].any() and not S[i, j].any()
    assert not strips.Q[0].any() and Q[0, 1].sum() == pytest.approx(1.)
    assert max(bg._check(strips, Q, S, common).values()) < 1e-14


def test_bad_support_or_a_different_background_cannot_pass():
    strips, Q, S, common, *_ = _fixture()
    with pytest.raises(ValueError, match="overlap"):
        bg._check(strips, Q, S, common + 1)
    corrupt = S.copy()
    corrupt[2, 3] += .002
    with pytest.raises(ValueError, match="moment check"):
        bg._check(strips, Q, corrupt, common)
    strips.S[0, 1] = S[0, 1]
    with pytest.raises(ValueError, match="unsupported"):
        bg._check(strips, Q, S, common)


def test_profile_support_and_centered_pair_identity():
    strips, Q, S, common, *_ = _fixture()
    values, pairs = bg._profiles(strips.ticks, common, Q, S, strips.prior, 9)
    np.testing.assert_array_equal(values["ticks"], [2, 4, 7])
    n = strips.ticks[1:-1, None]
    low = Q[1:-1, 0] * n < 1
    np.testing.assert_allclose(values["window_mass_lt1"], (low * Q[1:-1, 0]).sum(1))
    np.testing.assert_allclose(values["window_fraction_lt1"], low.mean(1))
    for key, raw in (("Q", Q), ("S", S)):
        x, y = [bg.normalize(raw[1:-1, j], strips.prior) for j in (0, 3)]
        i, j = np.triu_indices(len(x), 1)
        a, b = x[i] - x[j], y[i] - y[j]
        ref = dict(aa=np.sum(a*a), ab=np.sum(a*b), bb=np.sum(b*b))
        assert pairs[key + "_window_vs_background"] == pytest.approx(ref)
        assert np.all((0 <= values[key + "_window_gap_share"]) & (values[key + "_window_gap_share"] <= 1))


def test_published_folds_restore_support_and_errors():
    data = json.loads((bg.PUBLIC / "p_background.json").read_bytes())
    refs = json.loads((bg.PUBLIC / "occupancy_verify.json").read_bytes())["folds"]
    folds, total = data["folds"], data["pooled"]
    assert data["split"] == "fit" and data["tolerance"] == bg.TOL
    assert len(folds) == 5
    for f, r in zip(folds, refs, strict=True):
        for k in ("outer", "n", "supported", "ticks", "common_ticks"):
            assert f[k] == r[k]
        assert f["pairs"] == f["supported"] * (f["supported"] - 1) // 2
        assert max(f["errors"].values()) < bg.TOL
        assert all(-1 <= a <= 1 for a in f["pair_alignment"].values())
    for k in ("n", "supported", "empty_complement", "ticks", "common_ticks", "zero_overlap", "pairs"):
        assert total[k] == sum(f[k] for f in folds)
    assert (total["n"], total["supported"], total["empty_complement"]) == (17072, 17046, 0)
    assert total["overlap_rate"] == pytest.approx(total["common_ticks"] / total["ticks"])
    for k, error in total["errors"].items():
        assert error == max(f["errors"][k] for f in folds)
    for k, summary in total["stats"].items():
        weighted = sum(f["stats"][k]["mean"] * f["supported"] for f in folds) / total["supported"]
        assert summary["mean"] == pytest.approx(weighted, abs=1e-12)
