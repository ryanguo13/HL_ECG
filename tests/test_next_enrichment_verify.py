"""V public replay and synthetic grid checks without private fit data."""

import json

import numpy as np

from scripts.next_hl import enrichment_design as design, enrichment_verify as verify
from scripts.next_hl import p_background, p_shards
from scripts.next_hl.split import PUBLIC


def test_sparse_and_empty_boundary_guards():
    guards = verify._boundaries()
    assert all(guards.values()) and len(guards) == 4


def test_in_memory_partition_matches_explicit_shifted_complement(monkeypatch):
    rng = np.random.default_rng(19)
    prior = rng.dirichlet(np.ones(24))
    mask = np.arange(980) < np.array([200, 440, 960, 0])[:, None]
    mask = np.roll(mask, -72, axis=1)
    means = [p_background._means(rng.dirichlet(np.ones(24), size=980),
                                 rng.uniform(0., 2., (980, 24, 16)), m, np.roll(m, 40))
             for m in mask]
    q, s = map(np.stack, zip(*means, strict=True))
    strips = p_shards.Strips(np.arange(4), mask, q[:, :3].copy(), s[:, :3].copy(), prior)
    strips.Q[-1], strips.S[-1] = 0., 0.
    fold = np.arange(4)

    def read(held, assignment):
        assert held == (0, 1) and assignment is fold
        return strips

    monkeypatch.setattr(p_shards, "read", read)
    codes = design.load((0, 1), fold)
    assert tuple(codes) == design.NAMES
    for i, n in enumerate(strips.ticks):
        for k, expected in verify._expected(q[i], s[i], n, prior).items():
            np.testing.assert_allclose(codes[k][i], expected, rtol=0, atol=2e-10)
    np.testing.assert_array_equal(codes["Vfull"], codes["V"][:, :408])
    np.testing.assert_array_equal(codes["Vdup"], np.tile(codes["Vfull"], 2))
    np.testing.assert_array_equal(codes["VnoD"], codes["V"][:, :432])
    np.testing.assert_array_equal(codes["VnoR"], np.delete(codes["V"], np.s_[408:432], axis=1))


def test_public_direct_checks_and_P_support():
    report = json.loads((PUBLIC / "enrichment_verify.json").read_bytes())
    ref = json.loads((PUBLIC / "occupancy_verify.json").read_bytes())
    assert report["boundaries"] == verify._boundaries()
    for key in ("pooled", "sample_per_supported_fold", "tolerance", "unsupported_exact_zero", "split"):
        assert report[key] == ref[key]
    for row, old in zip(report["folds"], ref["folds"], strict=True):
        assert all(v == old[k] for k, v in row.items() if k != "max_abs_error")
        assert tuple(row["max_abs_error"]) == design.NAMES
        assert all(0 <= x <= verify.TOL for x in row["max_abs_error"].values())
    assert report["max_abs_error"] == {k: max(f["max_abs_error"][k] for f in report["folds"])
                                        for k in design.NAMES}
