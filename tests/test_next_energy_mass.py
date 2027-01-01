"""Independent controls for the descriptive fit-only energy decomposition."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.next_hl import energy_mass as mass
from scripts.next_hl.split import PUBLIC


def test_mass_is_repeated_on_each_axis_and_s_can_be_negative():
    q = np.array([[.3, .7], [.7, .3]])
    square = np.array([[[1., 0.], [0., 1.]], [[1., 4.], [9., 1.]]])
    m, occupancy, s = mass._moments(q, square)
    np.testing.assert_allclose(occupancy, [.5, .5])
    np.testing.assert_allclose(m, [[.5, 1.4], [1.35, .5]])
    np.testing.assert_allclose(s, [[0., .9], [.85, 0.]], atol=1e-15)
    np.testing.assert_allclose(m, s + occupancy[:, None])
    np.testing.assert_allclose(mass._moments(q, square * 0)[2], np.full((2, 2), -.5))
    assert not any(np.any(v) for v in mass._moments(q[:0], square[:0]))


def test_normalization_matches_original_energy_and_preserves_shape():
    rng = np.random.default_rng(27)
    prior = rng.dirichlet(np.ones(24))
    x = rng.normal(size=(3, 24, 16))
    x[1] = 0
    flat = mass._o_normalize(x[:, None], prior)
    np.testing.assert_allclose(mass.normalize(x, prior), flat.reshape(x.shape))
    p = np.square(rng.normal(size=(3, 24)))
    repeated = np.broadcast_to(p[..., None], x.shape)
    np.testing.assert_allclose(mass._common(mass.normalize(repeated, prior)), mass.normalize(p, prior))
    with pytest.raises(ValueError):
        mass.normalize(x, prior[:-1])
    with pytest.raises(ValueError):
        mass.normalize(x, prior * 0)


@pytest.mark.parametrize("beats", [4, 5, 11])
def test_rebuild_f1_and_window_M_on_synthetic_wave(beats):
    rng = np.random.default_rng(8)
    d = dict(pca_mean=np.zeros(91), pca_whitening=rng.normal(size=(91, 16)) * .25,
             gmm_priors=rng.dirichlet(np.ones(24)), gmm_vars=rng.uniform(.5, 2., (24, 16)),
             gmm_means=rng.normal(size=(24, 16)))
    wave = rng.normal(size=(12, 5000)).astype(np.float32)
    with mass.observe.package() as mod:
        inf = mod.inference
        anchors = 100 + 400 * np.arange(beats)
        stub = SimpleNamespace(_f3_anchors=lambda x: (None, anchors), CENTERS=inf.CENTERS,
                               sample_descriptors=inf.sample_descriptors, whiten=inf.whiten, posterior=inf.posterior)
        count, (m, q, s), (mf, qf, sf), joint, q_error = mass._strip(stub, wave, d)
        patches = inf.sample_descriptors(wave, inf.CENTERS)
        expected_fisher = inf.fisher(patches, d)
        if beats >= 5:
            slots = mass.fisher_repeat.windows(anchors)
            z = inf.whiten(patches[slots.ravel()], d["pca_mean"], d["pca_whitening"])
            mu, var = d["gmm_means"], d["gmm_vars"]
            post = inf.posterior(z, d["gmm_priors"], mu, var)
            expected = mass.coherence_moments._explicit(z, post, mu, var)[0]
    np.testing.assert_allclose(joint, expected_fisher, rtol=0, atol=1e-12)
    assert q_error < 1e-12 and count == beats
    np.testing.assert_allclose(qf.sum(), 1.)
    np.testing.assert_allclose(mf, qf[:, None] + sf, atol=1e-14)
    if beats < 5:
        assert not (m.any() or s.any() or q.any())
    else:
        np.testing.assert_allclose(m, expected, atol=1e-14)
        np.testing.assert_allclose(m, q[:, None] + s, atol=1e-14)
        np.testing.assert_allclose(q, post.mean(0))
        assert np.linalg.norm(qf - q) > 1e-4


def test_pair_geometry_agrees_with_explicit_unordered_pairs():
    rng = np.random.default_rng(17)
    m, q, s = rng.random((7, 5, 4)), rng.random((7, 5)), rng.normal(size=(7, 5, 4))
    totals = mass._pair_sums(m, q, s)
    i, j = np.triu_indices(len(q), 1)
    dm, dq, ds = m[i] - m[j], q[i] - q[j], s[i] - s[j]
    common = dm.mean(2) * 2
    diff = common - dq
    expected = {"M": dm, "M_common": common, "M_axis": dm - dm.mean(2, keepdims=True),
                "Q": dq, "adjustment": diff, "S": ds, "S_common": ds.mean(2) * 2,
                "S_axis": ds - ds.mean(2, keepdims=True)}
    for k, x in expected.items():
        assert totals[k] == pytest.approx(np.sum(x**2))
    assert totals["cross"] == pytest.approx(2 * np.sum(dq * diff))
    assert totals["cross"] < 0
    out = mass._distance_summary(totals, len(i))
    assert out["mean_squared"]["M"] == pytest.approx(np.square(dm).sum() / len(i))
    assert out["common_Q_alignment"] == pytest.approx(np.sum(common*dq) / np.linalg.norm(common) / np.linalg.norm(dq))


def test_replay_detects_missing_support_bad_M_and_joint_drift():
    q = np.array([[.25, .75], [0, 0]])
    m = np.repeat(q[..., None], 3, axis=2)
    local = (m, q, m * 0)
    full = tuple(np.repeat(v[:1], 2, axis=0) for v in local)
    valid = np.array([True, False])
    p, joint = np.full(2, .5), np.ones((2, 12))
    args = (local, full, valid, m, p, joint, joint, .0)
    assert max(mass._check(*args).values()) == 0
    for i, bad in ((2, ~valid), (3, m * 2), (5, joint + .01), (7, np.nan)):
        with pytest.raises(ValueError):
            mass._check(*args[:i], bad, *args[i+1:])


def test_pooled_distances_exclude_cross_fold_pairs_and_unsupported_rows(monkeypatch):
    fold = np.repeat(np.arange(5), 3)
    monkeypatch.setattr(mass, "_assignment", lambda: fold)
    rows = []
    for outer in range(5):
        q = np.array([[.25, .75], [.5, .5], [.0, .0]])
        m = np.repeat(q[..., None], 4, axis=2)
        mf = np.vstack((m[:2], m[:1]))
        rows.append(mass.FoldMass(outer, np.flatnonzero(fold == outer), np.array([5, 7, 4]),
                                  np.array([.2, .8]), m, q, m * 0, mf, mf.mean(2), mf * 0,
                                  np.zeros(3), {"example": 0.}))
    out = mass.audit(rows)["pooled"]
    assert (out["n"], out["valid"], out["pairs"]) == (15, 10, 5)
    assert out["undefined"] == {"cosine_S_full": 10}
    for mode in out["distances"].values():
        assert mode["M_share"]["Q"] == pytest.approx(1.)
        assert mode["M_share"]["M_axis"] == 0
        assert mode["S_axis_share"] is None
    with pytest.raises(ValueError, match="order"):
        mass.audit([replace(rows[0], ids=rows[0].ids[::-1]), *rows[1:]])
    with pytest.raises(ValueError):
        mass.audit(rows[:-1])


@pytest.mark.parametrize("bad", [-1, 5, (1, 4), True, "0"])
def test_reject_non_outer_identifiers_before_io(bad):
    with pytest.raises(ValueError, match="outer fold"):
        mass.fold_mass(bad)


def test_public_replay_reconciles_O_support_and_within_fold_sums():
    report = json.loads((PUBLIC / "energy_mass.json").read_bytes())
    original = json.loads((PUBLIC / "coherence_moments.json").read_bytes())
    assert report["split"] == "fit" and report["tolerance"] == mass.TOL
    assert [f["outer"] for f in report["folds"]] == list(range(5))
    folds, pooled = report["folds"], report["pooled"]
    for f, old in zip(folds + [pooled], original["folds"] + [original["pooled"]], strict=True):
        assert (f["n"], f["valid"]) == (old["n"], old["supported"])
        assert max(f["errors"].values()) <= mass.TOL and not f["undefined"]
        for mode, summary in f["distances"].items():
            means = summary["mean_squared"]
            assert means["M"] == pytest.approx(means["M_common"] + means["M_axis"])
            assert means["S"] == pytest.approx(means["S_common"] + means["S_axis"])
            assert means["M_common"] == pytest.approx(means["Q"] + means["adjustment"] + means["cross"])
            if mode == "raw":
                assert means["S_axis"] == pytest.approx(means["M_axis"])
                assert means["adjustment"] == pytest.approx(means["S_common"])
    assert pooled["pairs"] == sum(f["valid"] * (f["valid"] - 1) // 2 for f in folds)
    for mode, summary in pooled["distances"].items():
        for key, value in summary["mean_squared"].items():
            total = sum(f["pairs"] * f["distances"][mode]["mean_squared"][key] for f in folds)
            assert total / pooled["pairs"] == pytest.approx(value)
