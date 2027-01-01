"""Independent dual ridge checks and synthetic, temporary N grid replays."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import voltage_fit as vf


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    rng = np.random.default_rng(815)
    fold = np.repeat(np.arange(5), 7)
    t = rng.normal(0., .2, size=(len(fold), 1895))
    z = rng.normal(size=(len(fold), 639))
    t[:, 10], z[:, 0], z[:, -1] = .3, .7, 0.
    t[:, 314:316] = rng.uniform(.1, 2., size=(len(t), 2))
    by_lead = t[:, 342:558].reshape(len(t), 12, 18)
    by_lead[:, :, 0] = rng.uniform(.1, 1., size=(len(t), 12))
    by_lead[:, :, 10] -= .5
    by_lead[:, :, 15] = rng.uniform(0., 1., size=(len(t), 12))
    y = rng.integers(2, size=(len(fold), 5))
    y[:, 4] = t[:, 314] > t[:, 315]
    monkeypatch.setattr(vf.nested, "GRID", tmp_path / "grid")
    monkeypatch.setattr(vf.nested, "OOF", tmp_path / "oof")
    monkeypatch.setattr(vf, "AUDIT", tmp_path / "audit")
    monkeypatch.setattr(vf.nested, "t_matrix", lambda held, f: t)
    monkeypatch.setattr(vf.observe, "index", lambda: (y, fold))
    monkeypatch.setattr(vf.constraint, "audited_inputs", lambda prune: z if not prune else None)
    with threadpool_limits(2):
        yield t, y, fold, z


def _dual(x, y, added, option):
    """Solve each output independently, without any production masks or Schur code."""
    lam, mult = option
    d = x.shape[1]
    coef = np.zeros((d + added.shape[1], 5))
    for c in range(5):
        stop = added.shape[1] if c == 4 else 639 if c == 2 else 351
        use = np.flatnonzero(np.ptp(added[:, :stop], axis=0) > 0)
        rows = np.column_stack((x, added[:, use]))
        std = added[:, use].std(axis=0)
        old_penalty = lam * (10. if c in (2, 4) else 1.)
        scale = np.r_[np.full(d, 1 / np.sqrt(old_penalty)), .1 / (std * np.sqrt(lam * mult))]
        design = (rows - rows.mean(0)) * scale
        alpha = np.linalg.solve(np.eye(len(y)) + design @ design.T, y[:, c] - y[:, c].mean())
        coef[np.r_[np.arange(d), d + use], c] = (design.T @ alpha) * scale
    return coef, y.mean(0) - np.column_stack((x, added)).mean(0) @ coef


def test_six_arm_union_matches_separate_dual_solves_and_saves_only_own_columns(synthetic):
    t, y, _, z = synthetic
    add = vf.vd.additions(t)
    add["Nshift"][:, 0] = .3  # A nonzero constant is excluded even for HYP.
    heads = vf._solve(t, y, z, add)
    vf._check_heads(heads, t, z, add)
    for name in vf.NAMES:
        w, b = heads[name]
        assert w.shape == (6, 2534 + vf.vd.width(name), 5)
        assert not w[:, 2534:, :4].any()
        assert not w[:, [10, 1895, 2533], :].any()
        if name != "Nzero":
            assert w[:, 2534:, 4].any()
        np.testing.assert_array_equal(w[:, :2534, :4], heads["Nzero"][0][:, :, :4])
        for j, option in enumerate(vf.GRID):
            expected, intercept = _dual(t, y, np.column_stack((z, add[name])), option)
            np.testing.assert_allclose(w[j], expected, rtol=0, atol=2e-12)
            np.testing.assert_allclose(b[j], intercept, rtol=0, atol=2e-12)
    assert not heads["Nshift"][0][:, 2534, :].any()
    for c in range(4):
        heads["N"][0][-1, -1, c] = 1e-16
        with pytest.raises(ValueError, match="forbidden"):
            vf._check_heads(heads, t, z, add)
        heads["N"][0][-1, -1, c] = 0.


def _reference(held, t, y, fold, z):
    train = ~np.isin(fold, held)
    path = [_dual(t[train], y[train], z[train], option) for option in vf.GRID]
    scores = {}
    for i in held:
        matrix = np.column_stack((t[fold == i], z[fold == i]))
        scores[f"v{i}"] = np.stack([matrix @ w + b for w, b in path])
    vf.observe.save(vf.nested.GRID / "K" / (vf.observe.token(held) + ".npz"), **scores)


def test_inner_uses_training_only_and_replays_each_grid_cell(synthetic, monkeypatch):
    t, y, fold, z = synthetic
    held = (1, 3)
    train = ~np.isin(fold, held)
    monkeypatch.setattr(vf, "GRID", [(10., 1.), (10., 10.)])
    _reference(held, *synthetic)
    solve = vf._solve

    def train_only(x, target, extra, add):
        for a, b in zip((x, target, extra), (t, y, z), strict=True):
            np.testing.assert_array_equal(a, b[train])
        for name, expected in vf.vd.additions(t[train]).items():
            np.testing.assert_array_equal(add[name], expected)
        return solve(x, target, extra, add)

    monkeypatch.setattr(vf, "_solve", train_only)
    vf._partition(held, y, fold, z)
    errors, controls = vf._replay_partition(held, y, fold, z, {})
    assert max(*errors.values(), *controls.values()) < 2e-10
    assert set(controls) == {"Nzero_vs_K", "non_HYP_vs_K"}
    for name, c, reason in (("Nzero", 4, "Nzero vs K"), ("N", 2, "N vs K"), ("Nsort", 4, "grid scores")):
        path = vf.nested.GRID / name / "13.npz"
        with np.load(path, allow_pickle=False) as f:
            saved = dict(f)
        assert set(saved) == {"v1", "v3"} and saved["v1"].shape == (2, 7, 5)
        saved["v3"][-1, -1, c] += .01
        vf.observe.save(path, **saved)
        with pytest.raises(ValueError, match=reason):
            vf._replay_partition(held, y, fold, z, {})
        saved["v3"][-1, -1, c] -= .01
        vf.observe.save(path, **saved)
    with pytest.raises(ValueError, match="partition"):
        vf._load(held, np.flatnonzero(~train))


def test_outer_checks_selected_head_normal_equations_and_calibration(synthetic, monkeypatch):
    t, y, fold, z = synthetic
    i = 2
    monkeypatch.setattr(vf, "GRID", [(10., 10.)])
    _reference((i,), *synthetic)
    vf._partition((i,), y, fold, z)
    slope, offset = np.linspace(.5, 2., 5), np.arange(5.) / 10
    monkeypatch.setattr(vf.nested, "choose", lambda *args: (0, slope, offset, np.array([.8])))
    rows = {}
    for name in vf.NAMES:
        vf.nested.finalize(name, i, fold, y)
        rows[name] = {i: dict(fold=i, chosen=[10., 10.])}
    errors, controls = vf._replay_partition((i,), y, fold, z, rows)
    assert max(*errors.values(), *controls.values()) < 1e-9
    path = vf.nested.OOF / "N/2.npz"
    with np.load(path, allow_pickle=False) as f:
        saved = dict(f)
    for key, reason in (("prob", "probability"), ("offset", "head"), ("best", "selection")):
        vf.observe.save(path, **(saved | {key: saved[key] + 1}))
        with pytest.raises(ValueError, match=reason):
            vf._replay_partition((i,), y, fold, z, rows)


def test_fit_and_replay_schedule_without_joint(synthetic, monkeypatch):
    _, y, fold, z = synthetic
    assert all(a is b for a, b in zip(vf._inputs(), (y, fold, z), strict=True))
    fit, final, replay = [], [], []
    monkeypatch.setattr(vf, "_partition", lambda held, *args: fit.append(held))
    monkeypatch.setattr(vf.nested, "finalize", lambda name, i, *_: final.append((name, i)))
    vf.fit()
    assert tuple(fit) == vf.observe.PARTS and len(fit) == 15
    assert final == [(k, i) for k in vf.NAMES for i in vf.FOLDS]
    with pytest.raises(ValueError, match="six"):
        vf.replay({})

    def check(held, *args):
        replay.append(held)
        return (dict(ridge=1e-12, scores=0., mean=0., probability=0.),
                dict(Nzero_vs_K=0., non_HYP_vs_K=len(replay) * 1e-15))

    monkeypatch.setattr(vf, "_replay_partition", check)
    monkeypatch.setattr(vf.repolarization, "_check_predictions", lambda *args: None)
    report = vf.replay(dict.fromkeys(vf.NAMES))
    assert fit == replay and report["training_partitions_checked"] == 15
    assert report["outer_heads"] == 30 and report["arms"] == 6
    assert report["all_grid_max_abs_error"]["non_HYP_vs_K"] == 15 * 1e-15
