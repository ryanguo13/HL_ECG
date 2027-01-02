"""Synthetic fit partition and cache controls. No ECG files."""

import numpy as np
import pytest

from scripts.next_hl import replicate_fit as fit


def test_equal_width_code_swap_fails_before_accessing_the_fit_cache(monkeypatch):
    monkeypatch.setattr(fit.design, "CODES", ("AR", "ARshift", "ARwithin", "ARbase"))
    monkeypatch.setattr(fit.al, "_inputs", lambda: pytest.fail("unexpected data access"))
    with pytest.raises(ValueError, match="design or grid"):
        fit._inputs()


def test_unchanged_three_outputs_and_both_reference_controls():
    ref = np.zeros((6, 4, 5))
    pred = {k: ref.copy() for k in fit.NAMES}
    pred["AR"][:, :, [2, 4]] = .5
    assert fit._controls(pred, ref, ref) == dict.fromkeys(fit.SAME[:3], 0.)
    for k, c in (("ARoff", 2), ("ARbase", 4), ("ARwithin", 1), ("ARshift", 3), ("ARr", 3), ("ARq", 0)):
        pred[k][5, 3, c] += 1e-6
        with pytest.raises(ValueError):
            fit._controls(pred, ref, ref)
        pred[k][5, 3, c] -= 1e-6


def test_cache_binds_both_independent_fallbacks(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.nested, "GRID", tmp_path/"grid")
    monkeypatch.setattr(fit, "AUDIT", tmp_path/"audit")
    blocks = {k: np.zeros((2, fit.design.width(k))) for k in fit.NAMES}
    missing, missing_i = np.array([True, False]), np.array([False, True])
    blocks["ARshift"][0, -1] = .2  # AC is missing, I is valid.
    stamp = fit._signature(np.array(7), blocks, missing, missing_i)
    heads = {k: (np.zeros((6, 5, 5)), np.ones((6, 5))) for k in fit.NAMES}
    held = (0, 3)
    raw = {i: {k: np.full((6, 3, 5), i, float) for k in fit.NAMES} for i in held}
    fit._save(held, stamp, heads, raw)
    restored, stored = fit._load(held, stamp)
    for name in fit.NAMES:
        for i in held:
            np.testing.assert_array_equal(stored[i][name], raw[i][name])
        for actual, expected in zip(restored[name], heads[name], strict=True):
            np.testing.assert_array_equal(actual, expected)
    empty = np.zeros(2, bool)
    for m, mi in ((empty, missing_i), (missing, empty)):
        with pytest.raises(ValueError, match="partition"):
            fit._load(held, fit._signature(np.array(7), blocks, m, mi))
    blocks["ARwithin"][0, -1] = .2
    with pytest.raises(ValueError, match="partition"):
        fit._load(held, fit._signature(np.array(7), blocks, missing, missing_i))
    blocks["ARwithin"][1, -1] = .2
    with pytest.raises(ValueError, match="fallback"):
        fit._signature(np.array(7), blocks, missing, missing_i)


@pytest.mark.parametrize("held", [(0, 3), (1,)])
def test_partition_replay_checks_all_cells_without_solving_again(tmp_path, monkeypatch, held):
    monkeypatch.setattr(fit.nested, "GRID", tmp_path/"grid")
    monkeypatch.setattr(fit.nested, "OOF", tmp_path/"oof")
    monkeypatch.setattr(fit, "AUDIT", tmp_path/"audit")
    n = 15
    fold = np.arange(n) % 5
    y = np.tile([1., 0., 1., 0., 1.], (n, 1))
    t, f, z, ac, h = [np.zeros((n, w)) for w in (1895, 408, 408, 960, 639)]
    missing, support = np.arange(n) == 0, np.arange(n) >= 2
    for a in (t, f, z, ac, h):
        a[:, 0] = np.arange(n)
    blocks = {k: np.zeros((n, fit.design.width(k))) for k in fit.NAMES}
    for k in fit.solver.FULL:
        blocks[k][support, 0] = np.arange(support.sum())
    blocks["ARq"] = blocks["AR"][:, :528]
    blocks["ARr"] = blocks["AR"][:, np.r_[:336, 528:672]]
    monkeypatch.setattr(fit.aa, "_features", lambda *_: (t, f, z, missing))
    ref = np.zeros((6, 4310, 5)), np.tile(y[0], (6, 1))
    raw = {i: np.tile(y[fold == i], (6, 1, 1)) for i in held}
    monkeypatch.setattr(fit, "_reference", lambda *_: (ac, ref, raw, np.array(7)))
    monkeypatch.setattr(fit.design, "load", lambda *_: blocks)
    monkeypatch.setattr(fit.design, "support", lambda *_: support)
    old = {k: np.zeros((n, fit.al.design.width(k))) for k in fit.al.NAMES}
    old["AL"] = blocks["ARbase"].copy()
    old["ALq"] = old["AL"][:, :192].copy()
    al_head = np.zeros((6, 4310+336, 5)), np.tile(y[0], (6, 1))
    al_raw = {i: {"AL": raw[i].copy()} for i in held}
    monkeypatch.setattr(fit.al.design, "load", lambda *_: old)
    monkeypatch.setattr(fit.al.design, "support", lambda *_: support)
    monkeypatch.setattr(fit.al, "_load", lambda *_: ({"AL": al_head}, al_raw))
    old["AL"][2, 0] += 1e-14
    with pytest.raises(ValueError, match="ARbase observations"):
        fit._partition(held, y, fold, h, replay=True)
    old["AL"][2, 0] = blocks["ARbase"][2, 0]
    with monkeypatch.context() as guard:
        guard.setattr(fit.solver, "solve", lambda *_: pytest.fail("no fitting on missing replay cache"))
        with pytest.raises(FileNotFoundError):
            fit._partition(held, y, fold, h, replay=True)
    result = fit._partition(held, y, fold, h)
    assert result["train"] == n-3*len(held) and result["missing"] == 1 and result["missing_i"] == 2
    monkeypatch.setattr(fit.solver, "solve", lambda *_: pytest.fail("replay must not solve"))
    if len(held) == 1:
        monkeypatch.setattr(fit.nested, "choose", lambda *_: (3, np.ones(5), np.zeros(5), np.zeros(6)))
        for name in fit.NAMES:
            fit.nested.finalize(name, held[0], fold, y)
    assert fit._partition(held, y, fold, h) == result
    sizes = []
    duplicate = fit.replicate_check.duplicate

    def track(x, *args):
        sizes.append(len(x))
        duplicate(x, *args)
        return dict(duplicate_scores=len(sizes)*1e-15, duplicate_penalty=1e-14/len(sizes))

    with monkeypatch.context() as guard:
        guard.setattr(fit.replicate_check, "duplicate", track)
        replay = fit._partition(held, y, fold, h, replay=True, observations=(blocks, support))
    assert sizes == [n-3*len(held)]+[3]*len(held)
    assert replay["controls"] == dict.fromkeys(fit.SAME[:3], 0.) | dict(
        duplicate_scores=len(sizes)*1e-15, duplicate_penalty=1e-14)
    assert replay["max_error"] == dict(scores=0., probability=0., mean=0., ridge=0.)
    # An error confined to one training cell of an unrestricted output must
    # be caught even though neither reference control nor the cache sees it.
    score_matrix = fit._scores
    heads, predictions = fit._load(held, fit._signature(np.array(7), blocks, missing, ~support))

    def changed_train(x, w, b):
        p = score_matrix(x, w, b)
        if len(x) == result["train"] and w is heads["ARwithin"][0]:
            p[-1, -1, 2] += 1e-6
        return p

    with monkeypatch.context() as guard, pytest.raises(ValueError, match="AR grid replay"):
        guard.setattr(fit, "_load", lambda *_: (heads, predictions))
        guard.setattr(fit, "_scores", changed_train)
        fit._partition(held, y, fold, h, replay=True)
    if len(held) == 1:
        with monkeypatch.context() as guard:
            guard.setattr(fit.nested, "choose", lambda *_: (3, np.ones(5), np.ones(5), np.zeros(6)))
            with pytest.raises(ValueError, match="calibration"):
                fit._partition(held, y, fold, h, replay=True)
    # Both the training head and the stored held-out AL controls cover all six cells.
    for a in (al_head[1], al_raw[held[-1]]["AL"][:, 0, :]):
        a[0, 4] += 1e-5
        with pytest.raises(ValueError, match="ARbase vs AL"):
            fit._partition(held, y, fold, h, replay=True)
        a[0, 4] = 1.
    # A changed prediction in an unselected cell invalidates the entire cache.
    path = fit.nested.GRID / "ARbase" / (fit.observe.token(held)+".npz")
    with np.load(path, allow_pickle=False) as data:
        changed = dict(data)
    changed[f"v{held[-1]}"][0, 0, 2] += 1e-12
    np.savez(path, **changed)
    with pytest.raises(ValueError, match="grid changed"):
        fit._partition(held, y, fold, h, replay=True)


def test_replay_report_includes_all_partitions_and_never_finalizes(monkeypatch):
    fold = np.tile(np.arange(5), 2)
    monkeypatch.setattr(fit, "_inputs", lambda: (np.zeros((len(fold), 5)), fold, None))
    support = fold != 3
    blocks = {k: np.zeros((len(fold), fit.design.width(k))) for k in fit.NAMES}
    for module in (fit.design, fit.al.design):
        monkeypatch.setattr(module, "load", lambda *_: blocks)
        monkeypatch.setattr(module, "support", lambda *_: support)
    monkeypatch.setattr(fit.nested, "finalize", lambda *_: pytest.fail("replay wrote a model"))
    seen = []
    selection_checks = []

    def selections(groups, labels):
        selection_checks.append(len(seen))
        assert groups is fold and labels.shape == (len(fold), 5)

    monkeypatch.setattr(fit, "_selections", selections)

    def partition(held, y, assignment, h, replay, inputs, al_inputs):
        assert replay and assignment is fold and inputs[1] is al_inputs[1] is support
        seen.append(held)
        e = len(seen)*1e-14
        return dict(held=list(held), max_error=dict(ridge=e, mean=e, scores=e, probability=e),
                    controls=dict.fromkeys(fit.SAME, e))

    monkeypatch.setattr(fit, "_partition", partition)
    report = fit.run(replay=True)
    assert seen == list(fit.observe.PARTS) and len(set(seen)) == 15
    assert selection_checks == [15]
    assert report["arms"] == 7 and report["outer_heads"] == 35
    assert len(report["partitions"]) == report["training_partitions_checked"] == 15
    assert report["held_out_records"] == 10
    assert report["all_grid_max_abs_error"] == dict.fromkeys(fit.SAME, 15*1e-14)
    assert all(v == 15*1e-14 for v in report["max_abs_error"].values())


@pytest.mark.parametrize("replay", [True, False])
def test_repeated_partition_is_rejected_before_loading_inputs(monkeypatch, replay):
    parts = fit.observe.PARTS
    monkeypatch.setattr(fit.observe, "PARTS", parts[:-1]+parts[:1])
    monkeypatch.setattr(fit, "_inputs", lambda: pytest.fail("unexpected data access"))
    with pytest.raises(ValueError, match="partitions"):
        fit.run(replay)


def test_independent_selection_reads_only_inner_holdouts_and_all_saved_arms(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from policies.seed_v0 import training

    monkeypatch.setattr(fit.nested, "GRID", tmp_path/"grid")
    monkeypatch.setattr(fit.nested, "OOF", tmp_path/"oof")
    monkeypatch.setattr(fit.nested, "package", lambda: nullcontext(SimpleNamespace(training=training)))
    fold = np.repeat(np.arange(5), [8, 11, 17, 20, 26])
    y = (np.arange(len(fold))[:, None] + np.arange(5)) % 2
    rng = np.random.default_rng(1831)
    for name in fit.NAMES:
        for held in fit.observe.PARTS:
            path = fit.nested.GRID/name/(fit.observe.token(held)+".npz")
            grid = {}
            for i in held:
                truth = y[fold == i]
                noise = rng.integers(-3, 4, size=(6, len(truth), 5))
                grid[f"v{i}"] = 4*truth + noise
            fit.observe.save(path, coef=np.zeros((6, 1, 5)), bias=np.zeros((6, 5)), **grid)
        for i in fit.FOLDS:
            fit.nested.finalize(name, i, fold, y)
    monkeypatch.setattr(fit.nested, "choose", lambda *_: pytest.fail("must not reuse selection"))
    fit._selections(fold, y)
    path = fit.nested.OOF/"ARoff"/"4.npz"
    with np.load(path, allow_pickle=False) as data:
        saved = dict(data)
    for key in ("best", "slope", "offset", "inner_auc"):
        bad = saved[key].copy()
        bad.flat[-1] += 1
        fit.observe.save(path, **(saved | {key: bad}))
        with pytest.raises(ValueError, match="selection" if key == "best" else key):
            fit._selections(fold, y)
