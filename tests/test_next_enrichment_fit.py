"""Synthetic V designs, independent six-grid solves and private checkpoint integrity."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import enrichment_design as design, enrichment_fit as fit, p_shards


def test_published_layout_matches_encoder_and_rejects_changed_block():
    rng = np.random.default_rng(76)
    n = 7
    mask = np.zeros((n, 980), bool)
    mask[1:, :400] = True
    q = rng.uniform(1, 1.1, (n, 3, 24))
    q /= q.sum(2, keepdims=True)
    q[0] = 0.
    s = q[..., None] * rng.uniform(-.1, .1, (n, 3, 24, 16))
    codes = design.encode(p_shards.Strips(np.arange(n), mask, q, s, np.full(24, 1 / 24)))
    blocks, columns = fit._basis(codes, n)
    assert tuple(columns) == fit.NAMES == design.NAMES
    assert tuple(len(v) for v in columns.values()) == fit.WIDTHS
    assert blocks.shape == (n, 2448) and not blocks[0].any()
    for key in columns:
        np.testing.assert_array_equal(blocks[:, columns[key]], codes[key])
    codes["VnoR"][1, 411] += 1e-8
    with pytest.raises(ValueError, match="scale"):
        fit._basis(codes, n)
    del codes["Vfull"]
    with pytest.raises(ValueError, match="Incomplete"):
        fit._basis(codes, n)


@pytest.mark.parametrize("with_extra", [True, False])
def test_shared_elimination_matches_independent_k_solves_all_cells(with_extra):
    rng = np.random.default_rng(124)
    n = 51
    t = rng.normal(size=(n, 15))
    t[:, 2] = .1
    y = (rng.random((n, 5)) > .5).astype(np.uint8)
    z = np.full((n, 639), .1)
    if with_extra:
        z[:, ::31] = rng.normal(size=z[:, ::31].shape)
    blocks = rng.normal(size=(n, 24))
    blocks[:, 1] = -.1
    blocks[:, 9] = t[:, 4]
    f = np.arange(4)
    layout = dict(V=np.arange(8), Vshift=np.r_[f, 8:12], Vraw=np.r_[f, 12:16],
                  Vcat=np.arange(16, 24), Vdup=np.r_[f, f], Vfull=f,
                  VnoR=np.r_[f, 5:8], VnoD=np.arange(5))
    mask, base = fit.constraint.specification("K")
    with threadpool_limits(1):
        heads = fit._solve(t, y, z, blocks, layout)
        assert list(heads) == list(fit.NAMES)
        for key, cols in layout.items():
            x = np.column_stack((t, blocks[:, cols]))
            w, b = heads[key]
            fit.coherence_fit._check_head(x, z, w, b)
            ref, intercept = fit.coherence_fit._solve(x, y, z)
            np.testing.assert_allclose(w, ref, atol=2e-12, rtol=0)
            np.testing.assert_allclose(b, intercept, atol=2e-12, rtol=0)
            for pair, coef, bias in zip(fit.GRID, w, b, strict=True):
                error = fit.masked_ridge.check_solution(x, y, z, mask, pair, coef, bias,
                                                        base_relative=base)
                assert error < 1e-10
        np.testing.assert_allclose(heads["Vdup"][0][:, 15:19], heads["Vdup"][0][:, 19:23],
                                   atol=2e-12, rtol=0)


@pytest.mark.parametrize("held", [(2,), (1, 4)])
def test_completed_partition_round_trip_and_drift(tmp_path, monkeypatch, held):
    monkeypatch.setattr(fit, "AUDIT", tmp_path / "enrichment_heads")
    monkeypatch.setattr(fit.nested, "GRID", tmp_path / "grid")
    ids = np.arange(17)
    stamp = fit._digest(ids, np.arange(22))
    token = fit.observe.token(held) + ".npz"
    grids = {k: dict(coef=np.ones((6, 8, 5)), bias=np.zeros((6, 5)),
                     **{f"v{i}": np.zeros((6, 9, 5)) for i in held}) for k in fit.NAMES}
    fit._save(held, ids, stamp, grids)
    restored = fit._load(held, ids, stamp)
    for name in grids:
        for field, a in grids[name].items():
            np.testing.assert_array_equal(a, restored[name][field])
    with pytest.raises(ValueError, match="partition"):
        fit._load(held, ids[::-1], stamp)
    with pytest.raises(ValueError, match="design"):
        fit._load(held, ids, fit._digest(ids))
    target = fit.nested.GRID / "Vshift" / token
    with np.load(target, allow_pickle=False) as data:
        saved = dict(data)
    assert ("coef" in saved) == (len(held) == 1)
    saved[f"v{held[-1]}"][-1, 0, -1] = .01
    fit.observe.save(target, **saved)
    with pytest.raises(ValueError, match="Vshift"):
        fit._load(held, ids, stamp)


def test_vfull_checks_both_inner_holdouts_and_all_options(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.nested, "GRID", tmp_path)
    held = (0, 3)
    grid = {f"v{i}": np.zeros((6, i + 4, 5)) for i in held}
    fit.observe.save(tmp_path / "Pwhole" / "03.npz", **grid)
    grid["v3"][-1, -1, -1] = 1e-12
    assert fit._control(held, grid) == 1e-12
    grid["v3"][-1, -1, -1] = 2e-10
    with pytest.raises(ValueError, match="Pwhole"):
        fit._control(held, grid)
    with pytest.raises(ValueError, match="eight"):
        fit.replay(dict.fromkeys(fit.NAMES[:-1]))
