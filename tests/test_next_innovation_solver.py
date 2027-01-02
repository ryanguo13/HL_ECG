"""Direct primal solutions on synthetic sparse columns, independent of shared elimination."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import innovation_check, innovation_solver as ao


def test_all_grids_and_deletions_match_direct_original_unit_heads():
    n = 43
    rng = np.random.default_rng(451)
    t, f, z, ac, h = [np.full((n, w), .3) for w in (1895, 408, 408, 960, 639)]
    blocks = {name: np.full((n, width), .1) for name, width in innovation_check.WIDTHS.items()}
    for x, indices in ((t, [0, 1894]), (f, [0, 407]), (z, [0, 407]), (ac, [0, 383, 384, 959]),
                       (h, [0, 350, 351, 638]), *((blocks[k], [0, 191, 192, 335, 336, 527, 528, 671]) for k in ao.FULL[:3])):
        x[:, indices] = rng.normal(size=(n, len(indices))) * np.geomspace(.003, 6., len(indices))
    for k in ("AOshift", "AOsort"):
        blocks[k][:, :336] = blocks["AO"][:, :336]
    blocks.update(AObase=blocks["AO"][:, :336], AOq=blocks["AO"][:, :528],
                  AOr=np.column_stack((blocks["AO"][:, :336], blocks["AO"][:, 528:])))
    y = rng.integers(2, size=(n, 5))
    for a in (t, f, z, ac, h, y, *blocks.values()):
        a.flags.writeable = False
    with threadpool_limits(1):
        heads = ao.solve(t, f, z, ac, h, y, blocks)
        errors = innovation_check.verify(t, f, z, ac, h, y, blocks, heads)
    assert errors["mean"] < 1e-12 and errors["ridge"] < 1e-9
    assert tuple(heads) == tuple(innovation_check.WIDTHS)
    # Equal widths alone cannot establish the identity of the shifted-beat and sorted-residual controls.
    swapped = dict(heads, AOshift=heads["AOsort"], AOsort=heads["AOshift"])
    with threadpool_limits(1), pytest.raises(ValueError, match="mean|normal equation"):
        innovation_check.verify(t, f, z, ac, h, y, blocks, swapped)
    for name, added in blocks.items():
        x = np.column_stack((t, f, z, ac, added, h))
        w, b = heads[name]
        for j in range(5):
            active = np.ptp(x, axis=0) != 0
            if j == 1:
                active[2303:2711] = False
            else:
                active[2711:3671] = False
            if j not in (2, 4):
                active[3671:-639] = False
                active[-288:] = False
            assert not w[:, ~active, j].any()
            irel = np.flatnonzero(active) >= x.shape[1]-639
            a = x[:, active]
            scale = np.where(irel, .1/a.std(0), 1.)
            centered = (a-a.mean(0))*scale
            for g, (lam, mult) in enumerate(ao.GRID):
                penalty = lam*np.where(irel, mult, 10 if j in (2, 4) else 1)
                direct = np.linalg.solve(centered.T @ centered + np.diag(penalty),
                                         centered.T @ (y[:, j]-y[:, j].mean()))
                np.testing.assert_allclose(w[g, active, j], scale*direct, atol=2e-10, rtol=0)
                assert b[g, j] == pytest.approx(y[:, j].mean()-a.mean(0) @ (scale*direct), abs=2e-10)


@pytest.mark.parametrize("name, column", [
    ("AOq", 0), ("AOr", 0), ("AOr", 479), ("AOq", 527), ("AOshift", 335), ("AOsort", 1), ("AObase", 335)])
def test_changed_shared_coordinates_are_rejected(name, column):
    blocks = {k: np.zeros((1, w)) for k, w in innovation_check.WIDTHS.items()}
    blocks[name][0, column] = 1e-16
    with pytest.raises(ValueError, match="shared"):
        ao.validate(blocks, 1)


def test_constant_training_fold_has_only_intercepts():
    old = [np.zeros((3, w)) for w in (1895, 408, 408, 960, 639)]
    blocks = {k: np.zeros((3, w)) for k, w in innovation_check.WIDTHS.items()}
    y = np.eye(3, 5)
    for w, b in ao.solve(*old, y, blocks).values():
        assert not w.any()
        np.testing.assert_array_equal(b, np.tile(y.mean(0), (6, 1)))


def test_original_warp_paths_reproduced_on_train_and_unseen_rows():
    from scripts.next_hl import warp_solver as al

    n, train = 89, 73
    rng = np.random.default_rng(344)

    def block(width):
        a = np.zeros((n, width))
        cols = rng.choice(width, 29, replace=False)
        a[:, cols] = rng.normal(size=(n, len(cols)))
        # One column is constant only within training. Neither path may learn it.
        a[:train, cols[0]] = .1
        return a

    old = [block(w) for w in (1895, 408, 408, 960, 639)]
    y = rng.integers(2, size=(train, 5))
    prior = {k: block(336) for k in al.FULL}
    base = prior["AL"]
    prior.update(ALq=base[:, :192], ALr=base[:, 192:], ALoff=base[:, :0])
    current = {k: np.column_stack((base, block(336))) for k in ao.FULL[:3]}
    current.update(AObase=base, AOq=current["AO"][:, :528], AOoff=base[:, :0],
                   AOr=np.column_stack((base, current["AO"][:, 528:])))
    with threadpool_limits(1):
        inputs = [a[:train] for a in old]
        ref = al.solve(*inputs, y, {k: a[:train] for k, a in prior.items()})
        heads = ao.solve(*inputs, y, {k: a[:train] for k, a in current.items()})
        for k, key in (("AObase", "AL"), ("AOoff", "ALoff")):
            x = np.column_stack((*old[:4], current[k], old[-1]))
            w, b = heads[k]
            u, v = ref[key]
            np.testing.assert_allclose(x @ w+b[:, None], x @ u+v[:, None], atol=2e-10, rtol=0)


@pytest.mark.parametrize("column, kept, absent", [(527, "AOq", "AOr"), (528, "AOr", "AOq")])
def test_one_active_side_stays_at_its_physical_column_after_deletion(column, kept, absent):
    n = 7
    old = [np.zeros((n, w)) for w in (1895, 408, 408, 960, 639)]
    old[0][:, 0] = np.arange(n)
    y = np.tile((np.arange(n) > 2)[:, None], (1, 5)).astype(float)
    blocks = {k: np.zeros((n, w)) for k, w in innovation_check.WIDTHS.items()}
    blocks["AO"][:, column] = y[:, 2]
    blocks["AOq"], blocks["AOr"] = blocks["AO"][:, :528], blocks["AO"][:, np.r_[:336, 528:672]]
    with threadpool_limits(1):
        heads = ao.solve(*old, y, blocks)
        innovation_check.verify(*old, y, blocks, heads)
    w, b = heads["AO"]
    assert (w[:, 3671+column, 2] > 0).all()
    for name, source in ((kept, "AO"), (absent, "AOoff")):
        expected = heads[source][0]
        actual = heads[name][0]
        np.testing.assert_allclose(actual[:, :3671], expected[:, :3671], atol=1e-12, rtol=0)
        np.testing.assert_allclose(heads[name][1], heads[source][1], atol=1e-12, rtol=0)
    assert not heads[absent][0][:, 3671:-639].any()
    assert not np.array_equal(w[:, 0, 2], heads["AOoff"][0][:, 0, 2])
