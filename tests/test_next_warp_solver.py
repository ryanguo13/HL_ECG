"""Direct primal solutions on synthetic sparse columns, independent of shared elimination."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import warp_check, warp_solver as al


def test_all_grids_and_deletions_match_direct_original_unit_heads():
    n = 43
    rng = np.random.default_rng(451)
    t, f, z, ac, h = [np.full((n, w), .3) for w in (1895, 408, 408, 960, 639)]
    blocks = {name: np.full((n, 336), .1) for name in al.FULL}
    for x, indices in ((t, [0, 1894]), (f, [0, 407]), (z, [0, 407]), (ac, [0, 383, 384, 959]),
                       (h, [0, 350, 351, 638]), *((x, [0, 191, 192, 335]) for x in blocks.values())):
        x[:, indices] = rng.normal(size=(n, len(indices))) * np.geomspace(.003, 6., len(indices))
    blocks.update(ALq=blocks["AL"][:, :192], ALr=blocks["AL"][:, 192:], ALoff=np.empty((n, 0)))
    y = rng.integers(2, size=(n, 5))
    for a in (t, f, z, ac, h, y, *blocks.values()):
        a.flags.writeable = False
    with threadpool_limits(1):
        heads = al.solve(t, f, z, ac, h, y, blocks)
        errors = warp_check.verify(t, f, z, ac, h, y, blocks, heads)
    assert errors["mean"] < 1e-12 and errors["ridge"] < 1e-9
    assert tuple(heads) == tuple(warp_check.WIDTHS)
    # Equal widths alone cannot establish the identity of the beat-shift and direction-reversal controls.
    swapped = dict(heads, ALshift=heads["ALflip"], ALflip=heads["ALshift"])
    with threadpool_limits(1), pytest.raises(ValueError, match="mean|normal equation"):
        warp_check.verify(t, f, z, ac, h, y, blocks, swapped)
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
            for g, (lam, mult) in enumerate(al.GRID):
                penalty = lam*np.where(irel, mult, 10 if j in (2, 4) else 1)
                direct = np.linalg.solve(centered.T @ centered + np.diag(penalty),
                                         centered.T @ (y[:, j]-y[:, j].mean()))
                np.testing.assert_allclose(w[g, active, j], scale*direct, atol=2e-10, rtol=0)
                assert b[g, j] == pytest.approx(y[:, j].mean()-a.mean(0) @ (scale*direct), abs=2e-10)


@pytest.mark.parametrize("name, column", [("ALq", 0), ("ALr", 0), ("ALr", 143), ("ALq", 191)])
def test_changed_shared_coordinates_are_rejected(name, column):
    blocks = {k: np.zeros((1, w)) for k, w in warp_check.WIDTHS.items()}
    blocks[name][0, column] = 1e-16
    with pytest.raises(ValueError, match="shared"):
        al.validate(blocks, 1)


def test_constant_training_fold_has_only_intercepts():
    old = [np.zeros((3, w)) for w in (1895, 408, 408, 960, 639)]
    blocks = {k: np.zeros((3, w)) for k, w in warp_check.WIDTHS.items()}
    y = np.eye(3, 5)
    for w, b in al.solve(*old, y, blocks).values():
        assert not w.any()
        np.testing.assert_array_equal(b, np.tile(y.mean(0), (6, 1)))


@pytest.mark.parametrize("column, kept, absent", [(191, "ALq", "ALr"), (192, "ALr", "ALq")])
def test_one_active_side_stays_at_its_physical_column_after_deletion(column, kept, absent):
    n = 7
    old = [np.zeros((n, w)) for w in (1895, 408, 408, 960, 639)]
    old[0][:, 0] = np.arange(n)
    y = np.tile((np.arange(n) > 2)[:, None], (1, 5)).astype(float)
    blocks = {k: np.zeros((n, w)) for k, w in warp_check.WIDTHS.items()}
    blocks["AL"][:, column] = y[:, 2]
    blocks["ALq"], blocks["ALr"] = blocks["AL"][:, :192], blocks["AL"][:, 192:]
    with threadpool_limits(1):
        heads = al.solve(*old, y, blocks)
        warp_check.verify(*old, y, blocks, heads)
    w, b = heads["AL"]
    assert (w[:, 3671+column, 2] > 0).all()
    for name, source in ((kept, "AL"), (absent, "ALoff")):
        expected = heads[source][0]
        actual = heads[name][0]
        np.testing.assert_allclose(actual[:, :3671], expected[:, :3671], atol=1e-12, rtol=0)
        np.testing.assert_allclose(heads[name][1], heads[source][1], atol=1e-12, rtol=0)
    assert not heads[absent][0][:, 3671:-639].any()
    assert not np.array_equal(w[:, 0, 2], heads["ALoff"][0][:, 0, 2])
