"""Synthetic checks for the read-only P moment adapter."""

import numpy as np
import pytest

from scripts.next_hl import observe, p_shards


def test_p_shard_checks_digest_and_order(tmp_path):
    path = tmp_path / "shard.npz"
    rows = np.array([4, 8, 20])
    np.savez(path, rows=rows, mask=rows * 2)
    digest = observe.digest(path)
    read = p_shards._arrays
    values, = read(path, digest, rows, ("mask",))
    np.testing.assert_array_equal(values, rows * 2)
    with pytest.raises(ValueError, match="digest"):
        read(path, "0" * 64, rows, ("mask",))
    with pytest.raises(ValueError, match="order"):
        read(path, digest, rows[::-1], ("mask",))
    with pytest.raises(ValueError, match="layout"):
        read(path, digest, rows, ("Q", "S"))


def test_p_windows_allow_adjacency_and_endpoints():
    mask = np.zeros((3, 980), bool)
    mask[1, :200] = True
    mask[2, -40:] = True
    mask[2, 123:283] = True
    np.testing.assert_array_equal(p_shards._check_mask(mask, 3), [False, True, True])
    mask[2, 150] = False
    mask[2, 321] = True
    with pytest.raises(ValueError, match="Fragmented"):
        p_shards._check_mask(mask, 3)


@pytest.mark.parametrize("count", [1, 40, 160, 201, 980])
def test_p_unsupported_or_partial_windows(count):
    mask = np.arange(980)[None] < count
    with pytest.raises(ValueError, match="Incomplete"):
        p_shards._check_mask(mask, 1)
    with pytest.raises(ValueError, match="sampling"):
        p_shards._check_mask(mask.astype(float), 1)


def test_complement_uses_tick_weights_and_skips_missing_sides():
    # One out of four selected, then no selection and no complement.
    mask = np.arange(4)[None] < np.array([1, 0, 4])[:, None]
    q = np.zeros((3, 3, 2))
    q[0] = [[1, 0], [.25, .75], [0, 1]]
    q[2] = [.5, .5]
    s = q[..., None] * np.array([-.5, 1.])
    x = p_shards.Strips(np.arange(3), mask, q, s, np.array([.5, .5]))
    for grid, values in ((0, [0., 1.]), (2, [1/3, 2/3])):
        qb, sb = p_shards.background(x, grid)
        np.testing.assert_allclose(qb, [values, [0., 0.], [0., 0.]])
        np.testing.assert_allclose(sb, qb[..., None] * [-.5, 1.])
    with pytest.raises(ValueError, match="windows"):
        p_shards.background(x, 1)
    q[0, 1] = [0, 1]
    with pytest.raises(ValueError, match="complementary"):
        p_shards.background(x)
