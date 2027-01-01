import numpy as np
import pytest

from scripts.next_hl import p_scale, p_shards


def test_scale_changes_do_not_change_recovered_direction():
    a = np.array([[[-1., 2.], [0., 1.]]])
    prior = np.array([.9, .1])
    v, scale = p_scale._invert(np.concatenate((a, 8 * a)), prior)
    np.testing.assert_allclose(v[0], v[1])
    assert scale[1] == pytest.approx(8 * scale[0])
    with pytest.raises(ValueError, match="floor"):
        p_scale._invert(a * 0., prior)


def test_count_and_magnitude_are_distinct():
    mask = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], bool)
    q = np.zeros((2, 3, 2))
    q[0] = [[1, 0], [.25, .75], [0, 1]]
    s = np.zeros((2, 3, 2, 1))
    s[0, 0, 0] = 4.
    s[0, 1, :, 0] = [1., .75]
    r = p_shards.Strips(np.arange(2), mask, q, s, np.array([.5, .5]))
    errs, v = p_scale._profile(r)
    assert max(errs.values()) < 1e-14
    assert v["coverage"].tolist() == [.25]
    assert v["scale_ratio"][0] == pytest.approx(4.)
    assert v["local_alone"][0] < v["equal_scale"][0] < 1.
    assert v["equal_ticks"][0] < 1.
