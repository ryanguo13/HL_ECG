import numpy as np
import pytest

from scripts.round2_mechanisms import retention


def test_retention_excludes_parent_successes_and_distinguishes_no_repairs():
    old, a, b, joint = np.array([
        [0, 0, 0, 1, 0, 0, 1], [1, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 0, 1, 0, 0], [0, 1, 0, 1, 1, 1, 0],
    ], dtype=bool)
    r = retention(old, a, b, joint)
    assert sum(v["n"] for v in r.values()) == 7
    assert r["only_a"] == dict(n=2, joint_correct=1, joint_wrong=1, correct_fraction=.5)
    assert r["only_b"]["correct_fraction"] == 1.
    assert r["both"]["correct_fraction"] == 0.
    assert r["neither"]["joint_correct"] == 1
    assert r["parent_correct"]["joint_wrong"] == 1
    assert retention(old, a, a, joint)["only_b"]["correct_fraction"] is None
    with pytest.raises(ValueError):
        retention(old, a, b, joint[:1])
