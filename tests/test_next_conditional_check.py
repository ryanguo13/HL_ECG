"""AD replay must check both copies, every grid and the exact exclusion masks."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import conditional_check as check


def test_forbidden_intercept_and_duplicate_contrast():
    n = 6
    old = [np.zeros((n, k)) for k in (1895, 408, 408, 639)]
    old[0][:, 0] = old[2][:, 0] = old[3][:, -1] = np.arange(n)
    blocks = {k: np.zeros((n, width)) for k, width in check.WIDTHS.items()}
    blocks["ADdup"][:, 384] = blocks["ADdup"][:, 960] = np.arange(n)
    heads = {k: (np.zeros((6, 3350+size, 5)), np.zeros((6, 5))) for k, size in check.WIDTHS.items()}

    def verify():
        with threadpool_limits(1):
            return check.verify(*old, np.zeros((n, 5)), blocks, heads)

    w, b = heads["ADdup"]
    assert verify() == {"mean": 0., "ridge": 0.}
    for row, col in ((2303, 1), (2711+384, 2), (-1, 0), (1, 1)):
        w[5, row, col] = 1e-18
        with pytest.raises(ValueError, match="forbidden"):
            verify()
        w[5, row, col] = 0.
    b[4, 4] = .01
    with pytest.raises(ValueError, match="mean"):
        verify()
    b[4, 4] = 0.
    # Cancels exactly in the predictions, but violates both penalized equations.
    w[3, 2711+384, 1], w[3, 2711+960, 1] = .01, -.01
    with pytest.raises(ValueError, match="normal equation"):
        verify()
