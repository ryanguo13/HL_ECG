"""The independent verifier must catch violations even when raw scores do not change."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import transfer_check as check


def test_all_masks_bias_and_penalized_equations():
    n = 6
    old = [np.zeros((n, k)) for k in (1895, 408, 408, 960, 639)]
    for block in old:
        block[:, 0] = np.arange(n)
    old[-1][:, -1] = np.arange(n)
    blocks = {k: np.zeros((n, width)) for k, width in check.WIDTHS.items()}
    blocks["AG"][:, 0] = blocks["AG"][:, 192] = np.arange(n)
    blocks["AGq"][:, 0] = blocks["AGr"][:, 0] = np.arange(n)
    heads = {k: (np.zeros((6, 4310+size, 5)), np.zeros((6, 5))) for k, size in check.WIDTHS.items()}

    def verify():
        with threadpool_limits(1):
            return check.verify(*old, np.zeros((n, 5)), blocks, heads)

    w, b = heads["AG"]
    assert verify() == {"mean": 0., "ridge": 0.}
    blocks["AGr"][0, 0] = 1e-12
    with pytest.raises(ValueError, match="deletion"):
        verify()
    blocks["AGr"][0, 0] = 0.
    for row, col in ((2303, 1), (2711, 2), (2711, 0), (3671, 3), (3671, 1), (-1, 0), (1, 1)):
        w[5, row, col] = 1e-18
        with pytest.raises(ValueError, match="forbidden"):
            verify()
        w[5, row, col] = 0.
    b[4, 4] = .01
    with pytest.raises(ValueError, match="mean"):
        verify()
    b[4, 4] = 0.
    w[3, 3671, 4], w[3, 3671+192, 4] = .01, -.01
    with pytest.raises(ValueError, match="normal equation"):
        verify()
