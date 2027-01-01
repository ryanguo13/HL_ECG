"""The independent verifier must catch violations even when raw scores do not change."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import scatter_check as check


def test_all_masks_bias_and_penalized_equations():
    n = 6
    old = [np.zeros((n, k)) for k in (1895, 408, 408, 960, 639)]
    for block in old:
        block[:, 0] = np.arange(n)
    old[-1][:, -1] = np.arange(n)
    blocks = {k: np.zeros((n, width)) for k, width in check.WIDTHS.items()}
    blocks["AK"][:, 0] = blocks["AK"][:, 192] = np.arange(n)
    blocks["AKq"][:, 0] = blocks["AKr"][:, 0] = np.arange(n)
    heads = {k: (np.zeros((6, 4310+size, 5)), np.zeros((6, 5))) for k, size in check.WIDTHS.items()}

    def verify():
        with threadpool_limits(1):
            return check.verify(*old, np.zeros((n, 5)), blocks, heads)

    w, b = heads["AK"]
    assert verify() == {"mean": 0., "ridge": 0.}
    blocks["AKr"][0, 0] = 1e-12
    with pytest.raises(ValueError, match="deletion"):
        verify()
    blocks["AKr"][0, 0] = 0.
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


def test_duplicate_preserves_physical_scores_and_penalty_across_chunk_boundary():
    rng = np.random.default_rng(213)
    x = np.zeros((1025, 4646))
    w = np.zeros((6, 4646, 5))
    cols = [0, 3670, 3671, 3862, 3863, 4006, 4007, 4645]
    x[:, cols] = rng.normal(size=(len(x), len(cols)))
    w[:, cols] = rng.normal(size=(6, len(cols), 5))*.1
    w[:, 3671:4007, [0, 1, 3]] = 0
    b = rng.normal(size=(6, 5))
    raw = np.stack([x[:, cols] @ wi[cols]+bi for wi, bi in zip(w, b, strict=True)])
    expanded = check._duplicate(w, 1)
    np.testing.assert_array_equal(expanded[:, :3671], w[:, :3671])
    np.testing.assert_array_equal(expanded[:, -639:], w[:, -639:])
    for offset in (3671, 4007):
        np.testing.assert_array_equal(expanded[:, offset:offset+336], w[:, 3671:4007]/np.sqrt(2.))
    with threadpool_limits(1):
        errors = check.duplicate(x, w, b, raw)
        assert errors["duplicate_scores"] < 1e-13 and errors["duplicate_penalty"] < 1e-12
        raw[-1, -1, 4] += 1e-6
        with pytest.raises(ValueError, match="scores"):
            check.duplicate(x, w, b, raw)
        with pytest.raises(ValueError, match="dimensions"):
            check.duplicate(x[:, :-1], w, b, raw)


def test_duplicate_catches_changed_penalty_even_with_unchanged_predictions(monkeypatch):
    x = np.zeros((3, 4646))
    w = np.zeros((6, 4646, 5))
    w[5, 4006, 2] = .1
    b = np.zeros((6, 5))
    duplicate = check._duplicate

    def wrong_scale(a, axis):
        out = duplicate(a, axis)
        if a.ndim == 3:
            out[:, 4007:4343] = 0
        return out

    monkeypatch.setattr(check, "_duplicate", wrong_scale)
    with pytest.raises(ValueError, match="penalty"):
        check.duplicate(x, w, b, np.zeros((6, 3, 5)))
