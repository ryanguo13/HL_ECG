"""The independent verifier must catch violations even when raw scores do not change."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import transport_check as check


def test_selection_equal_weights_ties_and_order_of_preference():
    # Three small folds favour cells 3 and 4. The large fold alone would pick 5.
    # A positive tying one of two negative score levels gives an AUROC of .75.
    paths, targets = [], []
    for repeats in (1, 1, 1, 20):
        y = np.tile([[0.], [0.], [1.], [1.]], (repeats, 5))
        x = np.tile([[0.], [1.], [1.], [1.]], (6, repeats, 5))
        if repeats == 1:
            x[[3, 4], 2:, :] = 2.
        else:
            x[5, y[:, 0] == 1] = 2.
        paths.append(x)
        targets.append(y)
    best, slope, offset, auc = check.selection(paths, targets)
    np.testing.assert_array_equal(auc, [.75, .75, .75, .9375, .9375, .8125])
    assert best == 4 and np.all(slope > 0) and np.all(offset < 0)
    for path in paths:
        path[5] = path[4]
    assert check.selection(paths, targets)[0] == 5
    targets[-1][:, 0] = 0.
    with pytest.raises(ValueError, match="Missing class"):
        check.selection(paths, targets)


def test_reject_incomplete_reversed_or_nonbinary_inner_calibration():
    labels = np.tile(np.arange(6)[:, None] % 2, (1, 5))
    path = np.tile(1.-labels, (6, 1, 1))
    with pytest.raises(ValueError, match="Incomplete"):
        check.selection([path]*3, [labels]*3)
    with pytest.raises(ValueError, match="monotone"):
        check.selection([path]*4, [labels]*4)
    labels[-1, -1] = 2
    with pytest.raises(ValueError, match="Non-binary"):
        check.selection([path]*4, [labels]*4)


def test_all_masks_bias_and_penalized_equations():
    n = 6
    old = [np.zeros((n, k)) for k in (1895, 408, 408, 960, 639)]
    for block in old:
        block[:, 0] = np.arange(n)
    old[-1][:, -1] = np.arange(n)
    blocks = {k: np.zeros((n, width)) for k, width in check.WIDTHS.items()}
    blocks["AN"][:, 336] = blocks["AN"][:, 528] = np.arange(n)
    blocks["ANq"][:, 336] = blocks["ANr"][:, 336] = np.arange(n)
    heads = {k: (np.zeros((6, 4310+size, 5)), np.zeros((6, 5))) for k, size in check.WIDTHS.items()}

    def verify():
        with threadpool_limits(1):
            return check.verify(*old, np.zeros((n, 5)), blocks, heads)

    w, b = heads["AN"]
    assert verify() == {"mean": 0., "ridge": 0.}
    blocks["ANr"][0, 336] = 1e-12
    with pytest.raises(ValueError, match="deletion"):
        verify()
    blocks["ANr"][0, 336] = 0.
    for row, col in ((2303, 1), (2711, 2), (2711, 0), (3671, 3), (4007, 1), (-1, 0), (1, 1)):
        w[5, row, col] = 1e-18
        with pytest.raises(ValueError, match="forbidden"):
            verify()
        w[5, row, col] = 0.
    b[4, 4] = .01
    with pytest.raises(ValueError, match="mean"):
        verify()
    b[4, 4] = 0.
    w[3, 4007, 4], w[3, 4007+192, 4] = .01, -.01
    with pytest.raises(ValueError, match="normal equation"):
        verify()


def test_duplicate_preserves_physical_scores_and_penalty_across_chunk_boundary():
    rng = np.random.default_rng(213)
    x = np.zeros((1025, 4982))
    w = np.zeros((6, 4982, 5))
    cols = [0, 3670, 3671, 4006, 4007, 4198, 4199, 4342, 4343, 4981]
    x[:, cols] = rng.normal(size=(len(x), len(cols)))
    w[:, cols] = rng.normal(size=(6, len(cols), 5))*.1
    w[:, 4007:4343, [0, 1, 3]] = 0
    b = rng.normal(size=(6, 5))
    raw = np.stack([x[:, cols] @ wi[cols]+bi for wi, bi in zip(w, b, strict=True)])
    expanded = check._duplicate(w, 1)
    np.testing.assert_array_equal(expanded[:, :4007], w[:, :4007])
    np.testing.assert_array_equal(expanded[:, -639:], w[:, -639:])
    for offset in (4007, 4343):
        np.testing.assert_array_equal(expanded[:, offset:offset+336], w[:, 4007:4343]/np.sqrt(2.))
    with threadpool_limits(1):
        errors = check.duplicate(x, w, b, raw)
        assert errors["duplicate_scores"] < 1e-13 and errors["duplicate_penalty"] < 1e-12
        raw[-1, -1, 4] += 1e-6
        with pytest.raises(ValueError, match="scores"):
            check.duplicate(x, w, b, raw)
        with pytest.raises(ValueError, match="dimensions"):
            check.duplicate(x[:, :-1], w, b, raw)


def test_duplicate_catches_changed_penalty_even_with_unchanged_predictions(monkeypatch):
    x = np.zeros((3, 4982))
    w = np.zeros((6, 4982, 5))
    w[5, 4342, 2] = .1
    b = np.zeros((6, 5))
    duplicate = check._duplicate

    def wrong_scale(a, axis):
        out = duplicate(a, axis)
        if a.ndim == 3:
            out[:, 4343:4679] = 0
        return out

    monkeypatch.setattr(check, "_duplicate", wrong_scale)
    with pytest.raises(ValueError, match="penalty"):
        check.duplicate(x, w, b, np.zeros((6, 3, 5)))
