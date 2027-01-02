"""The independent verifier must catch violations even when raw scores do not change."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import allocation_check as check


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
    blocks["AP"][:, 336] = blocks["AP"][:, 528] = np.arange(n)
    blocks["APq"][:, 336] = blocks["APr"][:, 336] = np.arange(n)
    heads = {k: (np.zeros((6, 4310+size, 5)), np.zeros((6, 5))) for k, size in check.WIDTHS.items()}

    def verify():
        with threadpool_limits(1):
            return check.verify(*old, np.zeros((n, 5)), blocks, heads)

    w, b = heads["AP"]
    assert verify() == {"mean": 0., "ridge": 0.}
    blocks["APr"][0, 336] = 1e-12
    with pytest.raises(ValueError, match="deletion"):
        verify()
    blocks["APr"][0, 336] = 0.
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


@pytest.mark.parametrize("start, end", [(336, 528), (528, 672)])
def test_phase_sort_and_absolute_preserve_u_and_separate_d_energy(start, end):
    blocks = {k: np.zeros((3, width)) for k, width in check.WIDTHS.items()}
    main, absolute, ordered = (blocks[k][:, start:end].reshape(3, -1, 12)
                               for k in ("AP", "APabs", "APsort"))
    # Regular, zero prediction, and nonzero prediction with zero D.
    main[[0, 2], 0, 5] = .12
    main[[0, 2], -1, 5] = .04
    main[0, 0, 6], main[0, 1, 6], main[0, 1, 11] = .05, -.06, .03
    main[0, -1, 6:] = np.sqrt(np.mean(main[0, :-1, 6:]**2, axis=0))
    ordered[:] = main
    ordered[:, :-1, 6:] = np.sort(main[:, :-1, 6:], axis=1)
    absolute[:] = np.abs(main)
    check.observations(blocks)
    for index in ((0, 0, 5), (0, -1, 11), (0, -2, 6)):
        ordered[index] *= -1
        with pytest.raises(ValueError, match="APsort"):
            check.observations(blocks)
        ordered[index] *= -1
    # U and the amplitude sign are checked even if total length does not change.
    for index in ((0, 0, 5), (0, 1, 6)):
        absolute[index] *= -1
        with pytest.raises(ValueError, match="APabs"):
            check.observations(blocks)
        absolute[index] *= -1
    absolute[0, :, 6:] *= 2
    with pytest.raises(ValueError, match="APabs"):
        check.observations(blocks)
    absolute[0, :, 6:] /= 2
    # An RMS swap retains total energy. Check each lead independently.
    absolute[0, -1, [6, 11]] = absolute[0, -1, [11, 6]]
    with pytest.raises(ValueError, match="RMS"):
        check.observations(blocks)
    absolute[:] = np.abs(main)
    for row in (1, 2):
        absolute[row, 0, 6] = 1e-13
        with pytest.raises(ValueError, match="fallback"):
            check.observations(blocks)
        absolute[row, 0, 6] = 0.
    for code in (main, absolute, ordered):
        code[0, :, :6] = 0.
    with pytest.raises(ValueError, match="without U"):
        check.observations(blocks)


def test_duplicate_checks_all_four_ends_of_allocation_coordinates():
    x = np.zeros((7, 4982))
    w = np.zeros((6, 4982, 5))
    b = np.arange(30).reshape(6, 5)/30.
    for j, column in enumerate((4007, 4198, 4199, 4342)):
        x[j, column] = .2
        w[:, column, 2+j%2*2] = .1
    scores = np.stack([x @ a + c for a, c in zip(w, b, strict=True)])
    with threadpool_limits(1):
        errors = check.duplicate(x, w, b, scores)
        assert max(errors.values()) < 2e-13
        scores[0, 3, 4] -= 1e-8
        with pytest.raises(ValueError, match="scores"):
            check.duplicate(x, w, b, scores)
