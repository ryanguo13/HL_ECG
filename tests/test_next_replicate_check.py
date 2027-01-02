"""The independent verifier must catch violations even when raw scores do not change."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import replicate_check as check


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
    blocks["AR"][:, 336] = blocks["AR"][:, 528] = np.arange(n)
    blocks["ARq"][:, 336] = blocks["ARr"][:, 336] = np.arange(n)
    heads = {k: (np.zeros((6, 4310+size, 5)), np.zeros((6, 5))) for k, size in check.WIDTHS.items()}

    def verify():
        with threadpool_limits(1):
            return check.verify(*old, np.zeros((n, 5)), blocks, heads)

    w, b = heads["AR"]
    assert verify() == {"mean": 0., "ridge": 0.}
    blocks["ARr"][0, 336] = 1e-12
    with pytest.raises(ValueError, match="deletion"):
        verify()
    blocks["ARr"][0, 336] = 0.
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


def _encode(x):
    rms = np.sqrt(np.mean(x*x, axis=1, keepdims=True))
    h = np.tanh(np.concatenate((x, rms), axis=1)).reshape(len(x), -1)
    return h / np.sqrt(2.*(1.+np.sum(h*h, axis=1, keepdims=True)))


@pytest.mark.parametrize("start, end", [(336, 528), (528, 672)])
def test_distinct_norms_shared_predictions_and_saturation(start, end):
    blocks = {k: np.zeros((5, 672)) for k in ("AR", "ARwithin", "ARshift")}
    rng = np.random.default_rng(921)
    x = rng.normal(size=(5, (end-start)//12-1, 12))
    x[0] = 0.  # Missing or short strip.
    x[1, :, :6] = 0.  # Vanishing P does not imply vanishing W.
    x[2, 0] *= 200.
    x[3] *= 200.
    for k, scale in zip(blocks, (1., 0., -3.), strict=True):
        values = x.copy()
        values[:, :, 6:] *= scale
        blocks[k][:, start:end] = _encode(values)
    assert len({a[4, start] for a in blocks.values()}) == 3
    check.observations(blocks)
    for k in ("ARwithin", "ARshift"):
        # A sign flip keeps the energy and RMS unchanged, but breaks the shared U.
        blocks[k][4, start] *= -1
        with pytest.raises(ValueError, match=k + " changed"):
            check.observations(blocks)
        blocks[k][4, start] *= -1


@pytest.mark.parametrize("start, end", [(336, 528), (528, 672)])
@pytest.mark.parametrize("column", [0, 5, 6, 11])
def test_each_terminal_magnitude_is_an_rms_before_tanh(start, end, column):
    blocks = {k: np.zeros((1, 672)) for k in ("AR", "ARwithin", "ARshift")}
    x = np.zeros((1, (end-start)//12-1, 12))
    x[0, 0, column] = 2.
    for a in blocks.values():
        a[:, start:end] = _encode(x)
    check.observations(blocks)
    # Applying tanh before the RMS is a different statistic. Change all arms
    # together so neither the shared prediction nor the norm check can catch it.
    h = np.tanh(x[0])
    wrong = np.vstack((h, np.sqrt(np.mean(h*h, axis=0))))
    for a in blocks.values():
        a[:, start:end] = wrong.ravel()/np.sqrt(2.*(1.+np.sum(wrong*wrong)))
    with pytest.raises(ValueError, match="RMS"):
        check.observations(blocks)


@pytest.mark.parametrize("value, column, msg", [
    (np.nan, 336, "normalized"), (.8, 336, "energy"), (.6, 534, "tanh"), (-.02, 671, "sign")])
def test_invalid_code_is_rejected_before_solving(value, column, msg):
    blocks = {k: np.zeros((2, 672)) for k in ("AR", "ARwithin", "ARshift")}
    blocks["ARshift"][1, column] = value
    with pytest.raises(ValueError, match="ARshift.*" + msg):
        check.observations(blocks)


def test_duplicate_checks_all_four_ends_of_replicate_coordinates():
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
