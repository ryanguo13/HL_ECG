import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from scripts.next_hl import blocks, order


def _row(gain, mi, rate):
    return dict(auroc=.93 + gain, delta=gain, positive_folds=4,
                by_class={"MI": mi, "CD": -.002}, groups={"MI_only": {"rate": rate}})


def test_order_requires_real_pairing_beyond_c_and_coverage():
    s = dict(T=_row(0, 0, .2), G=_row(.001, .01, .1),
             C=_row(.0004, .005, .15), Gshift=_row(.002, .009, .11),
             Gcount=_row(.0001, .003, .14))
    assert order.gate(s)["pass_fit"]
    for ref in ("C", "Gshift", "Gcount"):
        for rate in (None, .1, .09):
            assert not order.gate({**s, ref: _row(.0004, .005, rate)})["pass_fit"]
        assert not order.gate({**s, ref: _row(.0004, .01, .15)})["pass_fit"]
    assert not order.gate({**s, "C": _row(.001, .005, .15)})["pass_fit"]
    assert not order.gate({**s, "G": _row(.00099, .01, .1)})["pass_fit"]
    assert not order.gate({**s, "G": dict(s["G"], positive_folds=3)})["pass_fit"]


def test_combined_source_and_controls_share_original_c():
    from policies.candidates.next_c.features import features as c
    from policies.candidates.next_g.features import features as g

    x = np.zeros((2, 12, 5000), np.float64)
    for i in range(200, 4800, 400):
        x[0, :, i:i + 14] = -.3
        x[0, 7, i:i + (i // 400) % 5] = 0.
        x[0, :, i + 15:i + 25] = .8
    orig = np.stack([c(row)[0] for row in x])
    data = blocks.extract("G", x)
    order.check_design(data, orig)
    assert np.any(data["G"][:, 93:] != 0.)
    for j, key in enumerate(("G", "Gshift")):
        np.testing.assert_array_equal(data[key][:, 93:], np.stack([g(row)[j] for row in x]))
    for j, key in enumerate(order.NAMES):
        with _modules(_compile("inference.py", blocks.inference(key))) as mod:
            assert len(mod.inference.FEATURE_NAMES) == 1895 + blocks.WIDTH[key]
            np.testing.assert_array_equal(mod.inference.block_G(x[0])[j], data[key][0])
    data["Gcount"][0, 93] += 1.
    with pytest.raises(ValueError, match="Coverage"):
        order.check_design(data, orig)
    data["Gshift"][1, 2] += 1.
    with pytest.raises(ValueError, match="Changed C"):
        order.check_design(data, orig)
