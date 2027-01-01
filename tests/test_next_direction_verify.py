import numpy as np
import pytest

from scripts.next_hl import direction_verify as audit
from scripts.next_hl.direction import NAMES


def test_mirrors_and_marginals():
    rng = np.random.default_rng(714)
    x = rng.normal(size=(6, 16, 408))
    x[:, :, :24] = rng.dirichlet(np.ones(24), size=(6, 16))
    p = np.full(24, 1/24)
    a = audit._moments(x, p)
    reverse = audit._moments(x[:, ::-1], p)
    alt = x.copy()
    for i in (0, 3, 5, 6):
        alt[:, [i, 15-i]] = x[:, [15-i, i]]
    other = audit._moments(alt, p)
    for k, w in zip(NAMES, audit.WIDTHS, strict=True):
        assert len(a[k]) == w
        sign = 1 if k in ("ABabs", "ABpool") else -1
        np.testing.assert_allclose(reverse[k], sign * a[k], rtol=0, atol=1e-14)
    for k in ("ABabs", "ABpool"):
        np.testing.assert_allclose(a[k], other[k], rtol=0, atol=1e-14)
    np.testing.assert_allclose(a["ABalt"], other["AB"])
    np.testing.assert_allclose(other["ABalt"], a["AB"])
    assert np.linalg.norm(a["AB"] - a["ABmean"]) > .01


def test_linear_ramp_and_zero_denominator():
    r = np.zeros((5, 16, 408))
    r[..., 10] = np.arange(16)
    a = audit._moments(r, np.full(24, 1/24))
    assert not a["ABs"].any() and not a["ABalt"].any()
    assert a["ABq"][10] == pytest.approx(1/np.sqrt(2.))
    np.testing.assert_allclose(a["AB"], a["ABmean"])


def test_no_direction_if_half_the_beats_reverse():
    x = np.tile(np.arange(16)[None, :, None], (6, 1, 408)).astype(float)
    x[::2] = x[::2, ::-1]
    a = audit._moments(x, np.full(24, 1/24))
    assert not a["AB"].any()
    assert a["ABabs"].any() and a["ABpool"].any()


def test_fail_closed():
    rows = [dict(outer=i, direct=32, missing=5+(i==4), support=3410-(i==4)*4,
                 errors=dict.fromkeys(NAMES, 0.),
                 perturbations={k: dict(changed=3400, rms_norm=1., mean_dot=.5) for k in NAMES[1:5]})
            for i in range(5)]
    assert audit.validate(rows)["support"] == 17046
    rows[0]["errors"]["AB"] = audit.TOL
    with pytest.raises(ValueError):
        audit.validate(rows)
