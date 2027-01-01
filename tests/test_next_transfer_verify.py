"""Check AG's independent formula and released aggregate audit."""
from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import transfer_verify as verify
from scripts.next_hl.order_ledger import _read


def test_cross_time_contrast_and_reference_sign():
    u = np.zeros((1, 16, 12))
    r = np.zeros((1, 12, 12))
    u[0, :8, 0], u[0, 8:, 0] = 1, -1
    r[0, ::2, 0], r[0, 1::2, 0] = 1, -1
    codes, errors = verify._reference(u, r)
    assert max(errors.values()) < 1e-12
    assert not codes["AGturn"].any()
    np.testing.assert_allclose(codes["AGiso"], codes["AG"], atol=1e-15)
    # The opposite phase mean is zero in both directions, but each second moment is nonzero.
    np.testing.assert_allclose(codes["AGq"], u.ravel()/8/np.sqrt(2*(.25+1/144)), atol=1e-15)
    other, _ = verify._reference(u, -r)
    np.testing.assert_array_equal(other["AGq"], codes["AGq"])
    np.testing.assert_array_equal(other["AGr"], -codes["AGr"])
    assert np.linalg.norm(codes["AGr"]) > 0


@pytest.mark.parametrize("n", [0, 1, 4])
def test_static_target_and_zero_reference(n):
    codes, errors = verify._reference(np.zeros((n, 16, 12)), np.ones((n, 12, 12)))
    assert {k: x.size for k, x in codes.items()} == verify.WIDTHS
    assert all(not x.any() for x in codes.values()) and max(errors.values()) < verify.TOL


def test_release():
    data = _read("transfer_verify")
    verify.check_public(data)
    assert data["summary"]["direct"] == 160
    changed = deepcopy(data)
    changed["folds"][0]["errors"]["spectrum"] = 1.
    with pytest.raises(ValueError):
        verify.check_public(changed)
