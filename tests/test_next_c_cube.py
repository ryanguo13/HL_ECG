import numpy as np
import pytest

from scripts.next_hl.c_cube import split_c


def test_exact_factorial_columns_and_subsets():
    x = np.arange(3 * 93).reshape(3, 93)
    blocks = split_c(x, x[:, :1])
    for key, indices in {"Ct": np.r_[0:61], "Cp": np.r_[0, 61:77], "Cs": np.r_[0, 77:93],
                         "Ctp": np.r_[0:77], "Cps": np.r_[0, 61:93], "Cts": np.r_[0:61, 77:93]}.items():
        np.testing.assert_array_equal(blocks[key], x[:, indices])
    with pytest.raises(ValueError):
        split_c(x, x[:, 1:2])
