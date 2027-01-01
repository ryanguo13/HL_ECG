"""Synthetic checks for the two training objectives on the same T matrix."""

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source, runtime_guard
from policies.candidates.next_e import solver


def _fixture():
    # Unequal counts, coincident NORM and CD, and singleton strata.
    y = np.array([
        [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
        [1, 0, 0, 1, 0], [0, 1, 0, 0, 0], [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1],
        [0, 1, 1, 0, 0], [0, 0, 1, 0, 1], [0, 1, 0, 1, 1],
    ], dtype=np.int64)
    x = np.random.default_rng(312).normal(size=(len(y), 6))
    x[:, 0] *= 7
    x[:, 1] = x[:, 2]
    return x - x.mean(axis=0), y


def _enumerate(x, y, target):
    others = [k for k in range(1, 5) if k != target]
    pairs = list(product(np.flatnonzero(y[:, target]), np.flatnonzero(y[:, target] == 0)))
    differences = np.array([x[p] - x[q] for p, q in pairs])
    strata = [(any(y[p, others]), any(y[q, others])) for p, q in pairs]
    sizes = Counter(strata)
    return differences, {
        "E": np.array([1 / (len(sizes) * sizes[s]) for s in strata]),
        "F": np.full(len(pairs), 1 / len(pairs)),
    }


@pytest.mark.parametrize("single_label", [False, True])
def test_pair_moments_and_solutions_match_explicit_pairs(single_label):
    x, y = _fixture()
    if single_label:
        keep = y.sum(axis=1) == 1
        x, y = x[keep], y[keep]
        x -= x.mean(axis=0)
    penalties = (10.0, 0.1, 1.0)
    x.flags.writeable = y.flags.writeable = False
    fitted = solver.solve(x, y, penalties)
    assert set(fitted) == {"E", "F"}
    n, d = x.shape
    for target in range(5):
        diff, laws = _enumerate(x, y, target)
        pos = y[:, target].astype(bool)
        other = np.delete(y, [0, target], axis=1).any(axis=1)
        moments = solver._pair_moments(x, pos, other, x.T @ x, None)
        for key, second, first in moments:
            assert fitted[key].shape == (len(penalties), d, 5)
            mass = laws[key]
            np.testing.assert_allclose(first, mass @ diff, atol=1e-13)
            np.testing.assert_allclose(second, (diff.T * mass) @ diff, atol=1e-13)
            # Solve the augmented least-squares problem directly, without
            # forming normal equations or sharing the production Cholesky.
            root = np.sqrt(mass)
            response = np.r_[root, np.zeros(d)]
            for i, penalty in enumerate(penalties):
                design = np.vstack((root[:, None] * diff, np.sqrt(2 * penalty / n) * np.eye(d)))
                expected = np.linalg.lstsq(design, response, rcond=None)[0]
                np.testing.assert_allclose(fitted[key][i, :, target], expected, atol=1e-12, rtol=1e-11)
    if single_label:
        np.testing.assert_allclose(fitted["E"][:, :, 0], fitted["F"][:, :, 0])
    else:
        assert not np.allclose(fitted["E"], fitted["F"])


def test_audited_pair_solver_deterministic_and_row_invariant():
    x, y = _fixture()
    source = Path(solver.__file__).read_bytes()
    audit_source(source, "training.py")
    code = compile(source, "training.py", "exec")
    namespace = {"__name__": "training"}
    with runtime_guard():
        exec(code, namespace)
        one = namespace["solve"](x, y, [2])
        two = namespace["solve"](x, y, [2])
        reverse = namespace["solve"](x[::-1], y[::-1], [2])
    for key in ("E", "F"):
        np.testing.assert_array_equal(one[key], two[key])
        np.testing.assert_allclose(one[key], reverse[key], atol=1e-13)


@pytest.mark.parametrize("grid", [[], [0], [-1], [np.nan], [np.inf], [[1]]])
def test_invalid_regularization_rejected(grid):
    with pytest.raises(ValueError, match="lambdas"):
        solver.solve(*_fixture(), grid)


def test_invalid_training_inputs_rejected():
    x, y = _fixture()
    with pytest.raises(ValueError, match="binary"):
        solver.solve(x, y[:, :-1], [1])
    with pytest.raises(ValueError, match="binary"):
        solver.solve(x, y * 0.5, [1])
    for constant in (0, 1):
        y[:, 3] = constant
        with pytest.raises(ValueError, match="both positive and negative"):
            solver.solve(x, y, [1])
    x[0, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        solver.solve(x, y, [1])
