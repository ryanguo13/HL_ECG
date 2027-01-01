"""One five-output closed-form head for masks or a concatenated ECG/mask vector."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import expit

from policies.seed_v0.training import _calibrate
from policies.track_b import mask_features


@dataclass(frozen=True)
class Head:
    coef: np.ndarray
    bias: np.ndarray
    slope: np.ndarray
    offset: np.ndarray

    def probabilities(self, vector):
        """Score one vector, or a matrix of independent observations."""
        return expit((vector @ self.coef + self.bias) * self.slope + self.offset)

    def predict_proba(self, strip, ecg_features=None):
        """Take a single mask strip, or 12 ECG channels followed by 24 masks.

        For B2, ecg_features is the T observation function bound to its
        fixed fit dictionary. No T prediction or supervised weights enter.
        """
        strip = np.asarray(strip)
        channels = 24 if ecg_features is None else 36
        if strip.shape != (channels, 5000):
            raise ValueError("Wrong channel count or length")
        x = mask_features.features(strip[-24:])
        if ecg_features is not None:
            x = np.concatenate((ecg_features(strip[:12]), x))
        if x.shape != (len(self.coef),) or not np.isfinite(x).all():
            raise ValueError("Incompatible observation vector")
        return self.probabilities(x)


def _solve(gram, rhs, x, y, mean_y, penalty, split, ratio):
    system = gram.copy(order="F")
    d = np.full(len(gram), penalty, dtype=np.float64)
    d[split:] *= ratio
    system[np.diag_indices_from(system)] += d
    factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
    coef = cho_solve(factor, rhs, check_finite=False)
    # Only diag(H) is needed. Bound triangular-solve scratch to 512 rows.
    leverage = np.full(len(x), 1 / len(x))
    for i in range(0, len(x), 512):
        z = solve_triangular(factor[0], x[i:i + 512].T, lower=True, check_finite=False)
        leverage[i:i + 512] += np.einsum("ij,ij->j", z, z)
    if not (leverage < 1).all():
        raise ArithmeticError("Invalid ridge leverage")
    loo = y - (y - mean_y - x @ coef) / (1 - leverage[:, None])
    return coef, loo


def fit_heads(x_fit, y_fit, *, ecg_width=0):
    """Use fit only. A single sweep supplies the shared and block controls.

    The dictionary, where present, is fixed for conditional leave-one-out.
    The unpenalized intercept is refit analytically for each omitted record.
    """
    x, y = (np.asarray(a, dtype=np.float64) for a in (x_fit, y_fit))
    if (x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all()
            or type(ecg_width) is not int or not 0 <= ecg_width < x.shape[1]
            or y.shape != (len(x), 5) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected finite features, binary five-label targets and a mask block")
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    xc = x - mean_x
    gram, rhs = xc.T @ xc, xc.T @ (y - mean_y)
    grids = {"B2": [], "B2_block": []} if ecg_width else {"B1": []}
    best = {}
    for penalty in (0.1, 1., 10., 100., 1000.):
        for ratio in ((0.1, 1., 10.) if ecg_width else (1.,)):
            coef, loo = _solve(gram, rhs, xc, y, mean_y, penalty, ecg_width, ratio)
            loss = float(np.square(y - loo).mean())
            for name, grid in grids.items():
                if name == "B2" and ratio != 1.:
                    continue
                grid.append(dict(penalty=penalty, ratio=ratio, mse=loss))
                # Ascending sweep. Exact ties prefer larger lambda, then ratio.
                if name not in best or loss <= grid[best[name][0]]["mse"]:
                    bias = mean_y - mean_x @ coef
                    best[name] = len(grid) - 1, Head(coef, bias, *_calibrate(loo, y)), loo
    return {name: (head, loo, {"grid": grids[name], "chosen_index": index})
            for name, (index, head, loo) in best.items()}
