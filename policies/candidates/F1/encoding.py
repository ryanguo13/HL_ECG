"""F1 inference fragment inserted after the seed quality and waveform kernels."""

from scipy.ndimage import uniform_filter1d


SECOND_ORDER = True
N_COMPONENTS = 24
N_PCS = 16
CENTERS = np.arange(50, 4950, 5)
_LAGS = (3, 12, 48)  # at 500 Hz: 6, 24, 96 ms to either side
_DESC_WIDTH = 13 * (1 + 2 * len(_LAGS))
_SHAPES = {
    "pca_mean": (_DESC_WIDTH,),
    "pca_whitening": (_DESC_WIDTH, N_PCS),
    "gmm_priors": (N_COMPONENTS,),
    "gmm_means": (N_COMPONENTS, N_PCS),
    "gmm_vars": (N_COMPONENTS, N_PCS),
}
FEATURE_NAMES += tuple(
    f"fv.{moment}.g{k:02d}.pc{j:02d}"
    for moment in (("mean", "variance") if SECOND_ORDER else ("mean",))
    for k in range(N_COMPONENTS) for j in range(N_PCS)
)


def check_dictionary(artifact):
    for key, shape in _SHAPES.items():
        if (key not in artifact or artifact[key].shape != shape
                or not np.isfinite(artifact[key]).all()):
            raise ValueError("Invalid F1 dictionary array: " + key)
    priors = artifact["gmm_priors"]
    if (np.any(priors <= 0) or abs(priors.sum() - 1) > 1e-8
            or np.any(artifact["gmm_vars"] <= 0)):
        raise ValueError("Invalid F1 mixture weights or variances")
    return {key: artifact[key] for key in _SHAPES}


def _descriptors(x, weight, centers):
    # Each row is one synchronous 12-lead patch and its spatial standard
    # deviation (GFP). Remove slow drift with a centered 1 s moving average.
    v = (x - uniform_filter1d(x, 501, axis=1)) * weight[:, None]
    field = np.vstack((v, v.std(axis=0))).T
    mid = field[centers]
    parts = [mid]
    # Signed differences on both sides preserve local order and curvature.
    # Boost short-lag changes before PCA to retain fast components.
    for lag, gain in zip(_LAGS, (3.0, 1.0, 0.5)):
        parts.append((mid - field[centers - lag]) * gain)
        parts.append((field[centers + lag] - mid) * gain)
    return np.concatenate(parts, axis=1)


def sample_descriptors(x, centers):
    centered, checks = _inspect(_single(x))
    return _descriptors(centered[0], checks["weight"][0], centers)


def whiten(patches, mean, transform):
    return np.clip((patches - mean) @ transform, -12.0, 12.0)


def posterior(z, priors, means, variances):
    """Stable diagonal Gaussian responsibilities without an N x K x D array."""
    precision = 1.0 / variances
    logits = z @ (means * precision).T - 0.5 * ((z * z) @ precision.T)
    logits += np.log(priors) - 0.5 * (np.log(variances) + means**2 * precision).sum(axis=1)
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    return logits


def fisher(patches, dictionary):
    z = whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    priors = dictionary["gmm_priors"]
    means, variances = dictionary["gmm_means"], dictionary["gmm_vars"]
    q = posterior(z, priors, means, variances).T
    counts, first = q.sum(axis=1, keepdims=True), q @ z
    divisor = len(z) * np.sqrt(priors[:, None])
    u = (first - counts * means) / (divisor * np.sqrt(variances))
    if SECOND_ORDER:
        squares = q @ (z * z) - 2 * means * first + counts * means**2
        v = (squares / variances - counts) / (np.sqrt(2.0) * divisor)
        u = np.concatenate((u, v))
    code = (np.sign(u) * np.sqrt(np.abs(u))).ravel()
    return code / max(np.linalg.norm(code), 1e-12)


def _kernel(x, dictionary):
    centered, checks = _inspect(x)
    base, _ = _seed_kernel(centered, checks)
    codes = np.stack([fisher(_descriptors(row, w, CENTERS), dictionary)
                      for row, w in zip(centered, checks["weight"])])
    return np.concatenate((base, codes), axis=1), checks
