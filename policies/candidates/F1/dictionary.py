"""Fit-only F1 dictionary fragment inserted before the seed's ridge solver."""

from .inference import (
    CENTERS, N_COMPONENTS, N_PCS, check_dictionary, features_batch, posterior,
    sample_descriptors, whiten,
)


def _sample_patches(X):
    """At most 65,536 descriptors. Convert only one selected ECG at a time."""
    if X.ndim != 3 or X.shape[1:] != (12, 5000) or X.dtype.kind != "f" or len(X) < 2:
        raise ValueError("Expected at least two floating (12, 5000) ECGs")
    rows = np.linspace(0, len(X) - 1, min(len(X), 512), dtype=int)
    slots = np.arange(128) * len(CENTERS) // 128
    # Rotate the sampling grid across strips to avoid a fixed phase preference.
    return np.vstack([sample_descriptors(X[i], CENTERS[(slots + j) % len(CENTERS)])
                      for j, i in enumerate(rows)])


def _pca(patches):
    mean = patches.mean(axis=0)
    centered = patches - mean
    values, vectors = np.linalg.eigh(centered.T @ centered / len(patches))
    basis = vectors[:, -N_PCS:][:, ::-1].copy()
    # Canonicalize eigenvector signs and bound gain in rank-deficient samples.
    pivots = basis[np.abs(basis).argmax(axis=0), np.arange(N_PCS)]
    basis *= np.sign(pivots) / np.sqrt(np.maximum(values[-N_PCS:][::-1], 1e-6))
    return mean, np.ascontiguousarray(basis)


def _diagonal_em(z):
    # Initialize at deterministic radial quantiles to cover both quiet and
    # high-energy windows without letting an isolated outlier set a center.
    order = np.argsort((z * z).sum(axis=1), kind="stable")
    slots = (np.arange(N_COMPONENTS) + 0.5) * len(z) / N_COMPONENTS
    means = z[order[slots.astype(int)]]
    variances = np.ones_like(means)
    priors = np.full(N_COMPONENTS, 1.0 / N_COMPONENTS)
    squares = z * z
    for _ in range(24):
        q = posterior(z, priors, means, variances)
        mass = np.maximum(q.sum(axis=0), 1e-6)
        priors = mass / mass.sum()
        means = (q.T @ z) / mass[:, None]
        variances = np.maximum((q.T @ squares) / mass[:, None] - means**2, 0.02)
    return priors, means, variances


def fit_dictionary(X):
    patches = _sample_patches(X)
    mean, transform = _pca(patches)
    priors, means, variances = _diagonal_em(whiten(patches, mean, transform))
    return check_dictionary({
        "pca_mean": mean, "pca_whitening": transform, "gmm_priors": priors,
        "gmm_means": means, "gmm_vars": variances,
    })
