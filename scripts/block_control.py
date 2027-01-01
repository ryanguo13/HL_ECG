"""Build the fit-only, two-penalty attribution control for an arena candidate."""

from harness.audit_rules import audit_source


_SHARED = """    identity = np.eye(x.shape[1])
    losses = np.empty_like(_LAMBDAS)
    best_loss = np.inf
    for i, penalty in enumerate(_LAMBDAS):
        factor = cho_factor(gram + penalty * identity, lower=True, check_finite=False)"""

_BLOCKS = """    if x.shape[1] <= {split}:
        raise ValueError("The new feature block must be nonempty")
    lambdas = np.repeat(_LAMBDAS, 3)
    ratios = np.tile([0.1, 1.0, 10.0], len(_LAMBDAS))
    losses = np.empty_like(lambdas)
    best_loss = np.inf
    diagonal = np.diag_indices_from(gram)
    for i, (penalty, ratio) in enumerate(zip(lambdas, ratios, strict=True)):
        d = np.full(x.shape[1], penalty)
        d[{split}:] *= ratio
        system = gram.copy(order="F")
        system[diagonal] += d
        factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=False)"""


def training_source(training: bytes, split: int) -> bytes:
    """Change only the seed-style fit solver, retaining any fit-only dictionary.

    Columns before split use the parent penalty. The remaining columns use
    that penalty times the candidate ratio. Each diagnostic array indexes
    the same 15 pairs in increasing (parent penalty, ratio) order.
    """
    if type(split) is not int or split < 1:
        raise ValueError("split must be a positive integer")
    source = training.decode("utf-8").replace("\r\n", "\n")
    changes = (
        (_SHARED, _BLOCKS.format(split=split)),
        ("one shared penalty for all five labels", "two block penalties shared across all five labels"),
        ("Xcᵀ Xc + λI", "Xcᵀ Xc + diag(d)"),
        ("The grid is ascending. Exact ties favor the stronger penalty.",
         "On exact ties prefer the larger parent penalty, then the larger ratio."),
        ("best_lambda = penalty", "best_lambda = penalty\n            best_ratio = ratio"),
        ("lambdas=_LAMBDAS,", "lambdas=lambdas,\n        ratios=ratios,"),
        ("best_lambda=np.array(best_lambda),",
         "best_lambda=np.array(best_lambda),\n        best_ratio=np.array(best_ratio),"),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected ridge training template at {old.splitlines()[0]!r}")
        source = source.replace(old, new)
    result = source.encode("utf-8")
    audit_source(result, "training.py")
    return result
