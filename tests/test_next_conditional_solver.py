"""AD and each deletion against direct primal solves on a sparse synthetic fixture."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from scripts.next_hl import conditional_check, conditional_solver as ad
from policies.candidates.next_ad.features import _ad_blocks


def test_all_heads_and_dup_coordinates_match_direct_solves(monkeypatch):
    n = 47
    rng = np.random.default_rng(313)
    t, f, z, h, data = [np.full((n, w), .3) for w in (1895, 408, 408, 639, 2688)]
    for x, indices in ((t, [0, 1894]), (f, [0, 407]), (z, [0, 407]), (h, [0, 350, 351, 638]),
                       (data, [0, 383, 384, 959, 960, 1535, 1536, 2111, 2112, 2113, 2687])):
        x[:, indices] = rng.normal(size=(n, len(indices))) * np.geomspace(.003, 6., len(indices))
    blocks = _ad_blocks(data, ad.NAMES)
    y = rng.integers(2, size=(n, 5))
    for a in (t, f, z, h, y, *blocks.values()):
        a.flags.writeable = False
    sizes, original = [], ad._extend

    def trace(gram, *args):
        sizes.append(len(gram))
        return original(gram, *args)

    monkeypatch.setattr(ad, "_extend", trace)
    with threadpool_limits(1):
        heads = ad.solve(t, f, z, h, y, blocks)
        errors = conditional_check.verify(t, f, z, h, y, blocks, heads)
    assert errors["mean"] < 1e-12 and errors["ridge"] < 1e-9
    assert tuple(heads) == tuple(conditional_check.WIDTHS)
    assert sizes.count(8) == 6  # two active D and both copies of three active C coordinates
    for name, added in blocks.items():
        x = np.column_stack((t, f, z, added, h))
        w, b = heads[name]
        for j in range(5):
            active = np.ptp(x, axis=0) != 0
            if j == 1:
                active[2303:2711] = False
            else:
                active[2711:-639] = False
            if j not in (2, 4):
                active[-288:] = False
            assert not w[:, ~active, j].any()
            irel = np.flatnonzero(active) >= x.shape[1]-639
            a = x[:, active]
            scale = np.where(irel, .1/a.std(0), 1.)
            centered = (a-a.mean(0))*scale
            for g, (lam, mult) in enumerate(ad.GRID):
                penalty = lam*np.where(irel, mult, 10 if j in (2, 4) else 1)
                direct = np.linalg.solve(centered.T @ centered + np.diag(penalty),
                                         centered.T @ (y[:, j]-y[:, j].mean()))
                np.testing.assert_allclose(w[g, active, j], scale*direct, atol=2e-10, rtol=0)
                assert b[g, j] == pytest.approx(y[:, j].mean()-a.mean(0) @ (scale*direct), abs=2e-10)


@pytest.mark.parametrize("arm,col", [("ADdup", 960), ("ADshift", 384), ("ADmean", 0),
                                      ("ADcov", 384), ("ADnoD", 0)])
def test_changed_shared_columns_rejected(arm, col):
    blocks = _ad_blocks(np.zeros((1, 2688)), ad.NAMES)
    blocks[arm] = blocks[arm].copy()
    blocks[arm][0, col] = 1e-16
    with pytest.raises(ValueError, match="shared"):
        ad.validate(blocks, 1)
