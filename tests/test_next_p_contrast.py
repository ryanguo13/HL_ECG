"""Check complement algebra, conditional attribution and public pair margins."""

import numpy as np
import pytest

from scripts.next_hl import p_contrast as audit
from scripts.next_hl.p_shards import Strips


def _strips(change):
    q = np.zeros((3, 3, 24))
    s = np.zeros((3, 3, 24, 16))
    mask = np.zeros((3, 980), bool)
    mask[:2, :400] = True
    q[:2, :, :2] = [.5, .5]
    if change == "mass":
        q[:2, 0, :2] = [.9, .1]
        q[:2, 2, :2] = [.2, .8]
        q[1, :, 2] = [1.e-250, 1.e-250, 0.]
    s[:, :, :, 0] = .25 * q
    s[:, :, :, 1] = -.125 * q
    if change == "conditional":
        s[:, 0] *= -1
    return Strips(np.arange(3), mask, q, s, np.full(24, 1 / 24))


def _weights():
    w = np.zeros((408, 5))
    w[0] = 1.
    w[24] = 2.
    w[24 + 16] = -1.
    return w


@pytest.mark.parametrize("change", ["mass", "conditional", "none"])
def test_exact_decomposition_zeros_and_tiny_occupancies(change):
    strips, coef = _strips(change), _weights()
    x, err = audit._parts(strips, coef)
    assert err < 1e-14
    assert not x[2].any()  # unsupported rows and empty components
    if change == "mass":
        assert np.any(x[:2, :, 3] > 0)
        np.testing.assert_allclose(x[:, :, [4, 8]], 0., atol=1e-14)
    elif change == "conditional":
        assert np.all(x[:2, :, 4] < 0)
        np.testing.assert_allclose(x[:, :, [2, 3, 5]], 0., atol=1e-14)
    else:
        np.testing.assert_allclose(x[:, :, 2:], 0., atol=1e-14)
    for row in range(2):
        direct = []
        for g in (0, 1, 2):
            q, s = strips.Q[row, g], strips.S[row, g].ravel()
            u, v = np.sqrt(q), np.sign(s)*np.sqrt(abs(s))
            direct.append((u @ coef[:24] / np.linalg.norm(u)
                           + v @ coef[24:] / np.linalg.norm(v)) / np.sqrt(2))
        full = x[row, :, :2].sum(1)
        np.testing.assert_allclose(full, direct[1], atol=1e-14)
        np.testing.assert_allclose(full + x[row, :, 2:6].sum(1), direct[0], atol=1e-14)
        np.testing.assert_allclose(full + x[row, :, 6:].sum(1), direct[2], atol=1e-14)


def test_invalid_complement_and_head_fail_closed():
    strips = _strips("mass")
    with pytest.raises(ValueError, match="head"):
        audit._parts(strips, np.zeros((407, 5)))
    strips.Q[0, 1, :2] = [.01, .99]
    with pytest.raises(ValueError, match="complementary"):
        audit._parts(strips, _weights())


def test_pair_means_preserve_half_ties_but_exclude_unsupported_endpoints():
    y = np.array([True, False, True, False, True, False])
    valid = np.array([True, True, False, True, True, False])
    raw = np.array([[.01, .01, .03, .02, .01, .04], [.03, .01, .01, .02, .02, .04]])
    parts = np.arange(60).reshape(6, 10) / 66.
    result = audit._pairs(y, raw, parts, valid)
    for idx, key in enumerate(audit.CELLS):
        n, mass = 0., 0.
        sums = np.zeros(10)
        for a in np.flatnonzero(y):
            for b in np.flatnonzero(~y):
                k, p = np.where(raw[:, a] == raw[:, b], .5, raw[:, a] < raw[:, b])
                close = abs(raw[0, a] - raw[0, b]) <= audit.LIMIT
                w = [max(0, k-p), max(0, p-k), min(k, p), float(close)][idx]
                mass += w
                if valid[a] and valid[b]:
                    n += w
                    sums += w * (parts[a] - parts[b])
        cell = audit._stats(result[key])
        assert (cell["mass"], cell["supported"]) == (mass, n)
        if n:
            np.testing.assert_allclose(list(cell["means"].values()), sums / n, atol=1e-10)
        else:
            assert cell["means"] is cell["diagnostics"] is None
    assert result["fixed"]["mass"] % 1 == .5


def test_published_cells_recover_fold_sums_and_previous_margins():
    report = audit._read("p_contrast")
    source = dict(cells=audit._read("p_cells")["summary"]["folds"],
                  margins=audit._read("p_margins")["groups"])
    assert report["max_projection_error"] < audit.ATOL
    assert report["near_limit"] == audit.LIMIT
    assert set(report["groups"]) == set(audit.GROUPS)
    for group, panel in report["groups"].items():
        for i, row in zip(audit.FOLDS, panel["folds"], strict=True):
            audit._check(row, group, i, source)
        for key, total in panel["total"].items():
            rows = [r[key] for r in panel["folds"]]
            for field, size in (("all_QS", "mass"), ("means", "supported")):
                assert total[size] == sum(r[size] for r in rows)
                values = [list(r[field].values()) if field == "means" else r[field] for r in rows]
                mean = np.average(values, axis=0, weights=[r[size] for r in rows])
                expected = list(total[field].values()) if field == "means" else total[field]
                np.testing.assert_allclose(mean, expected, atol=2e-11, rtol=0)
            assert 0 < total["supported"] <= total["mass"]
            assert all(-1 <= v <= 1 for v in total["diagnostics"].values())
    assert report["groups"]["MI_vs_pure_NORM"]["total"]["introduced"]["mass"] == 15349
    bad = report["groups"]["MI_only"]["folds"][0]
    bad["fixed"]["all_QS"][0] += .01
    with pytest.raises(ValueError, match="margins"):
        audit._check(bad, "MI_only", 0, source)
