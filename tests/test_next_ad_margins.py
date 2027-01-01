"""Synthetic and published-only checks for the AC/AD fixed-head comparison."""

from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import ad_margins as audit
from scripts.next_hl.order_ledger import _read


def test_separate_signed_roots_norms_and_weights():
    l, w = np.zeros((2, 24, 24))
    l[0, :2] = [4., 1.]
    w[0, :2] = [-4., 2.]
    l[1, 1] = -3.
    mass = np.r_[.999, 1., np.zeros(22)]
    prior = np.full(24, 1/24)
    coef = np.arange(3 * 576).reshape(3, 24, 24) / 1000
    code, parts, stats = audit._account(l, w, mass, prior, coef)

    def root(a):
        x = a / np.sqrt(prior[:, None])
        return x / np.sqrt(abs(x)+1/980)

    aa, ll, ww = map(root, (l+w, l, w))
    c = aa / np.linalg.norm(aa) / np.sqrt(2)
    u, v = ll / np.linalg.norm(ll) / 2, ww / np.linalg.norm(ww) / 2
    np.testing.assert_allclose(code.reshape(3, 24, 24), [c, u, v], rtol=0, atol=1e-15)
    a = (coef[0] * c).sum()
    b = (coef[0] * (ll+ww)).sum() / np.sqrt(2) / np.linalg.norm(aa)
    d = (coef[0] * (u+v)).sum() / np.sqrt(2)
    dx = coef[1]*u + coef[2]*v - coef[0]*c
    np.testing.assert_allclose(parts, [b-a, d-b, dx.sum()+a-d, dx[0].sum(), dx[0, 0]])
    np.testing.assert_allclose(stats, [abs(dx[0]).sum(), abs(dx).sum(), 6., 14., abs(dx[0, 0])])


def test_zero_and_opposing_moments_do_not_divide_by_the_total():
    z = np.zeros((24, 24))
    prior, mass = np.ones(24)/24, np.ones(24)
    for l in (z, np.eye(24)):
        c, parts, stats = audit._account(l, -l, mass, prior, np.ones((3, 24, 24)))
        np.testing.assert_array_equal(c[:576], 0.)
        np.testing.assert_array_equal(parts, 0.)
        assert np.isfinite(stats).all()
    with pytest.raises(ValueError):
        audit._account(z, z, -mass, prior, np.ones((3, 24, 24)))


def test_aligned_half_layers_never_count_unshared_ties():
    # AC incorrect, AD correct. Two ties follow AD only in the strict-loss layer.
    scores = np.array([[0, 0, 0, 0], [1, -1, 0, 0], [0, 1, 0, 1], [-1, 0, 0, 0]])
    fixed, lost = audit._layers(scores, np.array([True, False, False, False]))
    assert fixed[0] == lost[0] == 1
    assert fixed[2].tolist() == [1] and fixed[3].tolist() == [0]
    assert lost[2].tolist() == [3] and lost[3].tolist() == [1]
    with pytest.raises(ValueError):
        list(audit._layers(scores, np.ones(4, dtype=bool)))


def test_common_changes_and_direct_rank_allocation():
    truth = np.array([True, False, False])
    scores = np.array([[0., 0., 0., 0.], [1., -1., -1., -1.], [-1., 1., 1., -1.]])
    parts = np.array([[0., 0., 0., 0., 0.], [1., -1., 0., -3., 1.], [0., 1., 1., 2., 0.]])
    extra = np.array([[0., 0., 0., 0., 0.], [1., -2., -1., 0., 0.], [-2., 2., 1., 0., 0.]])
    stats = np.tile([0., 2., 1., 4., 1.], (3, 1))
    expected = dict(pairs=2, cells2={"1111": [2, 0], "1000": [0, 2]})
    row = audit._panel(truth, scores, parts, extra, stats, expected)
    hit = row["fixed"]
    assert hit["n"] == hit["cross_flips"] == hit["opposite_uv"] == 1
    assert hit["cancel_uv"] == hit["opposed_share"] == .5 and hit["cancel_raw"] == .75
    assert row["introduced"] == dict(n=0)
    increments = np.column_stack((parts[:, :2], extra[:, :3]))
    result = np.zeros(5)
    for order in permutations(range(5)):
        s = scores[:, 0].copy()
        for j in order:
            before = np.sign(s[0] - s[1:])
            s += increments[:, j]
            result[j] += (np.sign(s[0] - s[1:]) - before).sum() / 2
    np.testing.assert_allclose(row["order"], result/120, atol=1e-7)
    with pytest.raises(ValueError):
        audit._panel(truth, scores, parts, extra, stats, dict(pairs=2, cells2={"1100": [2, 2]}))


def test_all_public_rank_totals_and_margin_identities():
    public = _read("ad_margins")
    joint = _read("conditional_cases")
    assert public["split"] == "fit" and public["arms"] == list(audit.ARMS)
    assert public["gaps"] == list(audit.GAPS) and public["order"] == list(audit.ORDER)
    assert sum(r["n"] for r in public["checks"]) == public["n"] == 17072
    assert sum(r["missing"] for r in public["checks"]) == 26
    assert [r["outer"] for r in public["checks"]] == list(range(5))
    assert max(max(r["errors"].values()) for r in public["checks"]) < audit.ATOL
    assert set(public["groups"]) == set(audit.GROUPS)
    for key, rows in public["groups"].items():
        for r, ref in zip(rows, joint["groups"][key]["patterns"], strict=True):
            assert r["pairs"] == ref["positive"]*ref["negative"]
            changed, common = [0, 0], [0, 0]
            for bits, count in ref["rank2"].items():
                ac, ad, mean, cov = [int(bits[joint["models"].index(k)]) for k in audit.ARMS]
                if ac != ad:
                    changed[ad] += count/2
                    if ad == mean == cov:
                        common[ad] += count/2
            assert sum(r["order"]) == pytest.approx(changed[0]-changed[1], abs=3e-7)
            for j, side in enumerate(("fixed", "introduced")):
                a = r[side]
                assert a["n"] == common[j] and 0 <= a["cross_flips"] <= a["n"]
                assert 0 < a["pos"] <= ref["positive"] and 0 < a["neg"] <= ref["negative"]
                for k in ("low_share", "opposed_share", "cancel_raw", "cancel_uv", "opposite_uv"):
                    assert 0 <= a[k] <= 1
                gap = dict(zip(audit.GAPS, a["gaps"], strict=True))
                dx = gap["U"] + gap["V"] - gap["C"]
                assert sum(gap[k] for k in ("root", "norm", "coef")) == pytest.approx(dx, abs=4e-10)
                assert gap["AC"]+gap["old"]+gap["D"]+dx == pytest.approx(gap["AD"], abs=4e-10)
