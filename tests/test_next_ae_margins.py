"""Synthetic and public-only checks for AE's grouped-fit margin accounting."""

from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import ae_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("arm", audit.ARMS)
def test_ae_original_units_and_zero_columns(arm):
    width = {"AC": 0, "AEoff": 0, "AEsym": 792, "AEskew": 792}.get(arm, 1584)
    shapes = [1895, 408, 408, 639, width]
    t, f, z, h, extra = [np.ones((2, n)) for n in shapes]
    w = np.column_stack((np.ones(4310 + width), np.arange(4310 + width)))
    w[2711:3671] = 0
    parts = audit._parts(t, f, z, h, extra, arm, w)
    assert parts.shape == (2, 2, 8)
    expected = [1895, 408, 408, 351, 144, 144,
                792 if width and arm != "AEskew" else 0, 792 if width and arm != "AEsym" else 0]
    np.testing.assert_array_equal(parts[0, 0], expected)
    np.testing.assert_array_equal(parts.sum(-1), np.tile(w.sum(0), (2, 1)))
    assert parts[1, 1, 4] == w[-288:-144, 1].sum()
    assert parts[1, 1, 5] == w[-144:, 1].sum()
    w[3670, 0] = 1
    with pytest.raises(ValueError, match="MI-only"):
        audit._parts(t, f, z, h, extra, arm, w)


def _auc(truth, scores):
    delta = scores[truth, None] - scores[~truth]
    return np.mean(np.sign(delta)+1)/2


def test_two_output_delete_one_matches_recounting_both_sides_and_ties():
    labels = np.zeros((7, 5), dtype=bool)
    labels[[1, 5, 6], 2] = True
    labels[[0, 2, 5, 6], 4] = True
    raw = (np.arange(28).reshape(7, 2, 2)**2 % 7).astype(float)
    changes = []
    for k, c in enumerate((2, 4)):
        diff = []
        for i in range(len(raw)):
            keep = np.arange(len(raw)) != i
            a, b = [_auc(labels[keep, c], raw[keep, j, k]) for j in range(2)]
            diff.append(a-b)
        changes.append(diff)
        np.testing.assert_allclose(audit._delete_one(labels[:, c], raw[:, :, k]), diff, atol=1e-15)
    both = np.sum(changes, axis=0)/5
    stability = audit._stability(labels, raw, 1)
    assert stability["low"] == pytest.approx(min(both))
    assert stability["high"] == pytest.approx(max(both))
    assert stability["negative"] == (both < -1e-15).sum()
    assert stability["positive"] == (both > 1e-15).sum()
    with pytest.raises(ValueError):
        audit._delete_one(np.arange(7) == 1, raw[:, :, 0])


def test_aligned_half_pairs_include_only_shared_layers():
    truth = np.array([True, False, False, False])
    # On row 1 AE fixes AC. The other two arms tie on just one half-layer.
    scores = np.array([[0, 0, 0, 0], [-1, 1, 0, 0], [1, -1, -1, -1], [0, 0, 0, 0]])
    left, right, layer, wrong = audit._layers(truth, scores)
    np.testing.assert_array_equal(left, 0)
    common = (wrong[:, [0, 2, 3]] != wrong[:, 1:2]).all(1)
    only = (wrong[:, 1:] != wrong[:, :1]).all(1)
    assert list(zip(right[common], layer[common])) == [(1, 0)]
    assert list(zip(right[only], layer[only])) == [(2, 0), (1, 1), (2, 1)]
    assert not len(audit._layers(truth, np.zeros_like(scores))[0])
    with pytest.raises(ValueError):
        audit._layers(~np.ones(4, bool), scores)


def test_three_way_order_average_and_refits_are_distinct():
    truth = np.array([True, False, False, True])
    start = np.array([-1., 1., 0., 0.])
    change = np.zeros((4, 8))
    change[:, [3, 6, 7]] = [[1., 1., 1.], [0., 2., -1.], [1., 0., -1.], [0., 0., -1.]]
    end = start + change.sum(1)
    expected = np.zeros(8)
    for order in permutations((3, 6, 7)):
        s = start.copy()
        for j in order:
            expected[j] += 4*(_auc(truth, s+change[:, j]) - _auc(truth, s))/6
            s += change[:, j]
    row = audit._effects(truth, start, end, change)
    np.testing.assert_allclose(row["eight"], expected, atol=1e-8)
    np.testing.assert_allclose(row["three"], expected[[3, 6, 7]], atol=1e-8)
    raw = np.column_stack((end, start, end, end, -end, end, start))
    out = audit._deletions(truth, raw, change[:, None, :])
    for key, values in (("fixed", (end-change[:, 6], end-change[:, 7], end-change[:, 6:].sum(1))),
                        ("refit", (-end, end, start))):
        assert out[key] == [4*(_auc(truth, end) - _auc(truth, x)) for x in values]
    assert out["fixed"] != out["refit"]


def test_changed_old_columns_cancel_only_on_the_exact_selected_pair():
    start = np.array([-1., -2.])
    terms = np.zeros((2, 8))
    terms[0, [0, 6, 7]] = [-1., 4., -1.]
    terms[1, [0, 6, 7]] = [2., 0., 1.]
    row = audit._cohort(start, terms, np.ones(2), np.zeros(2), np.array([0, 0]),
                        np.array([1, 2]), np.ones(2, bool))
    assert row["n"] == 1 and row["pos"] == 1 and row["neg"] == 2
    assert row["opposite_old"] == row["opposite_sa"] == row["new_only"] == .5
    assert row["cancel"] == pytest.approx(1-5/7)


def test_public_ae_totals_against_joint_bitmap_and_signed_margins():
    result = _read("ae_margins")
    cases = _read("orientation_cases")
    assert result["split"] == "fit" and result["grid"] == [10, 10]
    assert result["arms"] == list(audit.ARMS) and result["terms"] == list(audit.TERMS)
    checks = result["checks"]
    assert [r["outer"] for r in checks] == list(range(5))
    assert sum(r["n"] for r in checks) == result["n"] == 17072
    assert sum(r["missing_i"] for r in checks) == 18
    assert sum(r["missing_ac"] for r in checks) == 26
    for row in checks:
        assert max(row["errors"].values()) < audit.ATOL
        assert set(row["macro_delete_one"]) == set(audit.REFS)
        for v in row["macro_delete_one"].values():
            assert v["positive"] + v["negative"] + v["tied"] == row["n"]
            assert (v["low"] < 0) == bool(v["negative"])
            assert (v["high"] > 0) == bool(v["positive"])
    assert set(result["groups"]) == set(audit.GROUPS)
    slots = [cases["models"].index(k) for k in audit.ARMS]
    for group, rows in result["groups"].items():
        for row, bitmap in zip(rows, cases["groups"][group]["patterns"], strict=True):
            assert row["pairs"] == bitmap["positive"] * bitmap["negative"]
            bits = np.array([[int(s[j]) for j in slots] for s in bitmap["rank2"]])
            mass = np.array(list(bitmap["rank2"].values()))/2
            diff = bits - bits[:, :1]
            assert row["deletion"]["refit"] == (mass @ diff[:, 4:]).tolist()
            assert len(row["deletion"]["fixed"]) == 3
            for j, ref in enumerate(audit.REFS, 1):
                arm = row["vs"][ref]
                assert mass @ diff[:, j] == arm["net"]
                assert sum(arm["three"]) == pytest.approx(arm["net"], abs=2e-8)
                assert sum(arm["eight"]) == pytest.approx(arm["net"], abs=5e-8)
                for state, sign in (("fixed", 1), ("introduced", -1)):
                    masks = {state: diff[:, j] == sign}
                    if ref == "AC":
                        masks["common_"+state] = masks[state] & (diff[:, 2:4] == 0).all(1)
                        masks["only_"+state] = (diff[:, 1:4] == sign).all(1)
                    for name, mask in masks.items():
                        s = arm[name]
                        assert mass[mask].sum() == s["n"]
                        if s["n"]:
                            assert sum(s["gaps"][:-1]) == pytest.approx(s["gaps"][-1], abs=6e-10)
                            assert 0 <= s["new_only"] <= s["n"]
                            assert 0 < s["pos"] <= bitmap["positive"] and 0 < s["neg"] <= bitmap["negative"]
                            for key in ("opposite_old", "opposite_sa", "cancel"):
                                assert 0 <= s[key] <= 1


def test_public_tables_reproduce_fold_denominators_and_pooled_pair_weights():
    report = (PUBLIC / "ae_margins.md").read_text(encoding="utf-8")
    data = _read("ae_margins")
    groups = data["groups"]
    labels = dict(STTC="STTC", STTC_MI="伴 MI 的 STTC", HYP="HYP", HYP_no_STTC="无 STTC 的 HYP")

    def check(*values):
        line = "| " + " | ".join(values).replace("-", "−") + " |"
        assert line in report.splitlines()

    for name in audit.REFS:
        first = [groups[k][0] for k in ("STTC", "HYP")]
        net = [r["vs"][name]["net"] for r in first]
        macro = sum(v/r["pairs"] for v, r in zip(net, first, strict=True))*1e6/5
        s = data["checks"][0]["macro_delete_one"][name]
        check(name, *(f"{v:+,.0f}" for v in net), f"{macro:+.2f}",
              f"{s['low']*1e6:+.2f} 至 {s['high']*1e6:+.2f}", f"{s['negative']:,}")
    for key, rows in groups.items():
        deletion = np.sum([r["deletion"]["fixed"] + r["deletion"]["refit"] for r in rows], axis=0)
        check(labels[key], *(f"{v:+,.0f}" for v in deletion))
        for ref in audit.REFS:
            rate = np.mean([np.r_[r["vs"][ref]["three"], r["vs"][ref]["net"]]*1e6/r["pairs"]
                            for r in rows], axis=0)
            check(labels[key], ref, *(f"{x:+,.2f}" for x in rate))
        if key in ("STTC_MI", "HYP_no_STTC"):
            for prefix, cohort in (("common_", "共同"), ("only_", "仅 AE ")):
                for suffix, direction in (("fixed", "修复"), ("introduced", "新增")):
                    a = [r["vs"]["AC"][prefix+suffix] for r in rows]
                    n = [r["n"] for r in a]
                    v = np.average([r["gaps"] for r in a], weights=n, axis=0)*1000
                    opposed = np.average([r["opposite_old"] for r in a], weights=n)
                    check(labels[key], cohort+direction, f"{sum(n):,.0f}",
                          *(f"{x:+.2f}" for x in (sum(v[1:7]), v[7], v[8])),
                          f"{opposed:.2%}", f"{sum(r['new_only'] for r in a):,.0f}")
