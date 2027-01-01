"""Synthetic and public-only checks for the AG margin ledger."""

from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import ag_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("arm", ("AC", "AGoff", "AG", "AGq", "AGr", "AGturn", "AGiso", "AGrank"))
def test_layout_and_mean_scatter_restore_direct_scores(arm):
    rng = np.random.default_rng(103)
    t, f, z, h = (rng.normal(size=(7, width)) for width in (1895, 408, 408, 639))
    parts = {k: rng.normal(size=(7, 336)) for k in ("mean", "scatter", "residual", "pivot_mean")}
    x = parts["mean"] + parts["scatter"]
    if arm in audit.CONTROLS:
        x = rng.normal(size=x.shape)
    cols = {"AC": slice(0), "AGoff": slice(0), "AGq": slice(192), "AGr": slice(192, None)}.get(arm, slice(None))
    w = rng.normal(size=(4310+x[:, cols].shape[1], 2))
    w[2711:3671] = 0
    scores, other = audit._parts(t, f, z, h, x[:, cols], arm, w, parts)
    direct = np.column_stack((t, f, z, np.zeros((7, 960)), x[:, cols], h)) @ w
    np.testing.assert_allclose(scores.sum(2), direct, rtol=0, atol=2e-12)
    np.testing.assert_allclose(scores[:, :, 4], h[:, 351:495] @ w[-288:-144])
    full = np.zeros((336, 2))
    full[cols] = w[3671:-639]
    for i, where in enumerate((slice(192), slice(192, 336))):
        if arm in audit.CONTROLS:
            np.testing.assert_allclose(scores[:, :, 6+i], x[:, where] @ full[where])
        else:
            for j, key in enumerate(("mean", "scatter")):
                np.testing.assert_allclose(scores[:, :, 6+2*i+j], parts[key][:, where] @ full[where])
        if arm == "AG":
            for key, source in (("pivot", "pivot_mean"), ("residual", "residual")):
                np.testing.assert_allclose(other[key][:, :, i], parts[source][:, where] @ full[where])
        else:
            assert other == {}
    w[2711, 0] = .1
    with pytest.raises(ValueError, match="MI-only"):
        audit._parts(t, f, z, h, x[:, cols], arm, w, parts)


def _hits(y, s):
    return ((np.sign(s[y, None]-s[~y])+1)/2).sum()


def test_median_residual_assignment_and_order_average_with_ties():
    y = np.array([True, True, False, False])
    raw = np.array([-1., 1., 1., 0.])
    delta = np.arange(40).reshape(4, 10) % 5 - 2.
    delta[:, 1] = [0, 3, -2, 1]
    end = raw+delta.sum(1)
    aux = dict(residual=np.arange(8).reshape(4, 2), pivot=np.eye(4, 2))
    paths = dict(audit._allocations(delta, aux))
    np.testing.assert_array_equal(paths["pivot"][:, 1::2], aux["pivot"])
    np.testing.assert_array_equal(paths["scatter_first"][:, 1::2]-paths["mean_first"][:, 1::2], aux["residual"])
    for d in paths.values():
        np.testing.assert_array_equal(d[:, 1::2]+d[:, 2::2], delta[:, 6::2]+delta[:, 7::2])
        expected = np.zeros(5)
        for order in permutations(range(5)):
            s = raw.copy()
            for j in order:
                old = _hits(y, s)
                s += d[:, j]
                expected[j] += (_hits(y, s)-old)/120
        row = audit._effects(y, raw, end, d)
        np.testing.assert_allclose(row["contributions"], expected, rtol=0, atol=1e-8)
        assert row["net"] == _hits(y, end)-_hits(y, raw)


def test_shared_half_layers_for_codeletion_and_opposing_old_margins():
    y = np.array([True, False, False, False])
    raw = dict(AC=np.array([0., 1., -1., 0.]), AG=np.array([0., -1., 1., -1.]),
               AGq=np.array([0., 0., 0., -1.]), AGr=np.array([0., -1., -1., 0.]))
    raw["AGoff"] = raw["AC"]
    x = np.zeros((4, 10))
    x[:, 6] = [0, -2, 0, -1]
    x[:, 9] = [0, -1, 3, 0]
    x[:, 0] = raw["AG"]-raw["AC"]-x.sum(1)
    flips = audit._flips(y, raw, {"AC": np.zeros_like(x), "AG": x})
    assert {k: v["n"] for k, v in flips.items() if v["n"]} == {
        "q_only_repair": .5, "r_only_repair": .5, "both_repair": .5, "q_only_new": .5, "neither_new": .5}
    assert flips["r_only_repair"]["opposite"] == .5
    assert flips["r_only_repair"]["new_only"] == .5
    assert flips["r_only_repair"]["cancel"] == pytest.approx(.5)
    rows = audit._deletions(y, raw, x)
    for k, v in zip(("AGr", "AGq", "AGoff"), (x[:, 6], x[:, 9], x[:, 6]+x[:, 9]), strict=True):
        full = _hits(y, raw["AG"])
        assert rows[k]["fixed"] == full-_hits(y, raw["AG"]-v)
        assert rows[k]["refit"] == full-_hits(y, raw[k])
    assert rows["AGr"]["fixed"] != rows["AGr"]["refit"]


def test_public_totals_match_released_joint_rankings_and_all_replays():
    data, public = _read("ag_margins"), _read("transfer_cases")
    assert data["split"] == "fit" and data["grid"] == [10, 10]
    assert data["terms"] == list(audit.TERMS) and set(data["groups"]) == set(audit.GROUPS)
    assert [c["outer"] for c in data["checks"]] == list(range(5))
    assert sum(c["n"] for c in data["checks"]) == data["n"] == 17072
    assert sum(c["missing_ac"] for c in data["checks"]) == 26
    assert sum(c["missing_i"] for c in data["checks"]) == 18
    assert data["max_code_error"] < audit.ATOL
    assert all(max(c["errors"].values()) < audit.ATOL for c in data["checks"])
    for group, rows in data["groups"].items():
        assert len(rows) == 5
        for i, row in enumerate(rows):
            assert row["pairs"] == row["positive"]*row["negative"] > 0
            for ref, v in row["vs"].items():
                assert len(v["contributions"]) == (8 if ref in audit.CONTROLS else 10)
                assert sum(v["contributions"]) == pytest.approx(v["net"], abs=1e-7)
            assert set(row["sensitivity"]) == {"symmetric", "mean_first", "scatter_first", "pivot"}
            for v in row["sensitivity"].values():
                assert len(v) == 5 and sum(v) == pytest.approx(row["vs"]["AC"]["net"], abs=1e-7)
            if group not in public["groups"]:
                assert group in ("HYP_no_STTC_pos_MI_CD", "HYP_no_STTC_pos_noMI_CD")
                assert row["negative"] == data["groups"]["HYP_no_STTC"][i]["negative"]
                continue
            hist = public["groups"][group]["patterns"][i]["rank2"]
            mass = np.array(list(hist.values()))/2
            bits = {k: np.array([int(b[j]) for b in hist]) for j, k in enumerate(public["models"])}
            assert row["pairs"] == mass.sum()
            for ref, v in row["vs"].items():
                assert mass @ (bits[ref]-bits["AG"]) == v["net"]
            for ref, v in row["deletion"].items():
                assert v["refit"] == row["vs"][ref]["net"]
                for j in (0, 1):
                    mask = (bits["AG"] == j) & (bits[ref] != j)
                    assert mass[mask].sum() == v["both"][j]+v["refit_only"][j]
                assert v["fixed"] == sum(w[0]-w[1] for w in (v["both"], v["fixed_only"]))
            q, r = (bits[k] != bits["AC"] for k in ("AGq", "AGr"))
            for slot, agree in (("neither", ~q & ~r), ("q_only", q & ~r), ("r_only", ~q & r), ("both", q & r)):
                for j, label in enumerate(("repair", "new")):
                    mask = agree & (bits["AG"] == j) & (bits["AC"] != j)
                    cell = row["flips"][slot+"_"+label]
                    assert mass[mask].sum() == cell["n"]
                    if cell["n"]:
                        assert len(cell["gap"]) == 12
                        assert sum(cell["gap"][:-1]) == pytest.approx(cell["gap"][-1], abs=1e-9)
                        assert 0 <= cell["opposite"] <= cell["n"] and 0 <= cell["new_only"] <= cell["n"]
                        assert 0 <= cell["cancel"] <= 1
    assert sum(c["positive"] for c in data["groups"]["HYP_no_STTC_pos_MI_CD"]) == 100
    assert sum(c["positive"] for c in data["groups"]["HYP_no_STTC_pos_noMI_CD"]) == 235


def report_rows(data):
    labels = ("STTC", "伴 MI 的 STTC", "HYP", "伴 CD 的 HYP", "无 STTC 的 HYP", "阳性有 MI 和 CD", "阳性有 CD 无 MI")

    def line(*columns):
        return "| " + " | ".join(columns).replace("-", "−") + " |"

    for key, label in zip(audit.GROUPS, labels, strict=True):
        rows = data["groups"][key]
        fixed, refit = ([sum(r["deletion"][ref][kind] for r in rows) for ref in audit.DELETED]
                        for kind in ("fixed", "refit"))
        yield "deletion", line(label, *(f"{v:+,.0f}" for v in fixed+refit))
        vals = np.mean([np.array(r["vs"]["AC"]["contributions"])*1e6/r["pairs"] for r in rows], axis=0)
        yield "effect", line(label, *(f"{v:+,.1f}" for v in (vals[:6].sum(), *vals[6:], vals.sum())))
        if key in ("HYP_no_STTC", "STTC_MI"):
            for ref in ("AGiso", "AGrank"):
                hits = np.sum([r["vs"][ref]["fixed_input"]+[r["vs"][ref]["net"]] for r in rows], axis=0)
                yield "control", line(label, ref, *(f"{x:+,.0f}" for x in hits))
            for ref, removed in zip(audit.DELETED, ("Q", "R", "Q 和 R"), strict=True):
                counts = np.sum([r["deletion"][ref]["both"]+r["deletion"][ref]["fixed_only"]
                                 +r["deletion"][ref]["refit_only"] for r in rows], axis=0)
                yield "overlap", line(label, removed, *(f"{x:,.0f} / {y:,.0f}" for x, y in counts.reshape(3, 2)))
        if key.startswith("HYP_no_STTC_pos_"):
            for name, status in (("neither_repair", "修复"), ("neither_new", "新错")):
                cells = [r["flips"][name] for r in rows if r["flips"][name]["n"]]
                weights = [c["n"] for c in cells]
                v = np.average([c["gap"] for c in cells], weights=weights, axis=0)*1000
                opp = sum(c["opposite"] for c in cells)/sum(weights)
                yield "flip", line(label, status, f"{sum(weights):,.0f}",
                                   *(f"{x:+.2f}" for x in (v[0], v[1:7].sum(), *v[7:])), f"{opp:.1%}")
        if key == "HYP_no_STTC":
            for i, row in enumerate(rows):
                a = row["vs"]["AC"]["contributions"]
                yield "fold", line(str(i), *(f"{v:+,.1f}" for v in (sum(a[:6]), *a[6:])),
                                   f"{row['vs']['AC']['net']:+.0f}")


def test_report_reproduces_each_table_from_public_aggregates():
    lines = (PUBLIC / "ag_margins.md").read_text(encoding="utf-8").splitlines()
    for _, line in report_rows(_read("ag_margins")):
        assert line in lines
