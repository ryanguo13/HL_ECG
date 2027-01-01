"""Synthetic checks and public folded totals for the AH score decomposition."""

from itertools import permutations

import numpy as np
import pytest

from scripts.next_hl import ah_margins as audit
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("arm", ("AC", "AH", "AHsame", "AHrev", "AHjump", "AHq", "AHr", "AHoff"))
def test_original_units_and_deletion_offsets(arm):
    rng = np.random.default_rng(17)
    t, f, z, h, x = (rng.normal(size=(8, n)) for n in (1895, 408, 408, 639, 336))
    keep = {"AC": slice(0), "AHoff": slice(0), "AHq": slice(192), "AHr": slice(192, None)}.get(arm, slice(None))
    a = x[:, keep]
    w = rng.normal(size=(4310+a.shape[1], 2))
    w[2711:3671] = 0
    p = audit._parts(t, f, z, h, a, arm, w)
    direct = np.column_stack((t, f, z, np.zeros((8, 960)), a, h)) @ w
    np.testing.assert_allclose(p.sum(2), direct, rtol=0, atol=2e-12)
    np.testing.assert_allclose(p[:, :, 3], h[:, :351] @ w[-639:-288])
    np.testing.assert_allclose(p[:, :, 4], h[:, 351:495] @ w[-288:-144])
    np.testing.assert_allclose(p[:, :, 5], h[:, 495:] @ w[-144:])
    slopes = np.zeros((336, 2))
    slopes[keep] = w[3671:-639]
    np.testing.assert_allclose(p[:, :, 6], x[:, :192] @ slopes[:192])
    np.testing.assert_allclose(p[:, :, 7], x[:, 192:] @ slopes[192:])
    w[2711, 0] = 1
    with pytest.raises(ValueError, match="MI-only"):
        audit._parts(t, f, z, h, a, arm, w)


def test_crossed_code_and_slope_terms_are_centered_on_training_rows():
    rng = np.random.default_rng(22)
    x, y = rng.normal(size=(2, 15, 336))
    u, v = rng.normal(size=(2, 336, 2))
    ids = np.array([0, 1, 2, 5, 6])
    valid = ~np.isin(np.arange(15), ids)
    cross = audit._cross(x, y, u, v, ids, valid)
    for j, cols in enumerate((slice(192), slice(192, None))):
        a, b = (z[valid, cols]-z[ids, cols].mean(0) for z in (x, y))
        np.testing.assert_allclose(cross[:, :, j, 0], (a-b) @ u[cols])
        np.testing.assert_allclose(cross[:, :, j, 1], (a-b) @ v[cols])
        slope = (a+b) @ (u[cols]-v[cols])/2
        np.testing.assert_allclose(cross[:, :, j].mean(-1)+slope, a @ u[cols]-b @ v[cols])


def _hits(y, s):
    return ((np.sign(s[y, None]-s[~y])+1)/2).sum()


def test_ties_and_fixed_input_swaps_are_distinct_from_fitted_deletions():
    y = np.array([True, False, False, False])
    raw = dict(AC=np.array([0., 1., -1., 0.]), AH=np.array([0., -1., 1., -1.]),
               AHq=np.array([0., 0., 0., -1.]), AHr=np.array([0., -1., -1., 0.]))
    raw.update(AHoff=raw["AC"], AHsame=raw["AHr"], AHrev=raw["AC"], AHjump=raw["AHq"])
    x = np.zeros((4, 8))
    x[:, 6] = [0, -2, 0, -1]
    x[:, 7] = [0, -1, 3, 0]
    parts = {k: np.column_stack((s, np.zeros((4, 7)))) for k, s in raw.items()}
    x[:, 0] = raw["AH"]-x.sum(1)
    parts["AH"] = x
    crossed = {k: np.stack((x[:, 6:], -3*x[:, 6:]), axis=-1) for k in audit.CONTROLS}
    panel = audit._panel(y, raw, parts, crossed)
    assert panel["flips"]["AHrev"]["repair"]["n"] == 1.5
    assert panel["flips"]["AHrev"]["new"]["n"] == 1
    for k, item in panel["deletion"].items():
        fixed = raw["AH"]-{"AHr": x[:, 6], "AHq": x[:, 7], "AHoff": x[:, 6:].sum(1)}[k]
        assert item["fixed"] == _hits(y, raw["AH"])-_hits(y, fixed)
        assert item["refit"] == _hits(y, raw["AH"])-_hits(y, raw[k])
    assert panel["deletion"]["AHr"]["fixed"] != panel["deletion"]["AHr"]["refit"]
    for ref in audit.CONTROLS:
        row = panel["vs"][ref]
        changes = np.column_stack((x[:, 0]-raw[ref], -x[:, 6:], 2*x[:, 6:]))
        expected = np.zeros(5)
        for order in permutations(range(5)):
            s = raw[ref].copy()
            for j in order:
                old = _hits(y, s)
                s += changes[:, j]
                expected[j] += (_hits(y, s)-old)/120
        np.testing.assert_allclose(row["split"], expected, rtol=0, atol=1e-8)
        for j, v in enumerate((x[:, 6], x[:, 7], x[:, 6:].sum(1))):
            assert row["fixed_input"][j] == [_hits(y, raw["AH"])-_hits(y, raw["AH"]-v),
                                               _hits(y, raw[ref]-3*v)-_hits(y, raw[ref])]


def test_public_replay_and_actual_pair_intersections():
    data, public = _read("ah_margins"), _read("lag_cases")
    assert data["split"] == "fit" and data["grid"] == [10, 10]
    assert data["terms"] == list(audit.TERMS) and tuple(data["groups"]) == audit.GROUPS
    assert [c["outer"] for c in data["checks"]] == list(range(5))
    assert sum(c["n"] for c in data["checks"]) == data["n"] == 17072
    assert sum(c["missing_ac"] for c in data["checks"]) == 26
    assert sum(c["missing_i"] for c in data["checks"]) == 18
    assert all(max(c["errors"].values()) < audit.ATOL for c in data["checks"])
    for group, rows in data["groups"].items():
        assert len(rows) == 5
        for i, row in enumerate(rows):
            assert row["pairs"] == row["positive"]*row["negative"] > 0
            for ref, v in row["vs"].items():
                assert len(v["contributions"]) == 8
                assert sum(v["contributions"]) == pytest.approx(v["net"], abs=1e-7)
                if ref in audit.CONTROLS:
                    assert len(v["split"]) == 5
                    assert sum(v["split"]) == pytest.approx(v["net"], abs=1e-7)
                    assert np.shape(v["fixed_input"]) == (3, 2)
                    cells = row["flips"][ref]
                    assert cells["repair"]["n"]-cells["new"]["n"] == v["net"]
                    for cell in cells.values():
                        if cell["n"]:
                            gap = cell["gap"]
                            assert len(gap) == 12 and sum(gap[:9]) == pytest.approx(gap[9], abs=1e-9)
                            assert 0 <= cell["opposite"] <= cell["n"] and 0 <= cell["qr_only"] <= cell["n"]
                            assert 0 <= cell["cancel"] <= 1
            for ref, d in row["deletion"].items():
                assert d["refit"] == row["vs"][ref]["net"]
                for version in ("fixed", "refit"):
                    assert d[version] == sum(w[0]-w[1] for w in (d["both"], d[version+"_only"]))
            if group not in public["groups"]:
                source = public["hyp_no_sttc_by_positive"][group[-2:]]["folds"][i]
                for k in ("positive", "negative", "pairs"):
                    assert row[k] == source[k]
                for ref in ("AC", "AHsame"):
                    assert row["vs"][ref]["net"] == source["vs"][ref]["net"]
                continue
            hist = public["groups"][group]["patterns"][i]["rank2"]
            mass = np.array(list(hist.values()))/2
            bits = {k: np.array([int(b[j]) for b in hist]) for j, k in enumerate(public["models"])}
            assert row["pairs"] == mass.sum()
            for ref, v in row["vs"].items():
                assert mass @ (bits[ref]-bits["AH"]) == v["net"]
                for j, key in enumerate(("repair", "new")):
                    n = mass[(bits["AH"] == j) & (bits[ref] != j)].sum()
                    if ref in audit.CONTROLS:
                        assert row["flips"][ref][key]["n"] == n
                    elif ref in audit.DELETED:
                        d = row["deletion"][ref]
                        assert d["both"][j]+d["refit_only"][j] == n


def test_positive_strata_sum_to_the_same_whole_pairs():
    groups = _read("ah_margins")["groups"]
    for i, whole in enumerate(groups["HYP_no_STTC"]):
        cells = [groups["HYP_no_STTC_"+key][i] for key in audit.cases.STRATA]
        assert sum(c["positive"] for c in cells) == whole["positive"]
        assert all(c["negative"] == whole["negative"] for c in cells)
        for ref in whole["vs"]:
            assert sum(c["vs"][ref]["net"] for c in cells) == whole["vs"][ref]["net"]
            v = np.sum([c["vs"][ref]["contributions"] for c in cells], axis=0)
            np.testing.assert_allclose(v, whole["vs"][ref]["contributions"], rtol=0, atol=1e-7)
        for ref in audit.CONTROLS:
            for direction in ("repair", "new"):
                assert sum(c["flips"][ref][direction]["n"] for c in cells) == whole["flips"][ref][direction]["n"]


def report_rows(data):
    groups = data["groups"]
    labels = ("STTC", "伴 MI 的 STTC", "HYP", "伴 CD 的 HYP", "无 STTC 的 HYP", "00", "01", "10", "11")

    def line(*columns):
        return "| " + " | ".join(columns).replace("-", "−") + " |"

    for group, label in zip(audit.GROUPS, labels, strict=True):
        rows = groups[group]
        values = [sum(r["deletion"][ref][k] for r in rows) for k in ("fixed", "refit") for ref in audit.DELETED]
        yield "deletion", line(label, *(f"{v:+,.0f}" for v in values))
        if label not in ("伴 MI 的 STTC", "无 STTC 的 HYP", "01", "11"):
            continue
        for ref in audit.CONTROLS:
            net = sum(r["vs"][ref]["net"] for r in rows)
            v = np.mean([np.array(r["vs"][ref]["contributions"])*1e6/r["pairs"] for r in rows], axis=0)
            yield "effects", line(label, ref, f"{net:+,.0f}", *(f"{x:+,.1f}" for x in (*v, v.sum())))
            fixed = np.sum([r["vs"][ref]["fixed_input"] for r in rows], axis=0)
            split = np.sum([r["vs"][ref]["split"] for r in rows], axis=0)
            yield "cross", line(label, ref, *(f"{v:+,.0f} / {w:+,.0f}" for v, w in fixed),
                                *(f"{s:+,.1f}" for s in split))
        for key, direction in (("repair", "修复"), ("new", "新错")):
            cells = [r["flips"]["AHrev"][key] for r in rows if r["flips"]["AHrev"][key]["n"]]
            n = sum(c["n"] for c in cells)
            g = np.average([c["gap"] for c in cells], weights=[c["n"] for c in cells], axis=0)*1000
            opposite = sum(c["opposite"] for c in cells)/n
            only = sum(c["qr_only"] for c in cells)
            yield "flips", line(label, direction, f"{n:,.0f}",
                                *(f"{x:+.2f}" for x in (g[0], g[1:7].sum(), *g[7:])), f"{opposite:.1%}", f"{only:,.0f}")
        if label in ("01", "11"):
            for ref, removed in zip(audit.DELETED, ("Q", "R", "Q 和 R"), strict=True):
                v = np.sum([[r["deletion"][ref][k] for k in ("both", "fixed_only", "refit_only")] for r in rows], axis=0)
                yield "overlap", line(label, removed, *(f"{a:,.0f} / {b:,.0f}" for a, b in v))


def test_report_matches_public_fold_aggregates():
    lines = (PUBLIC / "ah_margins.md").read_text(encoding="utf-8").splitlines()
    for _, line in report_rows(_read("ah_margins")):
        assert line in lines
