"""Synthetic identities and independent public-only checks of the AK margin audit."""

import numpy as np
import pytest

from policies.candidates.next_ak.features import _ak_pool, _ak_scatter, _ak_shift
from scripts.next_hl import ak_margins as audit, ak_margins_geometry as geom
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("k", [1, 4, 5, 10])
def test_scatter_and_length_recovery_against_direct_coordinate_solve(k):
    x = np.random.default_rng(76).normal(size=(k, 12))
    x[-1] *= 7
    h = np.median(x, axis=0)
    d = np.sqrt(2*(h @ h+1/144))
    l = _ak_scatter(x-h)
    stats = np.zeros((3, 11))
    codes = _ak_pool(x, geom.ADJUSTED, stats)
    for j, name in enumerate(geom.ADJUSTED):
        matrix = l.T @ l
        if name == "AKshift":
            matrix = _ak_shift(l).T @ _ak_shift(l)
        elif name == "AKdiag":
            matrix = np.diag(matrix.diagonal())
        a = h if k < 5 else np.linalg.solve(np.eye(12)+matrix/(np.trace(matrix)+1/144), h)
        steps, row = geom.split(codes["AKsame"][None], codes[name][None], stats[j:j+1])
        s, t, r, u = steps[0]
        np.testing.assert_allclose(s+t, (a-h)/d, atol=2e-15)
        np.testing.assert_allclose(r+u, codes[name]-a/d, atol=2e-15)
        for v in (s, r):
            np.testing.assert_allclose(v, (v @ h)/(h @ h)*h, atol=2e-15)
        assert max(abs(t @ h), abs(u @ h), row["error"]) < 2e-14
        if k < 5:
            assert not steps.any()


def test_zero_center_short_fallback_and_corrupted_energy():
    zero = np.zeros((1, 6))
    stats = np.zeros((1, 11))
    assert not geom.split(zero, zero, stats)[0].any()
    with pytest.raises(ValueError, match="fallback"):
        geom.split(zero, zero+1, stats)
    stats[0, 6] = 1e-3
    with pytest.raises(ValueError, match="energy"):
        geom.split(zero, zero, stats)


def test_observed_projection_uses_train_only_and_rejects_wrong_sign():
    rng = np.random.default_rng(556)
    train, valid = np.arange(12), np.arange(12, 17)
    x, g = (audit._center(rng.normal(size=(17, d)), train) for d in (3, 2))
    beta = -np.linalg.solve(x[train].T @ x[train]+audit.PENALTY*np.eye(3), x[train].T @ g[train])
    old = x[:, None, :]*beta.T
    a = audit._sharing(old, g[..., None], train, valid, x, beta)
    x[valid] *= 2
    b = audit._sharing(x[:, None, :]*beta.T, g[..., None], train, valid, x, beta)
    assert a["shared"] == b["shared"] and a["residual_rms"] != b["residual_rms"]
    with pytest.raises(ValueError, match="substitution"):
        audit._sharing(old, g[..., None], train, valid, x, -beta)


def test_ties_and_fixed_deletion_against_changed_head():
    truth = np.array([True, False, False, False])
    start = np.array([0., 0., 1., -1.])
    end = np.array([1., 0., 1., 1.])
    old, common, steps = np.zeros((4, 6)), np.zeros((4, 2)), np.zeros((4, 2, 4))
    old[:, 0] = start-end
    steps[:, 0, 0] = 2*(end-start)
    flips = audit._flips(truth, start, end, old, common, steps, common)
    assert flips["repair"]["n"] == flips["repair"]["opposite"] == 1
    assert flips["new"]["n"] == flips["new"]["opposite"] == .5
    full = np.column_stack((old, end-start, np.zeros(4)))
    raw = dict(AK=end, AKr=end, AKq=start, AKoff=start)
    rows = audit._deletions(truth, raw, full)
    assert rows["AKr"]["fixed"] == rows["AKq"]["refit"] == .5
    assert rows["AKr"]["refit"] == rows["AKq"]["fixed"] == 0
    assert rows["AKoff"]["both"] == [1, .5]


def test_public_geometry_and_held_checks():
    data, prior = _read("ak_margins"), _read("scatter_verify")
    assert data["split"] == "fit" and data["grid"] == [10, 10] and data["n"] == 17072
    assert data["steps"] == list(geom.STEPS) and data["terms"] == list(audit.TERMS)
    for name in geom.ADJUSTED:
        for side in ("Q", "R"):
            row = data["geometry"][name][side]
            for key, field in (("h2", "center2"), ("a2", "adjusted2"), ("scaled_h2", "target"),
                               ("delta_ss", "delta2")):
                assert row[key] == pytest.approx(sum(r["energy"][name][side][field] for r in prior["folds"]),
                                                 rel=1e-11)
            assert row["error"] < audit.ATOL
            assert row["delta_ss"] == pytest.approx(row["along_ss"]+row["across_ss"], rel=1e-11)
            for j, field in enumerate(("along_ss", "across_ss")):
                assert row[field] == pytest.approx(sum(row["step_ss"][j::2])+row["cross"][j], abs=1e-10)
    assert [r["outer"] for r in data["partitions"]] == list(range(5))
    for key, n in (("held", 17072), ("missing_ac", 26), ("missing_i", 18)):
        assert sum(r[key] for r in data["partitions"]) == n
    for fold in data["partitions"]:
        assert fold["held"]+fold["train"] == data["n"] and max(fold["errors"].values()) < audit.ATOL
        for row in fold["sharing"].values():
            assert row["normal"] < 1e-7 and row["energy_error"] < audit.ATOL
            assert all(0 < x < 1 for x in row["shared"])
            np.testing.assert_allclose(np.sum(row["by_old"], axis=1), row["shared"], atol=1e-12)


def test_public_pairs_from_both_arms():
    data, public, previous = _read("ak_margins"), _read("scatter_cases"), _read("aj_margins")
    assert data["flip_terms"] == list(audit.FLIP_TERMS)
    assert tuple(data["groups"]) == audit.GROUPS
    for group, rows in data["groups"].items():
        assert len(rows) == 5
        for i, row in enumerate(rows):
            assert row["pairs"] == row["positive"]*row["negative"] > 0
            vs = row["vs"]
            assert vs["AJ"]["net"] == (vs["AKsame"]["net"]
                                        -previous["groups"][group][i]["vs"]["AJsame"]["net"])
            for change in vs.values():
                for key in ("contributions", "operations", "directions", "via_same"):
                    if key in change:
                        assert sum(change[key]) == pytest.approx(change["net"], abs=1e-7)
                if "flips" in change:
                    fixed, new = change["flips"].values()
                    assert change["net"] == fixed["n"]-new["n"]
                    for cell in (fixed, new):
                        assert 0 <= cell["opposite"] <= cell["n"]
                        v = cell["sums"]
                        assert len(v) == len(audit.FLIP_TERMS)
                        assert sum(v[:-1]) == pytest.approx(v[-1], abs=1e-10)
                        a, b, total = cell["absolute"]
                        assert total <= a+b+1e-10
            for d in row["deletion"].values():
                for key in ("fixed", "refit"):
                    assert d[key] == sum(a-b for a, b in (d["both"], d[key+"_only"]))
            if group not in public["groups"]:
                cell = public["hyp_no_sttc_by_positive"][group[-2:]]["folds"][i]
                for key in ("positive", "negative", "pairs"):
                    assert row[key] == cell[key]
                for name in ("AC", "AKsame"):
                    assert vs[name]["net"] == cell["vs"][name]["net"]
                continue
            hist = public["groups"][group]["patterns"][i]["rank2"]
            bits = {k: np.array([int(b[j]) for b in hist]) for j, k in enumerate(public["models"])}
            mass = np.array(list(hist.values()))/2
            assert mass.sum() == row["pairs"]
            for name in ("AKsame", "AKshift", "AKdiag", "AC", *audit.DELETED):
                net = row["deletion"][name]["refit"] if name in audit.DELETED else vs[name]["net"]
                assert net == mass @ (bits[name]-bits["AK"])


def test_report_tables():
    data = _read("ak_margins")
    lines = (PUBLIC / "ak_margins.md").read_text(encoding="utf-8").splitlines()

    def check(*values):
        assert "| " + " | ".join(values).replace("-", "−") + " |" in lines

    for arm, sides in data["geometry"].items():
        for side, r in sides.items():
            check(arm+" "+side, *(f"{x:.5f}" for x in (*r["step_ss"], r["along_ss"], r["across_ss"],
                                                       r["delta_ss"])), f'{100*r["across_ss"]/r["delta_ss"]:.2f}%')
    labels = ("STTC", "伴 MI 的 STTC", "HYP", "伴 CD 的 HYP", "无 STTC 的 HYP", "00", "01", "10", "11")
    for group, label in zip(audit.GROUPS, labels, strict=True):
        rows = data["groups"][group]
        swaps = []
        for name in ("AKsame", "AJ"):
            changes = [row["vs"][name] for row in rows]
            swaps.extend(np.sum([r["fixed_input"][-1] for r in changes], axis=0))
            swaps.append(sum(r["net"] for r in changes))
        deletion = [sum(r["deletion"][k][mode] for r in rows)
                    for mode in ("fixed", "refit") for k in audit.DELETED]
        for values in (swaps, deletion):
            check(label, *(f"{v:+,.0f}" for v in values))
        vals = np.mean([np.array(r["vs"]["AKsame"]["operations"])*1e6/r["pairs"] for r in rows], axis=0)
        check(label, *(f"{v:+.1f}" for v in (*vals, vals.sum())))
    for ref in ("AKsame", "AJ"):
        rows = [r["sharing"][ref] for r in data["partitions"]]
        for j, label in enumerate(("STTC", "HYP")):
            shares = [np.mean([r["shared"][j] for r in rows]), *np.mean([r["by_old"][j] for r in rows], 0)]
            check(ref, label, *(f"{100*v:.2f}" for v in shares),
                  *(f"{np.mean([r[k][j] for r in rows]):.7f}" for k in ("rms", "residual_rms")))
