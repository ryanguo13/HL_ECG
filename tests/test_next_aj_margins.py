"""Independent numerical and public-only checks for the AJ margin audit."""

import numpy as np
import pytest

from scripts.next_hl import aj_margins as audit, aj_margins_projection as proj
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


def _synthetic():
    rng = np.random.default_rng(123)
    w = rng.normal(size=(7, 336))*.01
    w[-1] = 0
    blocks = {"AJsame": w, "AJoff": w[:, :0]}
    for name in proj.LEVELS:
        levels = np.column_stack([np.tile(rng.normal(size=(7, 12))*.01, (1, n)) for n in (16, 12)])
        levels[-1] = 0
        blocks[name] = w+levels
    blocks.update(AJq=blocks["AJ"][:, :192], AJr=blocks["AJ"][:, 192:])
    return blocks, np.arange(7) != 6


def test_packing_preserves_scores_and_cross_term_for_every_layout():
    blocks, mask = _synthetic()
    packed, checks = proj.pack(blocks, mask)
    assert packed.shape == (7, 408)
    assert checks["AJ_Q"]["w_dc_energy"] > 0
    for name, values in blocks.items():
        w = np.zeros((4310+values.shape[1], 2))
        w[3671:-639] = np.random.default_rng(591).normal(size=(values.shape[1], 2))
        _, slopes = proj._slopes(name, w)
        split = proj.contributions(packed, slopes, name)
        np.testing.assert_allclose(split.sum(2), values @ w[3671:-639], atol=1e-14)
        if name == "AJr":
            assert not split[:, :, :2].any()
        if name == "AJsame":
            assert not split[:, :, 1::2].any()
    for k, sl in zip(("Q", "R"), proj.SIDES, strict=True):
        row = checks["AJ_"+k]
        assert row["w_energy"]+row["level_energy"]+row["cross"] == pytest.approx(
            np.sum(blocks["AJ"][:, sl]**2))


def test_rejects_time_varying_offset_and_nonzero_fallback():
    blocks, mask = _synthetic()
    blocks["AJflat"][2, 31] += .002
    with pytest.raises(ValueError, match="constant offset"):
        proj.pack(blocks, mask)
    blocks["AJ"][-1, 0] = .01
    with pytest.raises(ValueError, match="support"):
        proj.pack(blocks, mask)


def test_ridge_substitution_and_training_isolation():
    rng = np.random.default_rng(345)
    x, v, y = [rng.normal(size=(23, d)) for d in (8, 3, 2)]
    train = np.arange(17)
    for z in (x, v, y):
        z -= z[train].mean(0)
    b, pred, _, err = proj._project(x, v, train)
    assert err < 1e-10

    def solve(a):
        return np.linalg.solve(a.T @ a + 100*np.eye(a.shape[1]), a.T @ y[train])

    w = solve(np.column_stack((x[train], v[train])))
    off = solve(x[train])
    np.testing.assert_allclose(off-w[:8], b @ w[8:], atol=1e-14)
    np.testing.assert_allclose(x @ off + (v-pred) @ w[8:], np.column_stack((x, v)) @ w, atol=1e-14)
    x[17:] *= 1e5
    v[17:] *= 1e6
    np.testing.assert_array_equal(proj._project(x, v, train)[0], b)


def test_half_pairs_and_old_cancellation():
    truth = np.array([True, False, False, False])
    start, stop = np.array([0., 0., 1., -1.]), np.array([1., 0., 1., 1.])
    delta = np.zeros((len(start), 10))
    delta[:, 0], delta[:, 7] = start-stop, 2*(stop-start)
    take = delta[:, 6:]/2
    flips = audit._flips(truth, start, stop, delta, take)
    assert flips["repair"]["n"] == flips["repair"]["opposite"] == 1
    assert flips["new"]["n"] == flips["new"]["opposite"] == .5
    with pytest.raises(AssertionError):
        audit._flips(truth, start, stop, delta, 2*take)


def test_published_partitions_and_reconstruction():
    data = _read("aj_margins")
    assert data["split"] == "fit" and data["n"] == 17072 and data["grid"] == [10, 10]
    assert data["old"] == list(proj.OLD) and data["new"] == list(proj.NEW)
    assert [r["held"] for r in data["partitions"]] == [[i] for i in range(5)]
    assert sum(r["n_held"] for r in data["partitions"]) == data["n"]
    for r in data["checks"].values():
        assert max(r["constant_error"], r["energy_error"]) < audit.ATOL
        assert abs(r["cross"]) <= r["absolute_cross"]
        assert 0 < r["w_dc_energy"] < r["w_energy"]
    for row in data["partitions"]:
        assert row["n_train"] + row["n_held"] == data["n"]
        assert row["normal"] < 1e-7 and max(row["errors"].values()) < audit.ATOL
        for target in row["geometry"].values():
            assert 0 <= target["shared"] <= 1
            assert sum(target["old"]) == pytest.approx(target["shared"], abs=1e-11)
            assert target["shared"]+target["penalty"] == pytest.approx(target["train_gain"], abs=1e-10)
        for arm in row["scores"].values():
            for t in arm.values():
                assert len(t["shared"]) == 2 and all(0 <= s <= 1 for s in t["shared"])


def test_published_pairs_and_allocations():
    groups, public = _read("aj_margins")["groups"], _read("steady_cases")
    assert tuple(groups) == audit.GROUPS
    for group, rows in groups.items():
        assert len(rows) == 5
        for i, row in enumerate(rows):
            assert row["pairs"] == row["positive"]*row["negative"] > 0
            for ref, v in row["vs"].items():
                for key in ("contributions", "direct"):
                    assert sum(v[key]) == pytest.approx(v["net"], abs=1e-7)
                assert v["net"] == v["flips"]["repair"]["n"]-v["flips"]["new"]["n"]
                for cell in v["flips"].values():
                    assert 0 <= cell["opposite"] <= cell["n"]
                    z = cell["sums"]
                    assert len(z) == 16 and sum(z[:11]) == pytest.approx(z[11], abs=1e-10)
                    assert sum(z[1:7]) == pytest.approx(-sum(z[12:]), abs=1e-10)
            for d in row["deletion"].values():
                for key in ("fixed", "refit"):
                    assert d[key] == sum(a-b for a, b in (d["both"], d[key+"_only"]))
            if group not in public["groups"]:
                r = public["hyp_no_sttc_by_positive"][group[-2:]]["folds"][i]
                assert (r["positive"], r["negative"]) == (row["positive"], row["negative"])
                for ref in ("AC", "AJsame"):
                    assert r["vs"][ref]["net"] == row["vs"][ref]["net"]
                continue
            h = public["groups"][group]["patterns"][i]["rank2"]
            bits = {k: np.array([int(b[j]) for b in h]) for j, k in enumerate(public["models"])}
            mass = np.array(list(h.values()))/2
            assert mass.sum() == row["pairs"]
            for ref, v in row["vs"].items():
                assert mass @ (bits[ref]-bits["AJ"]) == v["net"]
            for ref, d in row["deletion"].items():
                assert mass @ (bits[ref]-bits["AJ"]) == d["refit"]


def test_report_tables():
    report = _read("aj_margins")
    lines = (PUBLIC / "aj_margins.md").read_text(encoding="utf-8").splitlines()

    def check(*values):
        assert "| " + " | ".join(values).replace("-", "−") + " |" in lines

    for label, key in zip(("STTC", "伴 MI 的 STTC", "HYP", "伴 CD 的 HYP", "无 STTC 的 HYP",
                           "00", "01", "10", "11"), audit.GROUPS, strict=True):
        rows = report["groups"][key]
        vs = [r["vs"]["AJsame"] for r in rows]
        net = sum(r["net"] for r in vs)
        eff = np.mean([np.array(v["contributions"])*1e6/r["pairs"]
                       for r, v in zip(rows, vs, strict=True)], axis=0)
        check(label, f"{net:+,.0f}", *(f"{x:+.1f}" for x in (*eff, eff.sum())))
        fixed = np.sum([v["fixed_input"][-1] for v in vs], axis=0)
        deleted = [sum(r["deletion"][name][k] for r in rows)
                   for k in ("fixed", "refit") for name in audit.DELETED]
        check(label, *(f"{x:+,.0f}" for x in (*fixed, net, *deleted)))
    for side in ("Q", "R"):
        for arm in ("W", *proj.LEVELS):
            rows = [r["geometry"][arm+"_"+side] for r in report["partitions"]]
            s = np.array([r["shared"] for r in rows])*100
            check(arm+" "+side, f"{s.mean():.2f}（{s.min():.2f}–{s.max():.2f}）",
                  f"{np.mean([r['held_gain'] for r in rows])*100:.2f}",
                  *(f"{x*100:.2f}" for x in np.mean([r["old"] for r in rows], axis=0)))
