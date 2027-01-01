"""Synthetic beat and score checks, plus a reconstruction from public pair histograms."""

import numpy as np
import pytest

from scripts.next_hl import ai_margins as audit, ai_margins_wave as wave
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 10])
def test_median_donors_ignore_input_order_and_share_ties(n):
    x = np.random.default_rng(n).integers(0, 3, size=(n, 10, 12))
    a = wave._donors(x)
    np.testing.assert_allclose(a.sum(0), 1)
    np.testing.assert_allclose((a*x).sum(0), np.median(x, axis=0))
    np.testing.assert_array_equal(wave._donors(x[::-1]), a[::-1])
    np.testing.assert_allclose(wave._donors(x*0), 1/n)


@pytest.mark.parametrize("n", [12, 16])
def test_step_gain_and_median_against_pairwise_inner_products(n):
    rng = np.random.default_rng(122)
    x = rng.normal(size=(6, n, 12))/5
    y = rng.normal(size=(6, 28-n, 12))/5
    c = (y-y.mean(1, keepdims=True))/np.sqrt(y.shape[1])
    w = (c @ x.swapaxes(1, 2)) @ x/n
    edge = (np.eye(n, k=1)+np.eye(n, k=-1))/2
    edge[0, 0] = edge[-1, -1] = .5
    v = (c @ x.swapaxes(1, 2)) @ edge @ x/n
    nw, nv = (np.linalg.norm(a, axis=(1, 2)) for a in (w, v))
    g = nw/np.maximum(nv, nw/12)
    z = v*g[:, None, None]
    m = np.median(np.stack((w, z)), axis=1).reshape(2, -1)
    s = 1/np.sqrt(2*(np.sum(m*m, axis=1)+1/144))
    stored = m*s[:, None]
    diag = np.zeros(11)
    diag[[0, 1, 3, 5, 9]] = len(x), np.sum(nv < nw/12), nw @ nw, np.sum(z*z), g.max()
    parts, err, changed = wave._block(y, x, stored, diag)
    assert max(err) < 1e-12 and changed > 0
    np.testing.assert_allclose(parts.sum(0), stored[1]-stored[0], atol=1e-14)
    idx = np.argsort(w, axis=0)[2:4]
    for k, a in enumerate((v-w, z-v)):
        expected = np.take_along_axis(a, idx, axis=0).mean(0)*s[0]
        np.testing.assert_allclose(parts[k], expected.ravel(), atol=1e-14)
    np.testing.assert_allclose(parts[3], (s[1]-s[0])*m[1], atol=1e-14)
    with pytest.raises(ValueError, match="mismatch"):
        wave._block(y, x, stored+.001, diag)


@pytest.mark.parametrize("name", ["AI", "AIr", "AIq", "AIoff", "AC"])
def test_block_layout_and_masked_coefficients(name):
    rng = np.random.default_rng(74)
    t, f, z, h, x = (rng.normal(size=(7, n)) for n in (1895, 408, 408, 639, 336))
    cols = audit.fit.solver.LAYOUT["AIoff" if name == "AC" else name]
    w = rng.normal(size=(4310+len(cols), 2))
    w[2711:3671] = 0
    p = audit._parts(t, f, z, h, x[:, cols], name, w)
    direct = np.column_stack((t, f, z, np.zeros((len(x), 960)), x[:, cols], h)) @ w
    np.testing.assert_allclose(p.sum(2), direct, rtol=0, atol=1e-12)
    slopes = np.zeros((336, 2))
    slopes[cols] = w[3671:-639]
    np.testing.assert_allclose(p[:, :, 6], x[:, :192] @ slopes[:192])
    np.testing.assert_allclose(p[:, :, 7], x[:, 192:] @ slopes[192:])
    for j, (lo, hi) in enumerate(((0, 351), (351, 495), (495, 639)), 3):
        np.testing.assert_allclose(p[:, :, j], h[:, lo:hi] @ w[-639:][lo:hi])
    w[2711, 0] = 1
    with pytest.raises(ValueError, match="MI-only"):
        audit._parts(t, f, z, h, x[:, cols], name, w)


def test_centered_stage_scores_both_heads():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(11, 4, 336))
    slopes = {k: rng.normal(size=(336, 2)) for k in audit.SYM}
    ids = np.array([0, 3, 7, 10])
    valid = ~np.isin(np.arange(len(x)), ids)
    a = audit._project(x, slopes, audit.SYM, ids, valid)
    np.testing.assert_allclose(a.sum(3), audit._project(x.sum(1), slopes, audit.SYM, ids, valid), atol=1e-12)
    for j, k in enumerate(audit.SYM):
        for h, cols in enumerate((slice(192), slice(192, None))):
            expected = (x[valid, :, cols]-x[ids, :, cols].mean(0)) @ slopes[k][cols]
            np.testing.assert_allclose(a[:, :, h, :, j], expected.transpose(0, 2, 1), atol=1e-12)


def test_half_pair_common_and_deletion_disagreements():
    y = np.array([True, False, False, False])
    a, b = np.array([0., 1., -1., 0.]), np.array([0., -1., 1., -1.])
    raw = dict(AC=a, AIsame=a, AIsym=b, AIshift=b, AI=b, AIq=a, AIr=b, AIoff=a)
    parts = {k: np.column_stack((v, np.zeros((4, 7)))) for k, v in raw.items()}
    steps = np.zeros((4, 2, 4, 2))
    steps[:, 0, 0] = (b-a)[:, None]
    r = audit._common(y, raw, parts, steps)
    assert (r["repair"]["n"], r["new"]["n"]) == (1.5, 1.)
    parts["AI"][:, 6] = b-a
    d = audit._deletions(y, raw, parts["AI"])
    assert d["AIr"]["fixed_only"] == [1.5, 1] and d["AIr"]["refit"] == 0
    assert d["AIq"]["refit_only"] == [1.5, 1] and d["AIq"]["fixed"] == 0
    assert d["AIoff"]["both"] == [1.5, 1]


def test_public_fold_counts_and_decompositions():
    report, public = _read("ai_margins"), _read("bend_cases")
    assert report["split"] == "fit" and report["grid"] == [10, 10]
    assert report["terms"] == list(audit.TERMS) and tuple(report["groups"]) == audit.GROUPS
    diag = report["waveform"]
    assert diag["steps"] == list(wave.STEPS) and diag["sides"] == list(wave.SIDES)
    assert sum(r["support"] for r in diag["folds"]) == 17054
    assert sum(r["beats"] for r in diag["folds"]) == 195714
    assert max(diag["max_error"].values()) < audit.ATOL
    checks = report["checks"]
    assert sum(r["n"] for r in checks) == report["n"] == 17072
    assert [sum(r[k] for r in checks) for k in ("missing_i", "missing_ac", "missing_both")] == [18, 26, 0]
    for i, r in enumerate(checks):
        assert r["outer"] == i and max(r["errors"].values()) < audit.ATOL
        assert np.shape(r["step_rms"]) == (2, 2, 4, 2)
        assert r["n"]-r["missing_i"] == diag["folds"][i]["support"]
    for group, rows in report["groups"].items():
        assert len(rows) == 5
        for i, row in enumerate(rows):
            assert row["positive"]*row["negative"] == row["pairs"] > 0
            for v in (*row["vs"].values(), row["sym"]):
                assert len(v["contributions"]) == 8
                assert sum(v["contributions"]) == pytest.approx(v["net"], abs=1e-7)
            z = row["sym"]
            assert sum(z["split"]) == pytest.approx(z["net"], abs=1e-7)
            assert z["path"][-1] == z["fixed_input"][-1]
            assert z["net"] == row["vs"]["AIsame"]["net"]-row["vs"]["AIsym"]["net"]
            for k, d in row["deletion"].items():
                assert d["refit"] == row["vs"][k]["net"]
                for method in ("fixed", "refit"):
                    assert d[method] == sum(v[0]-v[1] for v in (d["both"], d[method+"_only"]))
            for c in row["common"].values():
                assert 0 <= c["opposite"] <= c["n"]
                assert sum(c["sums"][:-1]) == pytest.approx(c["sums"][-1], abs=1e-10)
            if group not in public["groups"]:
                source = public["hyp_no_sttc_by_positive"][group[-2:]]["folds"][i]
                for k in ("positive", "negative", "pairs"):
                    assert row[k] == source[k]
                for k in ("AC", "AIsame"):
                    assert row["vs"][k]["net"] == source["vs"][k]["net"]
                continue
            hist = public["groups"][group]["patterns"][i]["rank2"]
            mass = np.array(list(hist.values()))/2
            bits = {k: np.array([int(b[j]) for b in hist]) for j, k in enumerate(public["models"])}
            assert row["pairs"] == mass.sum()
            for k, v in row["vs"].items():
                assert mass @ (bits[k]-bits["AI"]) == v["net"]
            flip = np.all([bits[k] != bits["AIsame"] for k in ("AI", "AIsym", "AIshift")], axis=0)
            for j, key in enumerate(("repair", "new")):
                assert mass[flip & (bits["AI"] == j)].sum() == row["common"][key]["n"]


def test_public_positive_strata_cover_same_pairs():
    groups = _read("ai_margins")["groups"]
    for i, whole in enumerate(groups["HYP_no_STTC"]):
        cells = [groups["HYP_no_STTC_"+key][i] for key in audit.cases.STRATA]
        assert sum(c["positive"] for c in cells) == whole["positive"]
        assert all(c["negative"] == whole["negative"] for c in cells)
        for ref in whole["vs"]:
            assert sum(c["vs"][ref]["net"] for c in cells) == whole["vs"][ref]["net"]
        np.testing.assert_array_equal(np.sum([c["sym"]["path"] for c in cells], axis=0), whole["sym"]["path"])
        for key in ("repair", "new"):
            np.testing.assert_allclose(np.sum([c["common"][key]["sums"] for c in cells], axis=0),
                                       whole["common"][key]["sums"], atol=1e-10)


def report_rows(data):
    labels = ("STTC", "伴 MI 的 STTC", "HYP", "伴 CD 的 HYP", "无 STTC 的 HYP", "00", "01", "10", "11")

    def line(*columns):
        return "| " + " | ".join(columns).replace("-", "−") + " |"

    def pair(q):
        return " / ".join(f"{x:+,.0f}" for x in q)

    for group, label in zip(audit.GROUPS, labels, strict=True):
        rows = data["groups"][group]
        d = [sum(r["deletion"][ref][k] for r in rows) for k in ("fixed", "refit") for ref in audit.DELETED]
        yield "deletion", line(label, *(f"{v:+,.0f}" for v in d))
        if group not in ("STTC_MI", "HYP_no_STTC", "HYP_no_STTC_01", "HYP_no_STTC_11"):
            continue
        for key in ("AIsame", "AIsym", "AC", "sym"):
            z = [r["sym"] if key == "sym" else r["vs"][key] for r in rows]
            net = sum(v["net"] for v in z)
            v = np.mean([np.array(a["contributions"])*1e6/r["pairs"] for a, r in zip(z, rows, strict=True)], axis=0)
            name = "AIsym−AIsame" if key == "sym" else "AI−"+key
            yield "effects", line(label, name, f"{net:+,.0f}", *(f"{x:+.1f}" for x in (*v, v.sum())))
            if key in audit.CONTROLS:
                swap = np.sum([a["fixed_input"] for a in z], axis=0)
                yield "swap", line(label, name, *map(pair, swap), f"{net:+,.0f}")
        path = np.sum([r["sym"]["path"] for r in rows], axis=0)
        split = np.sum([r["sym"]["split"] for r in rows], axis=0)
        net = sum(r["sym"]["net"] for r in rows)
        yield "path", line(label, *map(pair, path), f"{net:+,.0f}")
        yield "split", line(label, *(f"{v:+.1f}" for v in split), f"{net:+,.0f}")
        for k, kind in (("repair", "修复"), ("new", "新增")):
            cells = [r["common"][k] for r in rows]
            n = sum(c["n"] for c in cells)
            if not n:
                continue
            v = np.sum([c["sums"] for c in cells], axis=0)*1000/n
            opp = sum(c["opposite"] for c in cells)/n
            yield "common", line(label, kind, f"{n:,.0f}",
                                 *(f"{x:+.3f}" for x in (v[0], v[1:7].sum(), v[7:11].sum(), v[11:15].sum(),
                                                        v[15:17].sum(), v[-1])), f"{opp:.1%}")


def test_report_rows():
    lines = (PUBLIC / "ai_margins.md").read_text(encoding="utf-8").splitlines()
    for _, line in report_rows(_read("ai_margins")):
        assert line in lines
