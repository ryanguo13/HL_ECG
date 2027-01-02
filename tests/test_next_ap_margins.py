"""Synthetic counterfactuals and public-only checks for the AP margin audit."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl import ap_margins as m


def _example():
    n = 15
    u = np.arange(n*336, dtype=float).reshape(n, 336)/200
    a, b = np.sin(u), np.cos(u)
    b[:, m.FULL.reshape(-1, 12)[:, :6].ravel()] = a[:, m.FULL.reshape(-1, 12)[:, :6].ravel()]
    a[0] = b[0] = 0
    codes, stats = [], []
    for x in (a, b):
        s = np.zeros((n, 3, 2, 10))
        s[1:, 0, :, 0] = 5
        for j, side in enumerate(m.SIDES):
            norm = s[:, 0, j, 2] = np.linalg.norm(x[:, side], axis=1)
            x[:, side] /= np.sqrt(2*(1+norm[:, None]**2))
        codes.append(np.column_stack((np.zeros_like(x), x)))
        stats.append(s)
    return (dict(AObase=np.zeros_like(a), AO=codes[0]),
            dict(APbase=np.zeros_like(a), AP=codes[1], APabs=codes[1], APsort=codes[1]), *stats)


def test_geometry():
    a, b, first, last = _example()
    valid, lengths, ratios, summary = m._geometry(a, b, first, last)
    assert valid.sum() == 14 and ratios.shape == (2, 15, 2)
    np.testing.assert_array_equal(ratios[:, 0], 1)
    for key in ("Q", "R"):
        assert summary[key]["u_error"] < 1.e-14
    np.testing.assert_allclose(lengths["AP"], lengths["AO"]*ratios[1])
    assert np.max(abs(ratios[0]-ratios[1])) > .001


@pytest.mark.parametrize("field", ["support", "prefix", "length", "predictor", "control"])
def test_geometry_drift(field):
    a, b, first, last = _example()
    if field == "support":
        first[1, 0, 0, 0] = 3
    elif field == "prefix":
        b["APbase"][0, 1] = 1.
    elif field == "length":
        first[1, 0, 0, 2] *= .1
    elif field == "predictor":
        a["AO"][1, 336] *= -1
    else:
        b["APsort"] = b["AP"].copy()
        b["APsort"][1, -1] *= -1
    with pytest.raises(ValueError):
        m._geometry(a, b, first, last)


def test_exchange_in_physical_units():
    a, b, first, last = _example()
    ratios = m._geometry(a, b, first, last)[2]
    x, y = a["AO"][:, 336:], b["AP"][:, 336:]
    wa, wb = (np.sin(np.arange(672).reshape(336, 2)+k) for k in (0, 1))
    train, valid = np.arange(10), np.arange(15) >= 10
    direct, factors, native, mixed, err = m._exchange(x, y, wa, wb, ratios, train, valid)
    assert err < 1.e-13
    center = lambda value: (value-value[train].mean(0))[valid]
    np.testing.assert_allclose(mixed.sum(2), center(y@wb-x@wa), atol=1.e-13)
    for k, w in enumerate((wa, wb)):
        np.testing.assert_allclose(direct[..., k].sum(2), center((y-x)@w), atol=1.e-13)
        np.testing.assert_allclose(native[..., k], ((y-x)@w)[valid], atol=1.e-13)
        for j, ratio in enumerate(ratios):
            r = np.repeat(ratio, (192, 144), axis=1)
            # Directly multiply each hybrid input, independently of the score code.
            expected = (y-y/r, y-x*r) if k else (x*r-x, y/r-x)
            for offset, change in enumerate(expected):
                actual = factors[..., 2*j+offset, k].sum(2)
                np.testing.assert_allclose(actual, center(change@w), atol=1.e-13)
    np.testing.assert_allclose(factors[:, :, m.SUBSETS["U"], 1], 0., atol=1.e-13)
    ratios[0, 0, 0] = 0.
    with pytest.raises(ValueError, match="length ratios"):
        m._exchange(x, y, wa, wb, ratios, train, valid)


def test_ties_and_endpoint_orders():
    truth = np.array([True, True, False, False])
    start, end = np.array([0., 2., 0., 1.]), np.array([1., 1., 0., 2.])
    delta = end-start
    def hits(x):
        g = x[truth, None]-x[None, ~truth]
        return (g > 0).sum()+.5*(g == 0).sum()
    total = hits(end)-hits(start)
    pos = .5*(hits(start+truth*delta)-hits(start)+hits(end)-hits(end-truth*delta))
    assert total == -.5
    np.testing.assert_allclose(m._ends(truth, start, end, delta[:, None]), [pos, total-pos])
    direct = np.zeros((4, 8, 2))
    direct[:, 2] = delta[:, None]
    swap = m._switch(truth, start, end, direct)
    assert swap["U"] == swap["R"] == [0., 0.]
    assert swap["D"] == swap["Q"] == swap["both"] == [total, total]


@pytest.mark.parametrize("name", ["AP", "AO", "APr", "APq", "APbase"])
def test_mask_and_layout(name):
    layout = m.fit.solver.LAYOUT["AP" if name == "AO" else name]
    w = np.zeros((4310+len(layout), 2))
    w[4007:-639] = 1
    old, extra = m._weights(name, w, np.ones(3350))
    assert old.shape == (3686, 2) and not old.any()
    assert extra.sum() == 2*(len(layout)-336)
    if name == "APq":
        assert not extra[192:].any()
    if name == "APr":
        assert not extra[:192].any()
    w[2711, 0] = 1
    with pytest.raises(ValueError, match="AC block"):
        m._weights(name, w, np.ones(3350))


@pytest.fixture(scope="module")
def ledger():
    return json.loads((Path(__file__).resolve().parents[1]/"arena/next/ap_margins.json").read_bytes())


def test_partition_replay(ledger):
    assert ledger["split"] == "fit" and ledger["n"] == 17072 and ledger["supported"] == 17033
    assert ledger["terms"] == list(m.TERMS) and ledger["detail"] == list(m.DETAIL)
    assert ledger["mixed"] == list(m.MIXED)
    assert ledger["grid"] == [10, 10]
    for key in ("Q", "R"):
        row = ledger["geometry"][key]
        assert row["u_error"] < m.ATOL and row["den_ratio"][1] > 1.
    assert sum(p["held"] for p in ledger["partitions"]) == ledger["n"]
    for i, part in enumerate(ledger["partitions"]):
        assert part["outer"] == i and part["train"]+part["held"] == ledger["n"]
        assert max(part["errors"].values()) < m.ATOL
        for key, r in part["sharing"].items():
            for row in ([r, r["with_kept"]] if key in ("APq-AP", "APr-AP") else [r]):
                assert row["normal"] < 1e-7 and row["energy_error"] < m.ATOL
                np.testing.assert_allclose(np.sum(row["by_old"], axis=1), row["shared"])


def test_every_public_decomposition_closes(ledger):
    assert set(ledger["groups"]) == set(m.PANELS)
    for group, rows in ledger["groups"].items():
        assert len(rows) == 5
        for r in rows:
            assert r["pairs"] == r["positive"]*r["negative"]
            for name, c in r["comparisons"].items():
                for key in ("contributions", "endpoints", "channel", "detail", "mixed", "mixed_endpoints"):
                    if key in c:
                        assert sum(c[key]) == pytest.approx(c["net"], abs=1e-7)
                if "fixed_input" in c:
                    np.testing.assert_allclose(np.sum(c["fixed_endpoints"], axis=1), c["fixed_input"]["both"])
                if "factor" in c:
                    np.testing.assert_allclose(np.sum(c["native_endpoints"], axis=1), c["fixed_input"]["both"])
                    for v in c["factor"].values():
                        np.testing.assert_allclose(np.sum(v["endpoints"], axis=1), v["switch"]["both"])
                    assert c["factor"]["numerator"]["switch"]["U"] == [0, 0]
                if "flips" in c:
                    f = c["flips"]
                    assert sum(v["pairs"] for v in f["support"].values()) == r["pairs"]
                    assert f["all"]["repair"]["n"]-f["all"]["new"]["n"] == c["net"]
                    if group.endswith("_both"):
                        assert f["support"]["11"]["pairs"] == r["pairs"]
            for arm, col in zip(m.DELETIONS, ("Q", "R", "both"), strict=True):
                d = r["deletion"][arm]
                assert d["fixed"] == r["fixed_drop"][col]
                for k in ("fixed", "refit"):
                    p, n = np.add(d["both"], d[k+"_only"])
                    assert p-n == d[k]


def test_reversal_and_controls(ledger):
    groups = ledger["groups"]
    def net(group, name):
        return np.array([v["comparisons"][name]["net"] for v in groups[group]])
    s, h, cd, sub = "STTC_MI", "HYP_no_STTC", "HYP_CD", "HYP_no_STTC_01_both"
    np.testing.assert_array_equal(net(sub, "AP-APbase"), [144, 85, -5, -137, -143])
    np.testing.assert_array_equal(net(sub, "AP-AO"), [-114, 60, 91, -276, -353])
    for group, expected in ((s, 606), (h, 311), (cd, -135), (sub, -56)):
        assert net(group, "AP-APbase").sum() == expected
    assert net(cd, "APr-AP").sum() == 139
    assert net(s, "APr-AP").sum() == 60 and net(s, "APq-AP").sum() == -674
    for group, neither, both in ((s, 34, 502), (h, -52, 374)):
        rows = [r["comparisons"]["AP-APbase"]["flips"]["controls"] for r in groups[group]]
        for k, n in (("00", neither), ("11", both)):
            assert sum(r[k]["repair"]["n"]-r[k]["new"]["n"] for r in rows) == n
    for after, before in m.COMPARISONS:
        key = after+"-"+before
        np.testing.assert_array_equal(net(h+"_both", key), net(sub, key)+net("HYP_no_STTC_other_both", key))
        np.testing.assert_array_equal(net(h, key), sum(net(h+"_"+k, key) for k in m.SUPPORT))
