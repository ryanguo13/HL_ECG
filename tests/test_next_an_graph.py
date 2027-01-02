"""No private assets required. Verify AN graph diagnostics and the public totals."""
import json
from pathlib import Path

import numpy as np
import pytest

from policies.candidates.next_an.features import _an_products
from scripts.next_hl.an_graph import (
    _al_interpolate, _al_offsets, _block, _graph, _measure, _record, _repeat, _verify,
)
from scripts.next_hl.an_graph_summary import FIELDS, _change, _compare, _loss, _support


def _waves(k):
    a = np.arange(k*16*12).reshape(k, 16, 12)
    return np.sin(a/37.)*np.cos(a/61.), .2*np.sin(a[:, :12]/13.)


def _uniform_strip():
    a = np.zeros((5, 12))
    a[2, :6], a[[0, 4], 6:] = 1., .5
    a[:, 0] = 0.
    return np.tile(np.vstack((np.zeros(12), np.sqrt(a).cumsum(0))), (5, 1, 1))


def test_equal_centers_shape_difference_and_dead_lead():
    g = _graph(_uniform_strip())
    assert g["weak"].sum() == 1
    assert not g["graphs"][0, 0].any()
    assert np.max(g["flat"]) < 1e-14
    assert np.sum(g["edge"] > 1e-12) == 30
    np.testing.assert_allclose((g["shape"]**2).mean(1), g["edge"]**2, atol=1e-14)


def test_laplacian_erases_lead_mean_before_final_scaling():
    q, r = _waves(7)
    g = _graph(r[:, :6])
    h = q.mean(0)
    common = np.arange(16)[:, None]/19.
    a = _block(q, h, g)
    b = _block(q+common, h+common, g)
    assert np.linalg.norm(a["own"]-b["own"]) > .01
    np.testing.assert_allclose(a["codes"], b["codes"], atol=1e-14)
    np.testing.assert_allclose(a["own"]-a["other"], a["z"], atol=1e-14)
    assert a["obs"]["mean2"] != b["obs"]["mean2"]
    zero = _block(q, np.broadcast_to(common, h.shape), g)
    assert not zero["codes"].any()


def test_augmented_lead_bound_is_exact_for_linear_voltage():
    q, r = _waves(7)
    h = q.mean(0)
    h[:, 5] = -h[:, 3]-h[:, 4]
    x = np.tile(h, (7, 1, 1))
    block = _block(x, h, _graph(r[:, :6]))
    np.testing.assert_allclose(-block["rest"][:, 3:6].mean(1), h.mean(1), atol=1e-14)
    assert block["obs"]["aug_error2"] < 1e-24


@pytest.mark.parametrize("k", [5, 9, 14])
def test_replay_and_original_diagnostics(k):
    q, r = _waves(k)
    blocks = _measure(q, r)
    diag = np.empty((3, 2, 97))
    expected = _an_products(*(_al_interpolate(v, _al_offsets(v)) for v in (q, r)), diag)
    for j, idx in enumerate((slice(0, 192), slice(192, 336))):
        assert _verify(blocks[j], expected[:, idx], diag[:, j]) < 1e-14
        with pytest.raises(ValueError, match="replay drift"):
            _verify(blocks[j], expected[:, idx]+1e-6, diag[:, j])


def test_graph_and_voltage_are_pooled_independently():
    q, r = _waves(13)
    expected = _measure(q, r)
    permuted = _measure(q, np.roll(r, 6, 0))
    for a, b in zip(expected, permuted, strict=True):
        np.testing.assert_allclose(a["codes"], b["codes"], atol=1e-14)


@pytest.mark.parametrize("j", [0, 1])
def test_split_difference_includes_inner_product(j):
    q, r = _waves(11)
    a, b = _measure(q[::2], r[::2])[j], _measure(q[1::2], r[1::2])[j]
    d = _repeat(a, b)
    assert d["total2"] == pytest.approx(d["voltage2"]+d["graph2"]+d["cross"])
    assert abs(d["cross"]) > 1e-8
    same = _repeat(a, a)
    assert same["total2"] == same["voltage2"] == same["graph2"] == 0.
    assert same["degree"] == pytest.approx(1.)


def test_missing_beats_are_not_replayed_as_silent_voltages():
    codes = np.zeros((3, 336))
    reference = np.zeros((3, 2, 97))
    wave = np.zeros((12, 5000))
    assert _record(wave, codes, reference)[0]["beats"] == 0
    codes[0, 0] = 1.
    with pytest.raises(ValueError, match="fallback"):
        _record(wave, codes, reference)


def test_rank_ties_and_endpoint_strata():
    raw = np.array([[0., 0., 0.], [1., 1., 1.], [0., 0., -.1], [2., 2., 1.]])
    p, n = np.array([0, 1]), np.array([2, 3])
    np.testing.assert_array_equal(_loss(raw[:, 2], p, n), [[0., 1.], [0., .5]])
    fields = np.tile(np.arange(4)[:, None], (1, len(FIELDS)))
    out = _change(raw, p, n, fields, np.zeros(len(FIELDS)))
    assert out["pairs"] == 4 and out["net"] == out["fixed"] == 1.
    assert out["strata"][FIELDS[0]] == [1, .5, 1, .5]
    equal = _compare(np.array([[1, 0, 2]]), fields, raw[:, 0])
    assert equal[FIELDS[0]][3] == .5


def test_missing_endpoints_keep_their_original_pair_mass():
    a = np.array([[0., -.5, .5], [-.5, 1., 1.], [0., .5, -.5]])
    cells = _support(a, -a, np.array([False, False, True]), np.array([True, False, True]))
    assert sum(x["pairs"] for x in cells.values()) == 9
    assert cells["00"]["net"] == .5 and cells["01"]["net"] == 1.
    assert cells["11"]["bottom"] == -.5 and cells["11"]["top"] == 0.
    assert sum(x["over_base"] for x in cells.values()) == -a.sum()


def test_grouped_fit_energies_and_repeats():
    d = json.loads(Path("arena/next/an_graph.json").read_bytes())
    assert d["error"] < 2e-10 and (d["absent"], d["short"], d["beats"]) == (18, 21, 195714)
    assert len(d["leads"]) == 12 and d["leads"][3:6] == ["aVR", "aVL", "aVF"]
    for side in "QR":
        p = d["panels"][side]
        assert (p["all"]["n"], p["all"]["valid"], p["all"]["long"]) == (17072, 17033, 13309)
        assert (p["HYP_235"]["n"], p["HYP_235"]["valid"], p["HYP_235"]["long"]) == (235, 227, 185)
        assert p["clean"]["n"] == 3288
        assert sum(v["valid"] for v in p["HYP_235_folds"]) == 227
        full = d["full"][side]
        assert full["centroid"][1]+full["shape"][1] == pytest.approx(1.)
        assert p["all"]["turn_over_flat"] == pytest.approx(full["turn2"][1]/full["flat_delta2"][1])
        assert p["all"]["raw_aug_error"] < p["all"]["aug_error"] < .03
        for panel in (p["all"], p["clean"], *p["all_folds"], *p["HYP_235_folds"]):
            assert panel["own"]+panel["other"]-2*panel["inner"] == pytest.approx(panel["output"])
            z = {name: np.array(v) for name, v in panel["leads"].items()}
            np.testing.assert_allclose(z["output2"], z["own2"]+z["other2"]-2*z["inner"], atol=1e-14)
            assert z["degree"].mean() == pytest.approx(panel["degree"])
            for split in ("odd", "half"):
                x = panel[split]
                assert x["voltage2"]+x["graph2"]+x["cross"] == pytest.approx(1.)
        assert sum(p["all"]["leads"]["output2"]) == pytest.approx(full["output2"][1])
    assert d["panels"]["Q"]["all"]["odd"]["graph2"] > .7
    assert d["panels"]["R"]["all"]["odd"]["voltage2"] > .9


@pytest.mark.parametrize("key,expected", [
    ("STTC_MI", (40, -48, 2, 713)), ("HYP_no_STTC", (-584, 695, 222, 608)),
    ("HYP_235", (-293, 517, 257, 176)),
])
def test_fold_pairs_and_support_panels(key, expected):
    rows = json.loads(Path("arena/next/an_graph.json").read_bytes())["audit"]["groups"][key]
    assert len(rows) == 5
    for r in rows:
        assert r["q_over_base"] == r["over_base"]+r["net"]
        for k in ("pairs", "net", "fixed", "introduced", "over_base"):
            assert sum(a[k] for a in r["support"].values()) == r[k]
        missing = sum(r["support"][k]["net"] for k in ("00", "01"))
        for low, a, high, b in r["strata"].values():
            assert low+high+r["missing"] == r["pos"] and a+b+missing == r["net"]
    assert (sum(r["over_base"] for r in rows), sum(r["net"] for r in rows),
            sum(r["support"][k]["net"] for r in rows for k in ("00", "01")),
            sum(r["matched"]["n"] for r in rows)) == expected
