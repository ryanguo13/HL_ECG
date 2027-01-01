"""Synthetic geometry and public-only cross-checks for AK beat diagnostics."""

import json

import numpy as np
import pytest

from policies.candidates.next_ak.features import _ak_scatter, _ak_shift
from scripts.next_hl.ak_beats import _block, _cos, _record, _split, _tangent, _windows
from scripts.next_hl.ak_beats_summary import BLOCK, _cuts, _measure
from scripts.next_hl.alignment_verify import _beats
from scripts.next_hl.split import ROOT


def _example(k=10):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(k, 16, 12))
    w = x-x.mean(1, keepdims=True)
    span = rng.uniform(0, 8, (k, 2))+[-45, 50]
    return w, span


def test_constant_voltage_and_support():
    wave = np.zeros((12, 5000))
    q, r, span, stats = _windows(wave)
    assert (q.shape, r.shape, span.shape) == ((0, 16, 12), (0, 12, 12), (0, 4))
    assert stats == dict(beats=0, detected=0)
    assert _record(wave, np.zeros((4, 336))) == (stats, 0.)
    with pytest.raises(ValueError, match="Nonzero"):
        _record(wave, np.ones((4, 336)))


def test_original_phases_and_half_open_endpoint():
    x = np.arange(5000)
    trace = sum(np.exp(-.5*((x-c)/6)**2)+.25*np.exp(-.5*((x-c-120)/30)**2)
                for c in range(200, 4800, 417))
    wave = np.linspace(.65, 1.4, 12)[:, None]*trace
    q, r, span, stats = _windows(wave)
    assert stats["detected"] > stats["beats"] >= 10
    assert np.all(span[:, 2]-span[:, 1] == 22.)
    assert np.all(span[:, 3]-span[:, 2] == 380.)
    assert np.all(span[:, 0] <= 0) and np.all(span[:, 1] >= 0)
    u, v, _ = _beats(wave)
    np.testing.assert_allclose(q/np.sqrt(np.square(q).sum(2, keepdims=True)+12*.05**2), u)
    np.testing.assert_allclose(np.tanh(r/.1), v)


def test_tangent_prediction_sign_and_wrong_beat():
    # A centered sinusoidal trajectory and its temporal derivative are orthogonal.
    t = np.linspace(-np.pi, np.pi, 16)
    h = np.sin(t)[:, None]*np.arange(1, 13)
    d = np.gradient(h, axis=0)
    d -= d.mean(0)
    shift = np.tile([1., -1.], 5)
    w = h + shift[:, None, None]*d
    span = shift[:, None]+[-50., 50.]
    values = _tangent(w, span)
    assert values["level"] == pytest.approx(0., abs=1e-14)
    assert values["translation"] == pytest.approx(1.)
    assert values["stretch"] == pytest.approx(0., abs=1e-14)
    assert values["match"] == pytest.approx(1.)
    assert values["wrong"] == pytest.approx(-1.)


def test_fixed_boundaries_are_not_zero_cosines():
    w, span = _example()
    span[:] = span[0]
    values = _tangent(w, span)
    assert values["time"] > 0
    assert "match" not in values and "wrong" not in values
    assert _tangent(np.repeat(w[:1], 10, axis=0), span) == {}
    assert np.isnan(_cos(np.zeros(2), np.ones(2)))


@pytest.mark.parametrize("k", [5, 6, 9, 10, 11])
def test_support_limits_and_bounds(k):
    w, span = _example(k)
    codes, stats = _block(w, w, span)
    assert codes.shape == (4, 192)
    assert ("odd_h" in stats) == ("half_h" in stats) == (k >= 10)
    assert ("trim_delta" in stats) == (k >= 6)
    assert 0 < stats["limited_top"] <= stats["top"] <= 1
    assert 0 < stats["time"] <= 1-stats["level"]+1e-14
    assert stats["time"] == pytest.approx(stats["translation"]+stats["stretch"])
    assert stats["match"]**2 <= stats["time"] + 1e-14
    assert 0 <= stats["clip_broken_time"] <= 1


def test_direct_scatter_cosine_excludes_diagonal():
    w, _ = _example(13)
    def direct(z, broken):
        f = z.reshape(len(z), -1)
        l = _ak_scatter(f-np.median(f, 0))
        if broken:
            l = _ak_shift(l)
        m = l.T @ l
        np.fill_diagonal(m, 0.)
        return m
    a, b = w[::2], w[1::2]
    values = _split(a, b)
    for name, broken in (("scatter", False), ("broken", True)):
        expected = _cos(direct(a, broken), direct(b, broken))
        assert values[name] == pytest.approx(expected, abs=1e-13)


def test_train_only_cutoffs_and_missing():
    fold = np.arange(30) % 5
    x = np.arange(30, dtype=float)
    x[4] = np.nan
    mask = np.arange(30) > 0
    cell, edges = _cuts(x, fold, mask)
    assert cell[0] == cell[4] == -1
    x[fold == 1] += 1000
    other, new = _cuts(x, fold, mask)
    assert new[1] == edges[1] and new[2] != edges[2]
    assert np.all(other[fold == 1] == 3)
    assert _measure(np.array([np.nan])) == [0, None, None, None]


def test_public_summary_and_fold_weighting():
    path = ROOT / "arena/next"
    report = json.loads((path / "ak_beats.json").read_bytes())
    assert report["split"] == "fit" and report["records"] == 17072
    assert report["supported"] == 17054 and report["beats"] == 195714
    assert report["max_error"] < 2e-10
    for side, data in report["blocks"].items():
        all_rows = data["eligible"]
        assert all_rows["n"] == 17033 == sum(row["n"] for row in data["folds"])
        assert data["HYP_CD"]["n"] == 227
        assert data["repeat"]["n"] == report["repeat"] == all_rows["odd_h"][0]
        assert data["dominant"]["n"]+data["other"]["n"] == 17033
        assert sum(data[f"stable_amp_{j}"]["n"] for j in range(4)) == data["stable"]["n"]
        for name in data["cuts"]:
            assert sum(data[f"{name}_{j}"]["n"] for j in range(4)) == 17033
        for key in BLOCK:
            n, v, _, _ = all_rows[key]
            by_fold = [row[key] for row in data["folds"]]
            assert n == sum(row[0] for row in by_fold)
            assert sum(row[0]*row[1] for row in by_fold)/n == pytest.approx(v, abs=1e-12)
        assert all_rows["time"][1] == pytest.approx(all_rows["translation"][1]+all_rows["stretch"][1])
        assert all_rows["match"][0] == all_rows["wrong"][0] == 17033-data["fixed_mid_and_width"]
        assert all_rows["clip_time"][1] > all_rows["clip_broken_time"][1]
        assert all_rows["mv_match"][1] > all_rows["mv_wrong"][1]
        assert all_rows["odd_h"][1] > all_rows["odd_delta"][1] > all_rows["odd_shift"][1]
        assert side in ("Q", "R")


def test_published_directions_and_timing():
    root = ROOT / "arena/next"
    blocks = json.loads((root / "ak_beats.json").read_bytes())["blocks"]
    report = (root / "ak_beats.md").read_text(encoding="utf-8")
    for side, stats in blocks.items():
        values = stats["eligible"]
        for label, keys in (
            ("奇偶", ["odd_"+k for k in ("h", "scatter", "broken", "delta", "shift", "diag")]),
            ("前后", ["half_"+k for k in ("h", "scatter", "broken", "delta", "shift", "diag")]),
            ("电压", ["mv_"+k for k in ("level", "translation", "stretch", "time", "match", "wrong")]),
            ("投影 W", ["level", "translation", "stretch", "time", "match", "wrong"]),
        ):
            numbers = [f"{values[k][1]:.4f}".replace("0.", ".").replace("-", "−") for k in keys]
            assert f"| {side} {label} | " + " | ".join(numbers) + " |" in report
