"""Synthetic nested-fit predictions only. Never read the experiment directory."""

import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.next_hl import neighbors as n


def _sample():
    # Four shared misses, plus one miss rescued only by E. Last two rows
    # would be closer neighbors but lack the required CD companion.
    y = np.zeros((11, 5), int)
    y[:9, 3] = 1
    y[:7, 4] = y[9, 4] = y[10, 1] = 1
    x = np.zeros((len(y), 2))
    x[:, 0] = [-3, -2, -1, 0, -1.9, 1, 3, -2.1, -4, .01, -2.001]
    x[7, 1] = 500.
    z = np.zeros((len(y), 1))
    z[1, 0] = .25
    outputs = {}
    for name in n.MODELS:
        raw = np.zeros((len(x), 5))
        w = np.zeros((3 if name == "A" else 2, 5))
        if name == "A":
            w[:, 4] = [.5, 0, 1]
            raw[:, 4] = .5 * x[:, 0] + z[:, 0]
        else:
            raw[:, 4] = x[:, 0]
            w[0, 4] = 1.
        if name == "E":
            raw[4, 4] = 1.
        outputs[name] = dict(scores=raw, prob=expit(raw), coef=w)
    scale = n._scale(np.array([[-1., .1], [1., .1]] * 31))
    return y, np.arange(len(y)) * 7, x, scale, {"A": z}, outputs


def test_shared_median_same_group_neighbors_and_refit_coefficients():
    args = _sample()
    np.testing.assert_array_equal(args[3], [1., 0.])
    row = n._case(*args, "HYP_CD")
    assert row["shared_fn"] == 4 and row["t_tp"] == row["t_tn"] == 2
    assert row["fn"]["fit_index"] == 7  # earliest of two central margins
    assert row["tp"]["fit_index"] == 35 and row["tp"]["distance"] == 3.
    assert row["tn"]["fit_index"] == 49 and row["tn"]["distance"] == pytest.approx(.1)
    assert row["gap"] == dict(t_gap=-3., refit_old=-1.5, added=.25, arm_gap=-1.25,
                              old_minus_t=1.5, arm_minus_t=1.75)
    report = n._summary([row] * 5)
    assert report["directions"]["closer_tn"] == report["directions"]["added_opposes_refit_old"] == 5
    assert report["directions"]["added"] == dict(positive=5, negative=0, zero=0)
    assert report["median"]["arm_gap"] == -1.25
    args[-1]["A"]["coef"][0, 4] = 1.
    with pytest.raises(ValueError, match="reconstruct"):
        n._case(*args, "HYP_CD")


def test_empty_pools_and_missing_side_do_not_fabricate_matches():
    args = _sample()
    complete = n._case(*args, "HYP_CD")
    args[0][7:9, 3] = 0
    args[0][7:9, 1] = 1
    one_side = n._case(*args, "HYP_CD")
    assert one_side["tp"] and one_side["tn"] is None and one_side["gap"]
    args[3][:] = 0.
    no_scale = n._case(*args, "HYP_CD")
    assert no_scale["fn"] and no_scale["tp"] is no_scale["tn"] is no_scale["gap"] is None
    missing = n._case(*args, "STTC_MI")
    assert missing["fn"] is None
    report = n._summary([complete, one_side, no_scale, missing, missing])
    assert report["totals"]["selected"] == 3 and report["totals"]["matched_tp"] == 2
    assert report["totals"]["matched_both"] == 1
    assert report["median"]["tn_rms"] is None
    assert all(v is None for v in n._summary([missing] * 5)["median"].values())


def test_scale_rms_and_ties_use_original_fit_order():
    train = np.array([[-2., -10., .1], [2., 10., .1]] * 13)
    x = np.array([[0., 0., 0.], [2., 0., 99.], [0., 10., 0.]])
    j, rms = n._nearest(x, n._scale(train), 0, np.array([False, True, True]))
    assert j == 1 and rms == pytest.approx(np.sqrt(.5))
    assert n._representative(np.ones(3, bool), np.array([.5, .1, .4])) == 2
    assert n._representative(np.ones(1, bool), np.array([.5])) == 0


def test_synthetic_cli_replays_each_outer_and_keeps_rows_private(tmp_path, monkeypatch):
    private, public = tmp_path / "private", tmp_path / "public"
    public.mkdir()
    monkeypatch.setattr(n, "PRIVATE", private)
    monkeypatch.setattr(n, "PUBLIC", public)
    monkeypatch.setattr(n, "OOF", private / "oof")
    labels = np.zeros((12, 5), int)
    for i, cols in enumerate(((3, 4), (3, 4), (3,), (1, 2), (1, 2), (1,),
                              (1,), (1,), (2,), (3, 1), (3, 1), (4,))):
        labels[i, list(cols)] = 1
    y, fold = np.tile(labels, (5, 1)), np.repeat(n.FOLDS, len(labels))
    x = np.zeros((len(y), 1895))
    x[:, 0] = np.tile([-2., 2., -1.], 20)
    blocks = {k: np.zeros((len(y), n.WIDTH[k])) for k in n.ARMS.values()}
    for z in blocks.values():
        z[:, 0] = x[:, 0] < 0.
    calls = []

    def matrix(held, assignment):
        assert np.array_equal(assignment, fold) and len(held) == 1
        calls.append(held[0])
        return x

    monkeypatch.setattr(n, "index", lambda: (y, fold))
    monkeypatch.setattr(n, "verify_inputs", lambda: None)
    monkeypatch.setattr(n, "t_matrix", matrix)
    monkeypatch.setattr(n, "load_blocks", lambda letters: {k: blocks[k] for k in letters})
    for name in n.MODELS:
        folder = n.OOF / name
        folder.mkdir(parents=True)
        data = np.column_stack((x, blocks[name])) if name in blocks else x
        w = np.zeros((data.shape[1], 5))
        w[0] = 1.
        if name in blocks:
            w[1895] = .25
        for outer in n.FOLDS:
            scores = data[fold == outer] @ w
            np.savez(folder / f"{outer}.npz", coef=w, bias=np.zeros(5), scores=scores,
                     prob=expit(scores), slope=np.ones(5), offset=np.zeros(5))
    n.main()
    assert tuple(calls) == n.FOLDS
    rows = json.loads((private / "neighbors.json").read_text(encoding="utf-8"))
    report = json.loads((public / "neighbors.json").read_text(encoding="utf-8"))
    assert len(rows) == 5 and rows[3]["groups"]["HYP_CD"]["fn"]["fit_index"] == 36
    assert set(report["groups"]) == set(n.ARMS)
    for row in report["groups"].values():
        assert set(row) == {"totals", "median", "directions"}
        assert row["totals"]["matched_both"] == 5
        assert row["median"]["added"] == .25
    for key in ('"fit_index"', '"outer"', '"prob"', '"folds"'):
        assert key not in json.dumps(report)
    n.main()  # identical replay is allowed
    # A changed OOF probability or coefficient must fail before any output.
    path = n.OOF / "E/0.npz"
    with np.load(path, allow_pickle=False) as f:
        clean = dict(f)
    for key in ("prob", "coef"):
        bad = clean[key].copy()
        bad[0, 0] += .01
        np.savez(path, **{**clean, key: bad})
        with pytest.raises(ValueError, match="replay failed"):
            n.main()
