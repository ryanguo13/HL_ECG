import numpy as np
import pytest

from scripts.next_hl import allocation_history as h
from scripts.next_hl.order_ledger import _read


def test_repair_half_tie_and_reintroduce_an_error():
    x = np.tile([1., 0., 1., 2.], (len(h.MODELS), 1))
    x[3] = x[h.MODELS.index("APbase")] = [1., 1., 0., 1.]
    p = np.arange(4) == 0
    r = h._audit(x, p, ~p)["arms"]
    assert r["AP"]["old_fixed"] == 1
    assert r["AP"]["old_added"] == .5
    assert r["AP"]["recovered"] == .5
    assert r["AP"]["lost"] == 1
    assert r["APbase"]["recovered"] == r["APbase"]["lost"] == 0
    x[-1, 0] = 0
    with pytest.raises(ValueError):
        h._audit(x, p, ~p)


@pytest.mark.parametrize("kind", ("integer", "overlap", "empty", "nonfinite"))
def test_history_requires_two_disjoint_boolean_pools_and_finite_scores(kind):
    scores = np.zeros((len(h.MODELS), 4))
    pos = np.arange(4) == 0
    neg = ~pos
    if kind == "integer":
        pos = pos.astype(int)
    elif kind == "overlap":
        neg[0] = True
    elif kind == "empty":
        pos[:] = False
    else:
        scores[0, 2] = np.nan
    with pytest.raises(ValueError, match="history pool"):
        h._audit(scores, pos, neg)


def test_history_requires_both_pools_on_each_fold():
    with pytest.raises(ValueError, match="Incomplete"):
        h.check_public(dict(folds=[dict(norm={}) for _ in h.FOLDS]), {})


def _fixture():
    y = np.arange(8) < 4
    beats = np.array([0., 4., 5., 11., 2., 4., 5., 6.])
    x = np.zeros((len(h.MODELS), len(y)))
    x[h.MODELS.index("APbase")] = x[h.MODELS.index("AL")] = [3, 2, 1, 0, 2, 0, 1, 3]
    x[h.MODELS.index("AP")] = [3, 1, 1, 1, 0, 1, 3, 2]
    x[h.MODELS.index("APq")] = [1, 0, 2, 2, 2, 0, 2, 1]
    return x, y, beats


def test_support_matches_scalar_loss_and_retrained_q_on_each_side():
    x, pos, beats = _fixture()
    cells = h._support(x, pos, ~pos, beats)
    assert tuple(cells) == ("00", "01", "10", "11")
    for key, row in cells.items():
        assert row["positive"] == row["negative"] == 2 and row["pairs"] == 4
        expected = np.zeros(8, dtype=int)
        for p in np.flatnonzero(pos):
            for n in np.flatnonzero(~pos):
                if f"{int(beats[p] >= 5)}{int(beats[n] >= 5)}" != key:
                    continue
                for tie in (False, True):
                    code = 0
                    for model in ("AL", "AP", "APq"):
                        r = x[h.MODELS.index(model)]
                        code = 2*code + int(r[p] < r[n] or (tie and r[p] == r[n]))
                    expected[code] += 1
        assert row["rank2"] == expected.tolist()
        for field, a, b in (("vs_al", "AL", "AP"), ("drop_r", "AP", "APq")):
            indexes = [h.MODELS.index(k) for k in (a, b)]
            net = 0
            for p in np.flatnonzero(pos & (beats >= 5 if key[0] == "1" else beats < 5)):
                for n in np.flatnonzero(~pos & (beats >= 5 if key[1] == "1" else beats < 5)):
                    before, after = np.sign(x[indexes, n]-x[indexes, p])
                    net += (before-after)/2
            assert row[field]["net"] == net == row[field]["fixed"]-row[field]["added"]


@pytest.mark.parametrize("bad", [-1, 4.5, np.inf, np.nan])
def test_support_rejects_bad_counts_even_near_cutoff(bad):
    x, pos, beats = _fixture()
    beats[1] = bad
    with pytest.raises(ValueError, match="beat counts"):
        h._support(x, pos, ~pos, beats)


def test_support_equal_weight_sensitivity_and_null_on_empty_fold():
    first = h._support_row(1, 1, [0, 0, 0, 0, 1, 1, 0, 0])
    rest = h._support_row(2, 2, [0, 0, 8, 0, 0, 0, 0, 0])
    panel = h._support_summary([first] + [rest]*4)
    assert panel["total"]["pairs"] == 17
    assert panel["mean_rate"] == {"AL": .2, "AP": .8, "APq": .1}
    assert panel["mean_delta"] == {"vs_al": -.6, "drop_r": .7}
    empty = h._support_row(0, 2, [0]*8)
    panel = h._support_summary([empty] + [rest]*4)
    assert set(panel["mean_rate"].values()) == set(panel["mean_delta"].values()) == {None}
    with pytest.raises(ValueError, match="histogram"):
        h._support_row(4, 4, [31]+[0]*7)
    with pytest.raises(ValueError, match="Incomplete"):
        h._support_summary([first]*4)


def _tables():
    from scripts.next_hl import allocation_cases as cases

    x, pos, beats = _fixture()
    # One CD-only HYP positive on each side of five beats. The remaining
    # positives have no CD. The same four negative records are reused.
    cd = np.array([1, 0, 1, 0, 0, 0, 0, 0], bool)
    y = np.zeros((8, 5), bool)
    y[:, 0], y[:, 3], y[:, 4] = ~pos, cd, pos
    raw = np.zeros((len(cases.MODELS), len(y), 5))
    for k in cases.MODELS:
        if k in h.MODELS:
            raw[cases.MODELS.index(k), :, 4] = x[h.MODELS.index(k)]
    pattern = cases._partition(pos, raw[:, :, 4], np.full_like(raw[:, :, 4], .5))
    joint = dict(groups={"HYP_no_STTC": dict(patterns=[pattern]*5)},
                 hyp_no_sttc_by_positive={k: cases._stratum_summary([v]*5)
                                          for k, v in cases._strata(y, raw).items()})
    data = dict(folds=[dict(all=h._audit(x, pos & cd, ~pos))]*5)
    for name, p in (("by_support_all", pos), ("by_support", pos & cd), ("by_support_other", pos & ~cd)):
        cells = h._support(x, p, ~pos, beats)
        data[name] = {key: h._support_summary([cell]*5) for key, cell in cells.items()}
    return data, joint


def test_empty_cells_and_stale_aggregate_or_joint_ranks():
    x, pos, beats = _fixture()
    cells = h._support(x, pos, ~pos, beats*0+5)
    assert all(not cells[key]["pairs"] and cells[key]["rank2"] == [0]*8 for key in ("00", "01", "10"))
    data, joint = _tables()
    h._check_support(data, joint)
    panel = data["by_support_all"]["11"]
    panel["total"]["drop_r"]["net"] += .5
    with pytest.raises(ValueError, match="summary"):
        h._check_support(data, joint)
    panel["total"]["drop_r"]["net"] -= .5
    panel["mean_rate"]["APq"] += .1
    with pytest.raises(ValueError, match="summary"):
        h._check_support(data, joint)


def test_support_rejects_changed_drop_r_even_with_unchanged_al_and_ap():
    data, joint = _tables()
    for pool in ("by_support_all", "by_support_other"):
        row = data[pool]["11"]["folds"][0]
        hist = row["rank2"].copy()
        j = next(j for j, v in enumerate(hist) if v)
        hist[j] -= 1
        hist[j ^ 1] += 1
        data[pool]["11"] = h._support_summary([h._support_row(row["positive"], row["negative"], hist)]*5)
        with pytest.raises(ValueError, match="subsets|all HYP pairs"):
            h._check_support(data, joint)


def test_public_history():
    data = _read("allocation_history")
    h.check_public(data, _read("allocation_cases"))
    cells = data["by_support"]
    assert cells["00"]["total"]["positive"] == 8
    assert cells["11"]["total"]["positive"] == 227
    total = {k: sum(r["all"]["arms"][k]["fixed"]-r["all"]["arms"][k]["added"]
                    for r in data["folds"]) for k in ("AP", "APq")}
    assert sum(c["total"]["vs_al"]["net"] for c in cells.values()) == total["AP"]
    assert sum(c["total"]["drop_r"]["net"] for c in cells.values()) == total["APq"]-total["AP"]
    for p in data["folds"]:
        for r in p.values():
            assert len({a["shared"]+a["fixed"] for a in r["arms"].values()}) == 1
            assert len({(a["old_fixed"], a["old_added"]) for a in r["arms"].values()}) == 1
