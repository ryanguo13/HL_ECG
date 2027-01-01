"""Synthetic cases only. No cached ECG scores or features."""

import json

import numpy as np
import pytest

from scripts.next_hl import i_cases as audit


def _example():
    y = np.zeros((9, 5), bool)
    for i, cols in enumerate(((1,), (1,), (2,), (3,), (1, 2), (1, 2), (1,), (1,), (0,))):
        y[i, list(cols)] = True
    before = np.where(y, .75, .25)
    before[7, 1] = .5  # common MI miss
    before[4, 2], before[6, 2] = .5, .75
    after = before.copy()
    after[0, 1], after[2, 1] = .5, .75  # new MI FN and FP
    after[4, 2], after[6, 2] = .75, .5  # resolved STTC FN and FP
    change = after - before
    x, new = before, np.column_stack((change / 4, 3 * change / 4))
    outputs = {k: dict(scores=p, prob=p, coef=np.tile(np.eye(5), (i, 1)))
               for k, i, p in zip(audit.MODELS, (1, 3), (before, after))}
    refs = {}
    for name, p in zip(audit.MODELS, (before, after)):
        def counts(mask, c):
            pos, neg = mask & y[:, c], mask & ~y[:, c]
            return dict(positive=pos.sum(), negative=neg.sum(),
                        fn=(pos & (p[:, c] <= .5)).sum(), fp=(neg & (p[:, c] > .5)).sum())

        refs[name] = dict(
            classes={k: counts(np.ones(len(y), bool), i) for i, k in enumerate(audit.CLASSES)},
            groups=dict(MI_only=counts(~y[:, 0] & ~(y[:, 1] & y[:, 2]), 1),
                        STTC_MI=counts(y[:, 1], 2), HYP_CD=counts(y[:, 3], 4),
                        HYP_no_STTC=counts(~y[:, 2], 4)))
    return y, x, new, outputs, refs


def test_polarity_ties_and_same_record_intersection():
    y, _, _, outputs, refs = _example()
    result, states = audit._counts(y, outputs, refs)
    mi = result["counts"]["MI_only"]
    assert mi["positive"] == dict(n=4, wins=0, losses=1, both_wrong=1, both_correct=2)
    assert mi["negative"] == dict(n=2, wins=0, losses=1, both_wrong=0, both_correct=1)
    for side in audit.SIDES:
        assert result["counts"]["STTC_MI"][side]["wins"] == 1
    assert not any(a[8] for a in states["MI_only"].values())
    cross = result["overlap"]["MI_only_x_STTC_MI"]
    assert cross["losses"]["wins"] == 0 and cross["both_correct"]["wins"] == 1
    assert sum(map(sum, (a.values() for a in cross.values()))) == 4
    assert audit._sum([result] * 5)["counts"]["MI_only"]["positive"]["losses"] == 5
    refs["Irel"]["groups"]["HYP_CD"]["fp"] += 1
    with pytest.raises(ValueError, match="HYP_CD"):
        audit._counts(y, outputs, refs)


def test_same_group_stable_controls_and_new_column_gap():
    y, x, new, outputs, refs = _example()
    masks = audit._counts(y, outputs, refs)[1]
    rows = audit._matches(np.arange(len(y)) * 7, y, x, np.ones(5), new, outputs, masks)
    assert len(rows) == 4
    assert [r["case"]["fit_index"] for r in rows] == [0, 14, 28, 42]
    assert rows[0]["tp"]["fit_index"] == 7 and rows[0]["tn"]["fit_index"] == 21
    assert rows[2]["tp"]["fit_index"] == 35
    gap = rows[2]["tp"]["gap"]
    assert gap["hloop"] == -.25 and gap["irel"] == gap["old_change"] == 0.
    assert gap["wave"] == .0625 and gap["product"] == .1875
    assert gap["product_rms"] == pytest.approx(.1875 / np.sqrt(5))
    assert audit._summarize(rows)["tp"]["gap"] is None
    public = audit._summarize([rows[2]] * 5)
    assert public["tp"]["mean"] is public["tp"]["gap"] is None and public["tp"]["distinct"] == 1
    varied = [dict(rows[2], tp=dict(rows[2]["tp"], fit_index=i)) for i in range(5)]
    assert audit._summarize(varied)["tp"]["gap"]["product"] == .1875
    assert "fit_index" not in json.dumps(public)
    outputs["Irel"]["coef"][7, 2] = 0.
    with pytest.raises(ValueError, match="reconstruct"):
        audit._matches(np.arange(len(y)), y, x, np.ones(5), new, outputs, masks)


def test_fold_scale_uses_only_training_rows_and_no_match_if_constant(monkeypatch):
    y, x, new, outputs, refs = _example()
    fold = np.repeat(audit.FOLDS, len(y))
    t, design = np.zeros((len(fold), 1895)), np.zeros((len(fold), 639))
    t[fold == 1, :5] = x
    design[fold == 1, 351:356] = new[:, :5]
    design[fold == 1, 495:500] = new[:, 5:]
    monkeypatch.setattr(audit.nested, "t_matrix", lambda held, f: t)
    monkeypatch.setattr(audit.neighbors, "_read", lambda k, *args: outputs[k])
    counts, details = audit._fold(1, np.tile(y, (5, 1)), fold, design, refs)
    assert "fit_index" not in json.dumps(counts)
    assert details["changes"]["MI_only"]["losses"] == [9, 11]
    assert len(details["matches"]) == 4
    assert all(r["tp"] is r["tn"] is None for r in details["matches"])
    assert audit._summarize(details["matches"])["tn"]["n"] == 0
    t[0, 0] = np.nan
    with pytest.raises(ValueError, match="T observations"):
        audit._fold(1, np.tile(y, (5, 1)), fold, design, refs)
