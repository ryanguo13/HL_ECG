import json

import numpy as np

from scripts.next_hl.fisher_repeat import matches, similarity, summarize, windows
from scripts.next_hl.split import PUBLIC


def test_windows_reject_clipped_and_overlapping_intervals():
    assert windows(None).shape == (0, 40)
    slots = windows([85, 90, 290, 4810, 4900])
    np.testing.assert_array_equal(slots, np.arange(80).reshape(2, 40))
    np.testing.assert_array_equal(windows([4790])[0], np.arange(940, 980))


def test_joint_match_requires_both_raw_inversions_and_shared_decisions():
    y = np.array([1, 1, 1, 0, 0, 0], bool)
    group = np.array([1, 1, 1, 1, 1, 0], bool)
    prob = np.array([[.5, .7, .9, .2, .3, .1], [.4, .4, .9, .4, .1, .2]])
    raw = np.array([[.2, .3, .6, .2, .5, .4], [.1, .1, .7, .3, .4, .2]])
    code = np.array([0, 1, 2, 1, 2, 0])[:, None]
    assert list(matches(group, y, raw, prob, code)) == [(0, 4, 2)]
    group[4] = False
    assert list(matches(group, y, raw, prob, code)) == [None]


def test_repeatability_uses_common_triplet_support_and_bounded_concordance():
    a = np.ones((2, 40, 3))
    a[:, 20:] *= -1
    b = np.zeros_like(a)
    assert similarity(a, b) == [1., -1.]
    assert similarity(a, a) is None
    a[1] *= -1
    assert similarity(a, b) == [-1., 1.]
    out = summarize([None, [None, [1, 0]], [[1, -1], [-1, 1]]])
    assert (out["common_fn"], out["matched"], out["complete"]) == (3, 2, 1)
    assert out["correct_positive"]["better"] == 0
    assert out["inverted_negative"]["positive"] == 1


def test_public_support_and_repeatability_counts():
    data = json.loads((PUBLIC / "fisher_repeat.json").read_bytes())
    assert data["split"] == "fit" and len(data["folds"]) == 5
    for key, n in {"MI_only": 646, "STTC_MI": 272, "HYP_CD": 331, "HYP_no_STTC": 564}.items():
        pooled = data["pooled"][key]
        folds = [f[key] for f in data["folds"]]
        assert pooled["common_fn"] == n
        for field in ("common_fn", "matched", "complete"):
            assert pooled[field] == sum(f[field] for f in folds)
        for row in [pooled, *folds]:
            assert 0 < row["complete"] <= row["matched"] <= row["common_fn"]
            for group in ("inverted_negative", "correct_positive"):
                for field in ("aligned", "shifted"):
                    assert -1 <= row[group][field] <= 1
                for field in ("positive", "better"):
                    assert 0 <= row[group][field] <= row["complete"]
                    assert pooled[group][field] == sum(f[group][field] for f in folds)
