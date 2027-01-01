"""Synthetic, fold-local overlap accounting. No registered predictions needed."""

from itertools import product
import json

import numpy as np
import pytest

from harness.metrics import SUPERCLASS_NAMES
from scripts.next_hl import overlap


def test_common_half_inversions_and_fractional_tail_boundary():
    truth = np.array([1, 1, 1, 0, 0], dtype=bool)
    raw = np.array([[0, 0, 2, 1, -1], [2, 0, 2, 1, -1], [2, 0, 2, 0, -1]])
    prob = np.array([[0.5, 0.5, 1, 1, 0.5], [1, 0.5, 1, 1, 0], [1, 0, 1, 1, 0]])
    row = overlap._common(truth, raw, prob)
    assert row["t_inversions"] == 2 and row["t_ties"] == 0
    assert row["shared_inversions"] == 0 and row["shared_half_pairs"] == 1
    assert row["shared_loss"] == 0.5
    # The first two positives have equal T loss. Only one incurs shared loss.
    assert row["top1_n"] == 1 and row["top1_shared_loss"] == 0.25
    assert row["t_fp"] == row["shared_fp"] == row["shared_fn"] == 1
    assert row["t_fn"] == 2
    assert overlap._common(truth[::-1], raw[:, ::-1], prob[:, ::-1]) == row


def test_multiple_blocks_and_zero_denominator():
    truth = np.arange(102) < 101
    raw = np.zeros((2, len(truth)))
    raw[:, -1] = 1
    row = overlap._common(truth, raw, raw)
    assert row["shared_loss"] == row["t_loss"] == 101
    assert row["top1_n"] == row["top1_shared_loss"] == 2
    empty = overlap._common(truth[:2], raw[:, :2], raw[:, :2])
    overlap._add_rates({"classes": {"CD": empty}, "cd_dx": {}})
    assert empty["t_rate"] is empty["shared_loss_fraction"] is empty["top1_shared_fraction"] is None


def test_cd_credits_are_split_pair_by_pair_including_half_repairs():
    # Relative to T, each arm makes a full repair, two half repairs,
    # a full new inversion and two half errors. Their overlap is only partial.
    truth = np.array([True] + [False] * 6)
    scores = np.array([[0, 1, 1, 0, -1, -1, 0],
                       [0, -1, 0, -1, 1, 0, 1],
                       [0, 0, -1, 1, 0, 1, -1]])
    row = overlap._dx(truth, scores)
    overlap._add_rates({"classes": {}, "cd_dx": {"all": row}})
    assert row["t_loss"] == row["D_loss"] == row["X_loss"] == 3
    for kind in ("fixed", "introduced"):
        assert row["D_" + kind] == row["X_" + kind] == 2
        assert row["both_" + kind] == row["D_only_" + kind] == row["X_only_" + kind] == 1
    assert row["D_only_fixed_fraction"] == row["X_only_fixed_fraction"] == 0.5


def _fake_oof(tmp_path):
    rng = np.random.default_rng(42)
    # Full CD and CD_other have different memberships on both sides.
    tags = ["NORM", "MI", "STTC", "CD", "HYP", "CD HYP", "NORM CD", "NORM CD HYP", "MI CD"]
    y = np.array([[name in tag.split() for name in SUPERCLASS_NAMES] for tag in tags])
    fold = np.tile(np.arange(5), len(y))
    y = np.repeat(y, 5, axis=0)
    data = {}
    for name in ("T", "A", "B", "E", "C", "D", "X"):
        (tmp_path / name).mkdir()
        # Large offsets would contaminate an accidentally pooled raw AUROC.
        raw = rng.integers(-2, 3, size=y.shape) + 50.0 * fold[:, None]
        prob = rng.integers(0, 3, size=y.shape) / 2
        data[name] = (raw, prob)
        for i in range(5):
            np.savez(tmp_path / name / f"{i}.npz", scores=raw[fold == i], prob=prob[fold == i])
    return y, fold, data


def test_cli_respects_folds_excludes_x_and_refuses_overwrite(tmp_path, monkeypatch):
    y, fold, data = _fake_oof(tmp_path)
    monkeypatch.setattr(overlap, "index", lambda: (y, fold))
    monkeypatch.setattr(overlap, "OOF", tmp_path)
    monkeypatch.setattr(overlap, "PUBLIC", tmp_path)
    names = ["A", "B", "E", "C", "D", "X"]
    overlap.main(names)
    path = tmp_path / "overlap_grouped.json"
    saved = path.read_bytes()
    result = json.loads(saved)
    with pytest.raises(FileExistsError):
        overlap.main(names)
    assert path.read_bytes() == saved
    assert result["n"] == len(y)
    assert result["new_arms"] == names[:-1]
    assert result["models"] == ["T", *names]
    exclude_x = overlap.summarize(y, fold, names[:-1], tmp_path)
    assert exclude_x["classes"] == result["classes"] and not exclude_x["cd_dx"]
    assert result["cd_dx"]["all"]["pairs"] == 5 * 5 * 4
    assert result["cd_dx"]["CD_other"]["pairs"] == 5 * 2 * 3
    for c, label in enumerate(SUPERCLASS_NAMES):
        row = result["classes"][label]
        pairs = [(p, n) for p, n in product(np.flatnonzero(y[:, c]), np.flatnonzero(~y[:, c]))
                 if fold[p] == fold[n]]
        assert row["pairs"] == len(pairs) < row["positive"] * row["negative"]
        costs = []
        errors = []
        for name in ["T", *names[:-1]]:
            raw, prob = data[name]
            costs.append([1 if raw[p, c] < raw[n, c] else 0.5 if raw[p, c] == raw[n, c] else 0
                          for p, n in pairs])
            errors.append((prob[:, c] > 0.5) != y[:, c])
        common, wrong = np.min(costs, axis=0), np.all(errors, axis=0)
        assert row["t_loss"] == sum(costs[0])
        assert row["shared_loss"] == common.sum()
        assert row["shared_inversions"] == (common == 1).sum()
        assert row["shared_fn"] == (wrong & y[:, c]).sum()
        assert row["shared_fp"] == (wrong & ~y[:, c]).sum()
        assert row["top1_shared_loss"] == sum(f["classes"][label]["top1_shared_loss"]
                                                for f in result["folds"])


@pytest.mark.parametrize("arms", [[], ["X"], ["T", "A"], ["A", "A"], ["../C"]])
def test_reject_invalid_arm_sets(arms, tmp_path):
    with pytest.raises(ValueError, match="arms"):
        overlap.summarize(None, None, arms, tmp_path)


def test_reject_bad_cache_shapes_and_probabilities(tmp_path):
    y, fold, _ = _fake_oof(tmp_path)
    with pytest.raises(ValueError, match="folds"):
        overlap.summarize(y, fold * 0, ["A"], tmp_path)
    for invalid in (np.zeros((8, 5)), np.full((9, 5), np.nan), np.full((9, 5), 1.1)):
        np.savez(tmp_path / "A/0.npz", scores=np.zeros((9, 5)), prob=invalid)
        with pytest.raises(ValueError, match="predictions"):
            overlap.summarize(y, fold, ["A"], tmp_path)
