"""Synthetic checks for the J/K fit-fold audit and its public aggregates."""

from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.next_hl import k_attribution as audit
from scripts.next_hl.split import PUBLIC


def test_morphology_partition_and_original_unit_replay():
    rng = np.random.default_rng(327)
    source = rng.choice(583, 272, replace=False)
    blocks = audit._blocks(source)
    columns = [np.arange(2534)[col] for col in blocks]
    assert [len(c) for c in columns] == [272, 311, 768, 272, 272, 351, 144, 144]
    np.testing.assert_array_equal(columns[0], source)
    np.testing.assert_array_equal(np.sort(np.concatenate(columns)), np.arange(2534))
    for bad in (np.zeros(272, int), source[:-1], source + 583, source.astype(float)):
        with pytest.raises(ValueError, match="source"):
            audit._blocks(bad)

    x = rng.normal(1., .3, (7, 2534))
    mu, prior = rng.normal(size=2534), rng.random(5)
    heads = []
    for _ in range(2):
        w = rng.normal(0., .01, (2534, 5))
        b = prior - mu @ w
        heads.append((w, b, x @ w + b))
    raw, parts, errors = audit._decompose(x, mu, prior, heads, blocks)
    assert max(errors.values()) < 1e-12
    for j in range(2):
        for k, col in enumerate(columns):
            expected = (x - mu)[:, col] @ heads[j][0][col]
            np.testing.assert_allclose(parts[j, ..., k], expected, atol=1e-12)
    np.testing.assert_allclose(parts.sum(-1) + prior, raw, atol=1e-12)
    with pytest.raises(ValueError, match="mismatch"):
        audit._decompose(x, x.mean(0), prior, heads, blocks)
    heads[0][2][0, 1] += .01
    with pytest.raises(ValueError, match="mismatch"):
        audit._decompose(x, mu, prior, heads, blocks)


def test_tied_pairs_including_shared_half_losses_across_batches_and_folds():
    rng = np.random.default_rng(174)
    expected = {key: [] for key in audit.CELLS}
    folds = []
    for n in (5, 67):
        labels = np.arange(n + 4) < n
        raw = rng.integers(-2, 3, size=(2, len(labels))).astype(float)
        parts = rng.integers(-3, 4, size=(*raw.shape, 8)).astype(float)
        parts[..., 7] = raw - parts[..., :7].sum(-1)
        folds.append(audit._fold(labels, raw, parts))
        for p in np.flatnonzero(labels):
            for q in np.flatnonzero(~labels):
                a, b = (1 - np.sign(raw[:, p] - raw[:, q])) / 2
                for key, w in (("fixed", a - b), ("introduced", b - a), ("shared", min(a, b))):
                    if w > 0:
                        expected[key].append((w, parts[:, p], parts[:, q]))
    result = audit._finish(audit._sum_counts(folds))
    assert result["pairs"] == 4 * 72
    for key in audit.CELLS:
        cell = result[key]
        w, pos, neg = map(np.array, zip(*expected[key], strict=True))
        assert set(w) == {.5, 1.}
        assert cell["mass"] == sum(w)
        j, k = (pos - neg).transpose(1, 0, 2)
        for field, terms in (("mean_J_margin", j), ("mean_K_margin", k),
                             ("mean_margin_change", k - j),
                             ("mean_positive_change", pos[:, 1] - pos[:, 0]),
                             ("mean_negative_change", neg[:, 1] - neg[:, 0])):
            m = cell[field]
            avg = np.average(terms, weights=w, axis=0)
            np.testing.assert_allclose([m[label] for label in audit.COMPONENTS], avg)
            assert m["morphology"] == pytest.approx(sum(avg[:2]))
            assert m["total"] == pytest.approx(sum(avg))
        for model, margins in (("J", j), ("K", k), ("delta", k - j)):
            for label, idx in (("odd", 3), ("even", 4)):
                src, response = margins[:, 0], margins[:, idx]
                balance = cell["source_balance"][model][label]
                assert balance["same"] == pytest.approx(np.average(src * response > 0, weights=w))
                assert balance["opposite"] == pytest.approx(np.average(src * response < 0, weights=w))
                cancellation = 1 - sum(w * abs(src + response)) / sum(w * (abs(src) + abs(response)))
                assert balance["cancellation"] == pytest.approx(cancellation)


def test_empty_and_unchanged_directions_and_invalid_components():
    truth = np.array([True, False])
    raw, parts = np.zeros((2, 2)), np.zeros((2, 2, 8))
    result = audit._finish(audit._fold(truth, raw, parts))
    assert result["shared"]["mass"] == .5
    assert result["shared"]["source_balance"]["K"]["odd"] == {
        "same": 0., "opposite": 0., "cancellation": None}
    assert result["fixed"]["mean_margin_change"]["total"] is None
    assert audit._finish(audit._fold(~truth & truth, raw, parts))["pairs"] == 0
    json.dumps(result, allow_nan=False)
    parts[0, 1, 0] = .5
    with pytest.raises(ValueError, match="components"):
        audit._fold(truth, raw, parts)


def test_selected_requires_published_scores_and_same_grid_entry(tmp_path, monkeypatch):
    for attr in ("GRID", "OOF"):
        monkeypatch.setattr(audit.nested, attr, tmp_path / attr)
        (tmp_path / attr / "K").mkdir(parents=True)
    slot = audit.constraint.GRID.index((10., 10.))
    w, b, raw = np.ones((2534, 5)), np.zeros(5), np.ones((3, 5))
    row = dict(fold=2, chosen=[10, 10], scores_sha256=sha256(raw.astype("<f8").tobytes()).hexdigest())
    grid = {k: np.stack([a] * (slot + 1)) for k, a in (("coef", w), ("bias", b), ("v2", raw))}
    np.savez(audit.nested.GRID / "K/2.npz", **grid)
    path = audit.nested.OOF / "K/2.npz"
    np.savez(path, best=slot, coef=w, bias=b, scores=raw)
    audit._selected("K", 2, row, 3)
    with pytest.raises(ValueError, match="selection"):
        audit._selected("K", 2, row | {"scores_sha256": ""}, 3)
    w[0, 0] = 0.
    np.savez(path, best=slot, coef=w, bias=b, scores=raw)
    with pytest.raises(ValueError, match="grid"):
        audit._selected("K", 2, row, 3)


def test_published_decomposition_and_unchanged_controls():
    result = json.loads((PUBLIC / "k_attribution.json").read_bytes())
    assert result["held_out_fit_records"] == 17072
    assert sum(result["component_widths"].values()) == 2534
    assert len(result["checks"]) == 5
    for check in result["checks"]:
        errors = check["max_abs_error"]
        assert max(errors.values()) < 1e-7
        assert errors["control_raw"] == errors["control_coef"] == 0.
        assert check["shrinkage"]["MI"]["score_sd_ratio"]["total"] == 1.
    for key, net in dict(MI_only=0, STTC_MI=1116, HYP_CD=228, HYP_no_STTC=8456).items():
        group = result["groups"][key]
        assert group["total"]["net_fixed"] == sum(r["net_fixed"] for r in group["folds"]) == net
        for row in [*group["folds"], group["total"]]:
            assert row["J_loss"] == row["fixed"]["mass"] + row["shared"]["mass"]
            assert row["K_loss"] == row["introduced"]["mass"] + row["shared"]["mass"]
            for direction in audit.CELLS:
                cell = row[direction]
                if cell["mass"]:
                    m = cell["mean_margin_change"]
                    assert m["total"] == pytest.approx(sum(m[k] for k in audit.COMPONENTS), abs=1e-12)
