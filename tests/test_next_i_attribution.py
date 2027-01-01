"""Independent toy checks for the fit-only raw-score decomposition."""

from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.next_hl import i_attribution as audit


def test_centered_block_identity_with_nonzero_prior_and_feature_offsets():
    rng = np.random.default_rng(188)
    train = rng.normal(5., 1., (10, 292))
    valid = rng.normal(-1., 1., (6, 292))
    mean, prior = train.mean(0), rng.random(5)
    heads = []
    for width in (4, 292):
        w = rng.normal(size=(width, 5))
        b = prior - mean[:width] @ w
        heads.append((w, b, valid[:, :width] @ w + b))
    raw, delta, errors = audit._decompose(valid, mean, prior, heads)
    assert max(errors.values()) < 1e-11
    np.testing.assert_allclose(delta.sum(-1), raw[1] - raw[0], atol=1e-11)
    for j, part in enumerate((slice(4), slice(4, 148), slice(148, 292))):
        coeff = heads[1][0][part] - (heads[0][0] if j == 0 else 0)
        np.testing.assert_allclose(delta[:, :, j], (valid - mean)[:, part] @ coeff, atol=1e-11)
    with pytest.raises(ValueError, match="mismatch"):
        audit._decompose(valid, valid.mean(0), prior, heads)
    heads[1][2][3, 4] += .02
    with pytest.raises(ValueError, match="mismatch"):
        audit._decompose(valid, mean, prior, heads)


def test_flips_match_scalar_pair_loop_with_ties_asymmetric_components_and_multiple_batches():
    rng = np.random.default_rng(288)
    totals = {"fixed": [], "introduced": []}
    folds = []
    for n in (5, 67):
        truth = np.arange(n + 4) < n
        raw = rng.integers(-2, 3, size=(2, len(truth))).astype(float)
        terms = rng.integers(-3, 4, size=(len(truth), 3)).astype(float)
        terms[:, 2] = raw[1] - raw[0] - terms[:, :2].sum(1)
        folds.append(audit._fold(truth, raw, terms))
        for p in np.flatnonzero(truth):
            for q in np.flatnonzero(~truth):
                h, i = np.sign(raw[:, p] - raw[:, q])
                if h != i:
                    totals["fixed" if i > h else "introduced"].append(
                        (abs(i - h) / 2, terms[p], terms[q]))
    total = audit._finish(audit._sum_counts(folds))
    assert total["pairs"] == 4 * (5 + 67)
    for key, sign in (("fixed", 1), ("introduced", -1)):
        wt, p, n = map(np.array, zip(*totals[key], strict=True))
        assert set(wt) == {.5, 1.}
        assert total[key]["mass"] == sum(wt)
        for measurement, expected in (("mean_positive_change", p), ("mean_negative_change", n),
                                      ("mean_margin_change", p - n),
                                      ("aligned_fraction", sign * (p - n) > 0)):
            d = total[key][measurement]
            np.testing.assert_allclose([d[k] for k in audit.COMPONENTS],
                                       np.average(expected, axis=0, weights=wt))
            if measurement != "aligned_fraction":
                assert d["total"] == pytest.approx(sum(d[k] for k in audit.COMPONENTS))


def test_empty_directions_are_null_and_inconsistent_components_fail():
    y, raw, delta = np.ones(4, bool), np.zeros((2, 4)), np.zeros((4, 3))
    rows = [audit._fold(a, raw, delta) for a in (y, ~y)]
    result = audit._finish(audit._sum_counts(rows))
    assert result["pairs"] == 0 and result["net_fixed"] == 0
    assert result["fixed"]["mean_margin_change"]["total"] is None
    assert result["introduced"]["aligned_fraction"]["old"] is None
    json.dumps(result, allow_nan=False)
    delta[0, 1] = .1
    with pytest.raises(ValueError, match="components"):
        audit._fold(y, raw, delta)


@pytest.mark.parametrize("field", ["coef", "bias", "scores", "best"])
def test_selected_weight_grid_and_digest_lock(tmp_path, monkeypatch, field):
    name = "Hloop"
    for key in ("GRID", "OOF"):
        monkeypatch.setattr(audit.nested, key, tmp_path / key)
        (tmp_path / key / name).mkdir(parents=True)
    w, b, raw = np.ones((2246, 5)), np.zeros(5), np.ones((3, 5))
    row = dict(fold=2, chosen=[1., 1.], scores_sha256=sha256(raw.astype("<f8").tobytes()).hexdigest())
    np.savez(audit.nested.GRID / name / "2.npz", coef=w[None], bias=b[None], v2=raw[None])
    data = dict(coef=w, bias=b, scores=raw, best=np.array(0))
    path = audit.nested.OOF / name / "2.npz"
    np.savez(path, **data)
    audit._selected(name, 2, row, 3)
    data[field].flat[0] -= 1
    np.savez(path, **data)
    with pytest.raises(ValueError):
        audit._selected(name, 2, row, 3)


def test_published_rows_consistent_at_full_precision():
    result = json.loads((audit.PUBLIC / "i_attribution.json").read_bytes())
    assert len(result["checks"]) == 5
    assert [c["outer"] for c in result["checks"] if c["same_choice"]] == [0]
    for group, net in zip(audit.GROUPS, (-13544, 2485, 991, 9261), strict=True):
        rows = result["groups"][group]
        assert rows["total"]["net_fixed"] == sum(r["net_fixed"] for r in rows["folds"]) == net
        for row in [*rows["folds"], rows["total"]]:
            for key in ("fixed", "introduced"):
                m = row[key]["mean_margin_change"]
                assert m["total"] == pytest.approx(sum(m[k] for k in audit.COMPONENTS), abs=1e-12)
