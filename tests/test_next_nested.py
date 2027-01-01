import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from scripts.next_hl import nested
from scripts.next_hl.blocks import WIDTH, extract, inference
from harness.evaluate_policy import _compile, _modules


def test_schur_path_matches_full_block_solve_with_constant():
    nested.audit_heads()
    rng = np.random.default_rng(20)
    x, z = rng.normal(size=(89, 11)), rng.normal(size=(89, 7))
    z[:, -1] = 17.7
    y = rng.integers(0, 2, (89, 5))
    fitted = nested.models(x, y, {"A": z}, True)
    z0 = (z[:, :-1] - z[:, :-1].mean(0)) * 0.1 / z[:, :-1].std(0)
    for name in ("A", "T"):
        for (lam, mult), (coef, bias) in zip(nested.options(name), fitted[name], strict=True):
            a = np.column_stack((x, z0)) if name == "A" else x
            b = np.column_stack((x, z)) if name == "A" else x
            ac = a - a.mean(0)
            penalty = np.full(a.shape[1], lam)
            penalty[x.shape[1]:] *= mult
            w = np.linalg.solve(ac.T @ ac + np.diag(penalty), ac.T @ (y - y.mean(0)))
            np.testing.assert_allclose(b @ coef + bias, ac @ w + y.mean(0), atol=1e-12)
            if name == "A":
                assert np.all(coef[-1] == 0)


def test_macro_auroc_grid_agrees_with_sklearn():
    rng = np.random.default_rng(912)
    y = rng.integers(0, 2, size=(401, 5))
    s = rng.integers(0, 5, size=(6, 401, 5))
    np.testing.assert_allclose(nested.auc_path(s, y), [roc_auc_score(y, each) for each in s])


def test_inner_selection_cannot_see_outer_targets_or_outer_scores(tmp_path, monkeypatch):
    rng = np.random.default_rng(33)
    fold = np.arange(1000) % 5
    y = rng.integers(0, 2, (1000, 5))
    monkeypatch.setattr(nested, "GRID", tmp_path)
    for i in range(1, 5):
        # Deliberate tie. Only the permitted side of this grid exists.
        scores = np.tile(y[fold == i] + rng.normal(size=(200, 5)), (6, 1, 1))
        nested.save(tmp_path / "A" / f"0{i}.npz", **{f"v{i}": scores})
    first = nested.choose("A", 0, fold, y)
    y[fold == 0] = 1 - y[fold == 0]
    second = nested.choose("A", 0, fold, y)
    assert first[0] == second[0] == 5
    for a, b in zip(first[1:], second[1:]):
        np.testing.assert_array_equal(a, b)
    assert nested.choose("A", 0, fold, y, fixed=True)[0] == 4


@pytest.mark.parametrize("letter", list("ABCDX"))
def test_block_builder_is_audited(letter):
    data = extract(letter, np.zeros((2, 12, 5000), dtype=np.float32))
    for name, a in data.items():
        _compile("inference.py", inference(name))
        if name != "X":
            assert a.shape == (2, WIDTH[name])


@pytest.mark.parametrize("name", ["A", "A0", "A1", "B", "B0", "C", "C0", "C1", "D", "D0", "D1"])
def test_block_columns_are_shared_by_all_inference_paths(name):
    x = np.random.default_rng(101).normal(size=(2, 12, 5000)).astype(np.float32)
    with nested.package() as mod:
        d = mod.training.fit_dictionary(x)
    n = 1895 + WIDTH[name]
    with _modules(_compile("inference.py", inference(name))) as mod:
        inf = mod.inference
        model = inf.Predictor(dict(**d, coef=np.zeros((n, 5)), bias=np.zeros(5),
                                   slope=np.ones(5), offset=np.zeros(5)))
        batch = inf.features_batch(x, d)
        assert batch.shape == (2, n)
        for i, row in enumerate(x):
            np.testing.assert_allclose(batch[i], inf.features(row, d), atol=1e-12)
            np.testing.assert_allclose(batch[i], model.observe(row)[0], atol=1e-12)


def test_stale_observations_rejected_before_grid(monkeypatch, tmp_path):
    monkeypatch.setattr(nested, "OBS", tmp_path)
    monkeypatch.setattr(nested, "dictionaries", lambda: {})
    monkeypatch.setattr(nested, "observation_inputs", lambda: {"dictionaries": "new"})
    (tmp_path / "manifest.json").write_text('{"inputs":{"dictionaries":"old"}}')
    with pytest.raises(ValueError, match="mismatch"):
        nested.verify_inputs()
