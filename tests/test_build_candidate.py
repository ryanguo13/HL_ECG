from pathlib import Path
import shutil

import numpy as np
import pytest

from harness import evaluate_policy as evaluator
from harness.audit_rules import PolicyViolation
from scripts.build_candidate import build, sources


@pytest.fixture
def example(tmp_path):
    original = Path(__file__).resolve().parents[1] / "policies/seed_v0"
    seed = tmp_path / "policies/seed_v0"
    seed.mkdir(parents=True)
    for name in ("inference.py", "training.py"):
        shutil.copyfile(original / name, seed / name)
    family = tmp_path / "policies/candidates/F2"
    family.mkdir(parents=True)
    (family / "extension.py").write_text('''
INCLUDE_OUTLIER = True
EXTRA_NAMES = ("min", "max") if INCLUDE_OUTLIER else ("min",)

def extra_features(x):
    return np.array([x.min(), x.max()])[:len(EXTRA_NAMES)]
''', encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("prune", [False, True])
def test_composed_training_and_inference_match(example, prune):
    path = build("F2", prune, root=example)
    assert sorted(p.name for p in path.iterdir()) == ["inference.py", "training.py"]
    with pytest.raises(FileExistsError):
        build("F2", prune, root=example)
    code = evaluator._compile("inference.py", (path / "inference.py").read_bytes())
    x = np.random.default_rng(11).normal(size=(3, 12, 5000)).astype("float32")
    with evaluator._modules(code) as package:
        inference = package.inference
        matrix = inference.features_batch(x)
        single = inference.features(x[1])
    assert matrix.shape == (3, 295 if prune else 296)
    np.testing.assert_array_equal(matrix[1], single)
    np.testing.assert_array_equal(matrix[:, 294], x.min(axis=(1, 2)))
    if not prune:
        np.testing.assert_array_equal(matrix[:, 295], x.max(axis=(1, 2)))


def test_unapproved_extension_rejected_before_materialization(example):
    path = example / "policies/candidates/F2/extension.py"
    path.write_text("import torch.nn")
    with pytest.raises(PolicyViolation):
        sources("F2", root=example)
    with pytest.raises(ValueError):
        sources("F2", prune=True, root=example)
