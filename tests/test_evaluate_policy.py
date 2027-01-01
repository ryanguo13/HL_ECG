from hashlib import sha256
from io import BytesIO
import sys

import numpy as np
import pytest

from harness import evaluate_policy as evaluator, seal
from harness.audit_rules import PolicyViolation
from policies.interface import CLASSES


TRAIN = """
import numpy as np
from .inference import Predictor

def fit(x, y):
    assert x.shape == (6, 12, 5000)
    assert not x.flags.writeable and not y.flags.writeable
    return {"scale": np.array(x[:, 0, 0].mean())}

def fit_diagnostics():
    return {"fit_count": np.array(6)}
"""

INFER = """
import numpy as np

class Predictor:
    def __init__(self, artifact):
        self.scale = artifact["scale"]
        assert not self.scale.flags.writeable

    def predict_proba(self, x):
        assert x.shape == (12, 5000) and x.base is None
        assert not x.flags.writeable
        return np.full(5, x[0, 0] / self.scale, dtype=np.float64)
"""


class SyntheticVault:
    def __init__(self):
        self.calls = []

    def load(self, split):
        self.calls.append(split)
        assert split in ("fit", "dev")
        n = 6 if split == "fit" else 4
        x = np.zeros((n, 12, 5000), dtype=np.float32)
        x[:, 0, 0] = 4 if split == "fit" else np.arange(n)
        return x, np.repeat((np.arange(n) >= 2)[:, None], 5, axis=1).astype(int)


@pytest.fixture
def policy(tmp_path):
    (tmp_path / "training.py").write_text(TRAIN, encoding="utf-8")
    (tmp_path / "inference.py").write_text(INFER, encoding="utf-8")
    # Untrusted package initialization must never run.
    (tmp_path / "__init__.py").write_text("raise RuntimeError", encoding="utf-8")
    return tmp_path


def test_fit_reload_predict_pairing_and_byte_count(policy):
    vault = SyntheticVault()
    run = evaluator.evaluate_dev(policy, vault=vault)
    assert vault.calls == ["fit", "dev"]
    assert run.summary["classes"] == list(CLASSES)
    np.testing.assert_array_equal(run.probabilities[:, 0], [0, 0.25, 0.5, 0.75])
    assert run.summary["metrics"]["threshold_free"]["macro_auroc"] == 1
    assert run.summary["metrics"]["at_val_tuned"]["f1_macro"] == 1
    assert run.summary["cpu_p95_ms"] > 0
    assert run.fit_diagnostics["fit_count"] == 6
    with np.load(BytesIO(run.weights), allow_pickle=False) as weights:
        assert weights.files == ["scale"] and weights["scale"] == 4
    assert run.summary["deployment_bytes"] == (
        (policy / "inference.py").stat().st_size + len(run.weights)
        + len(evaluator._npy(run.thresholds))
    )
    assert run.weights == evaluator.evaluate_dev(policy, vault=SyntheticVault()).weights
    assert "_hl_candidate.inference" not in sys.modules


@pytest.mark.parametrize("expr", [
    "np.zeros(4)", "np.full(5, np.nan)", "np.full(5, 1.01)", "np.full(5, -0.01)",
    "np.ones((1, 5))", "np.ones(5, dtype=int)", "[0.2] * 5",
])
def test_bad_probabilities(policy, expr):
    (policy / "inference.py").write_text(INFER.split("return np.full")[0] + "return " + expr)
    with pytest.raises(PolicyViolation, match="probabilities"):
        evaluator.evaluate_dev(policy, vault=SyntheticVault())


def test_stateful_inference_fails_reverse_pass(policy):
    code = INFER.replace("return np.full", "self.scale = self.scale + 1\n        return np.full")
    (policy / "inference.py").write_text(code)
    with pytest.raises(PolicyViolation, match="order-dependent"):
        evaluator.evaluate_dev(policy, vault=SyntheticVault())


@pytest.mark.parametrize("file", ["inference.py", "training.py"])
def test_audit_precedes_loading_any_split(policy, file):
    (policy / file).write_text("import torch.nn as layers")
    vault = SyntheticVault()
    with pytest.raises(PolicyViolation):
        evaluator.evaluate_dev(policy, vault=vault)
    assert vault.calls == []


@pytest.mark.parametrize("expr", ["np.array([np.nan])", "np.array([None])", "42"])
def test_invalid_artifact_never_reaches_dev(policy, expr):
    (policy / "training.py").write_text(TRAIN.replace("np.array(x[:, 0, 0].mean())", expr))
    vault = SyntheticVault()
    with pytest.raises(PolicyViolation):
        evaluator.evaluate_dev(policy, vault=vault)
    assert vault.calls == ["fit"]
    assert "_hl_candidate" not in sys.modules


def test_no_real_seal_or_vault_needed_for_negative_test(monkeypatch, tmp_path):
    monkeypatch.setattr(seal, "SELECTED", tmp_path)
    monkeypatch.setattr(evaluator, "DataVault", lambda: pytest.fail("must reject first"))
    with pytest.raises(PermissionError):
        evaluator.evaluate_frozen()


def test_frozen_uses_only_sealed_bytes_and_never_tunes(monkeypatch, tmp_path):
    root = tmp_path / "selected"
    monkeypatch.setattr(seal, "SELECTED", root)
    (root / "choice").mkdir(parents=True)
    payload = [b"synthetic", INFER.encode(), evaluator._pack({"scale": np.array(4.)}),
               evaluator._npy(np.full(5, 0.75))]
    for name, data in zip(seal.PAYLOAD, payload, strict=True):
        (root / name).write_bytes(data)
    (root / "seal.sha256").write_bytes("".join(
        f"{sha256(data).hexdigest()}  {name}\n"
        for name, data in zip(seal.PAYLOAD, payload, strict=True)
    ).encode())

    class FinalVault:
        def load_test_once(self, *, expected_digest):
            seal.claim_test_once(expected_digest)
            return SyntheticVault().load("dev")

    monkeypatch.setattr(evaluator, "DataVault", FinalVault)
    monkeypatch.setattr(evaluator, "tune_thresholds_f1", lambda *a: pytest.fail("test tuning"))
    run = evaluator.evaluate_frozen()
    assert run.summary["split"] == "test"
    assert run.summary["seal_digest"] == seal.require_seal()
    assert run.summary["metrics"]["at_val_tuned"]["f1_macro"] == 0
    with pytest.raises(PermissionError, match="claimed"):
        evaluator.evaluate_frozen()
