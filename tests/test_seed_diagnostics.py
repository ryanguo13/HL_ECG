"""Small synthetic saved runs exercising the complete replay and report path."""

from hashlib import sha256
import json

import numpy as np
import pytest

from harness.audit_rules import PolicyViolation
from harness.metrics import compute_thresholded_metrics
from policies.interface import CLASSES
from scripts import seed_diagnostics as diag


SOURCE = b"""
import numpy as np
FEATURE_NAMES = ("feature_A", "feature<B>")

class Predictor:
    def __init__(self, artifact):
        self.offset = artifact["offset"]

    def predict_proba(self, x):
        assert x.base is None and not x.flags.writeable
        return x[0, :5] + self.offset

    def observe(self, x):
        assert x.base is None and not x.flags.writeable
        leads = np.arange(12)
        gates = {"flat": leads == 0, "extreme": leads == 1, "clipped": leads == 2,
                 "limb_residual_mv": np.zeros(12), "weight": (leads > 1).astype(float)}
        return x[1, :2], x[0, :5] - 0.5, gates
"""


class SyntheticVault:
    def __init__(self):
        self.calls = []
        self.y = np.repeat([[1], [0], [1], [0], [1], [0], [1], [0]], 5, axis=1)
        self.x = np.zeros((len(self.y), 12, 5000))
        self.x[:, 0, :5] = np.array([.1, .12, .8, .97, .93, .5, .3, .6])[:, None]
        # With fit scaling, #1 is closest to #0 even though #5 has smaller
        # raw Euclidean distance. Record #5 is exactly on the threshold.
        self.x[:, 1, :2] = [[0, 0], [10, 0], [0, 1], [0, 3],
                            [0, 1.9], [0, 2.7], [1, 1], [5, 1]]

    def load(self, split):
        assert split == "dev"
        self.calls.append(split)
        return self.x, self.y


@pytest.fixture
def saved(tmp_path, monkeypatch):
    vault = SyntheticVault()
    monkeypatch.setattr(diag, "DataVault", lambda: vault)
    monkeypatch.setattr(diag, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(diag, "OUTPUT", tmp_path / "report")
    root = diag.CACHE / "seed"
    root.mkdir(parents=True)
    y, p, t = vault.y, vault.x[:, 0, :5], np.full(5, .5)
    (root / "inference.py").write_bytes(SOURCE)
    np.savez(root / "weights.npz", offset=np.zeros(5))
    np.savez(root / "fit_diagnostics.npz", feature_mean=[1., 0.], feature_scale=[100., 1.])
    np.savez(root / "dev.npz", y=y, p=p)
    np.save(root / "thresholds.npy", t)
    summary = {
        "split": "dev", "n": len(y), "classes": list(CLASSES),
        "weights_sha256": sha256((root / "weights.npz").read_bytes()).hexdigest(),
        "inference_sha256": sha256(SOURCE).hexdigest(),
        "metrics": {"at_val_tuned": compute_thresholded_metrics(y, p, t)},
    }
    (root / "summary.json").write_text(json.dumps(summary))
    return root, vault


def test_cli_replays_paired_errors_and_keeps_only_observations(saved):
    _, vault = saved
    diag.main(["seed"])
    assert vault.calls == ["dev"]
    ledger = (diag.OUTPUT / "program_ledger.json").read_text(encoding="utf-8")
    html = (diag.OUTPUT / "diagnostics.html").read_text(encoding="utf-8")
    data = json.loads(ledger)
    assert len(data["cases"]) == 10
    assert data["thresholds"] == [.5] * 5
    for label, m in data["per_class"].items():
        assert [m[k] for k in ("tn", "fp", "fn", "tp")] == [2, 2, 2, 2]
        assert f'id="{label}-FN"' in html and f'id="{label}-FP"' in html
    fn, fp = data["cases"][:2]
    assert (fn["error_index"], fn["control"]["dev_index"], fn["reference"]["dev_index"]) == (0, 1, 2)
    assert (fp["error_index"], fp["control"]["dev_index"], fp["reference"]["dev_index"]) == (3, 4, 5)
    assert fn["control"]["distance"] == pytest.approx(.1 / np.sqrt(2))
    assert fn["control"]["probability_gap"] == pytest.approx(.02)
    assert fn["hypothesis"] == "观察量缺失" and fp["hypothesis"] == "判别器混淆"
    assert fn["largest_feature_gaps"][0]["error_z"] == -.01
    assert data["records"]["5"]["predicted"] == [0] * 5
    assert data["records"]["0"]["quality"]["flat"] == [True] + [False] * 11
    assert data["records"]["0"]["raw_scores"] == [-.4] * 5
    assert data["records"]["1"]["probabilities"] == [.12] * 5
    assert set(data["records"]) == set("012345")
    assert "<svg " in html and "feature&lt;B&gt;" in html
    assert all(t not in html + ledger for t in ("<script", "http://", "https://", "patient_id",
                                                "filename_hr", "waveform", "x_12x5000"))
    assert diag.render_html(data) == html


@pytest.mark.parametrize("tamper, expected", [
    ("labels", "labels differ"), ("probabilities", "replay mismatch"),
    ("threshold", "confusion counts"), ("source", "digest"), ("parameters", "digest"),
    ("scales", "normalization"), ("split", "dev run"),
])
def test_divergent_run_is_not_reported(saved, tamper, expected):
    root, vault = saved
    if tamper == "labels":
        vault.y = vault.y[::-1]
    elif tamper == "probabilities":
        vault.x[[0, 2]] = vault.x[[2, 0]]  # same labels, different observations
    elif tamper == "threshold":
        np.save(root / "thresholds.npy", np.full(5, .51))
    elif tamper == "source":
        (root / "inference.py").write_bytes(SOURCE + b"\n")
    elif tamper == "parameters":
        np.savez(root / "weights.npz", offset=np.ones(5))
    elif tamper == "scales":
        np.savez(root / "fit_diagnostics.npz", feature_mean=[0., 0.], feature_scale=[0., 1.])
    elif tamper == "split":
        summary = root / "summary.json"
        summary.write_text(summary.read_text().replace('"dev"', '"test"'))
    with pytest.raises(ValueError, match=expected):
        diag.main(["seed"])
    assert not diag.OUTPUT.exists()


def test_replay_cannot_execute_unapproved_source_or_traverse_cache(saved):
    root, vault = saved
    source = b"import pathlib"
    (root / "inference.py").write_bytes(source)
    summary = root / "summary.json"
    summary.write_text(summary.read_text().replace(sha256(SOURCE).hexdigest(), sha256(source).hexdigest()))
    with pytest.raises(PolicyViolation):
        diag.build_ledger("seed")
    with pytest.raises(ValueError, match="plain"):
        diag.build_ledger("../seed")
    assert vault.calls == []


def test_insufficient_evidence_and_missing_groups_are_explicit():
    z = np.array([[0.], [1.]])
    y, p = np.ones((2, 1)), np.array([[.3], [.3]])
    args = (y, p, p > .5, p, z, ["test"])
    fn, fp = (diag._pair(0, kind, *args) for kind in ("FN", "FP"))
    assert fn["error_index"] == 0 and fn["control"] is None
    assert fn["hypothesis"] == "证据不足" and "缺少" in diag._card(fn, {})
    assert fp["error_index"] is None and "没有" in diag._card(fp, {})
    assert diag._hypothesis({"probability_gap": .4}, {"probability_gap": .1})[0] == "证据不足"
