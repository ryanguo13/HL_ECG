"""Exercise the round ledger on isolated, synthetic dev records and policies."""

from hashlib import sha256
import json

import numpy as np
import pytest

from policies.interface import CLASSES
from scripts import round_replay as rr
from scripts.family_summary import Run


def test_parent_neighbors_do_not_replace_program_ledger(tmp_path, monkeypatch):
    parent = tmp_path / "arena" / "Y"
    parent.mkdir(parents=True)
    prior = parent / "program_ledger.json"
    prior.write_text("existing", encoding="utf-8")
    report = {"weights_sha256": "w", "inference_sha256": "i"}
    run = Run(report, None, None, np.ones(5))
    monkeypatch.setattr(rr, "ROOT", tmp_path)
    monkeypatch.setattr(rr, "checked_run", lambda root, name: run)
    record = {**report, "thresholds": [0.] * 5}
    monkeypatch.setattr(rr.diag, "build_ledger", lambda name: record)
    with pytest.raises(ValueError, match="changed"):
        rr.neighbors("Y")
    record["thresholds"] = [1.] * 5
    path = rr.neighbors("Y")
    assert path.name == "neighbors.json" and json.loads(path.read_text()) == record
    assert prior.read_text() == "existing"
    with pytest.raises(FileExistsError):
        rr.neighbors("Y")


SOURCE = """
import numpy as np
FEATURE_NAMES = {names!r}

class Predictor:
    def __init__(self, artifact):
        self.coef = artifact["coef"]
        self.bias = artifact["bias"]

    def observe(self, x):
        assert x.base is None and not x.flags.writeable
        assert x[1, 0] == 1  # unselected records must never reach the model
        z = x[0, :len(FEATURE_NAMES)].copy()
        {edit}
        gates = dict.fromkeys(("flat", "extreme", "clipped", "limb_residual_mv", "weight"), np.zeros(12))
        return z, z @ self.coef + self.bias, gates

    def predict_proba(self, x):
        return self.observe(x)[1]
"""


class _Vault:
    def __init__(self):
        self.calls = []
        self.x = np.zeros((6, 12, 5000))
        self.x[[0, 2, 4], 1, 0] = 1
        self.x[0, 0, 0], self.x[4, 0, 0] = 1.5, 1
        self.x[2, 0, 2:8] = 1
        self.y = np.repeat([[1], [0], [1], [0], [0], [1]], 5, axis=1)

    def load(self, split):
        assert split == "dev"
        self.calls.append(split)
        return self.x, self.y


@pytest.fixture
def runs(tmp_path, monkeypatch):
    vault = _Vault()
    monkeypatch.setattr(rr, "ROOT", tmp_path)
    monkeypatch.setattr(rr.diag, "CACHE", tmp_path / "synthetic")
    registered = {}
    monkeypatch.setattr(rr, "checked_run", lambda root, name: registered[name])

    def save(name, *, extra=False, rename=False, edit=""):
        run = rr.diag.CACHE / name
        run.mkdir(parents=True)
        (tmp_path / "arena" / name).mkdir(parents=True)
        names = ("a", "b" if not rename else "wrong")
        coefficients = [.25, 0]
        if extra:
            names += tuple(f"g{k}" for k in range(6))
            coefficients = [.125, 0, 1 / 256, 6 / 256, -4 / 256, 3 / 256, -2 / 256, 5 / 256]
        coef = np.repeat(np.array(coefficients)[:, None], 5, axis=1)
        bias = np.full(5, .5 if extra else .25)
        code = SOURCE.format(names=names, edit=edit).encode()
        (run / "inference.py").write_bytes(code)
        np.savez(run / "weights.npz", coef=coef, bias=bias)
        np.savez(run / "fit_diagnostics.npz", feature_mean=np.zeros(len(names)), feature_scale=np.ones(len(names)))
        p = vault.x[:, 0, :len(names)] @ coef + bias
        t = np.full(5, .55 if extra else .5)
        np.save(run / "thresholds.npy", t)
        np.savez(run / "dev.npz", y=vault.y, p=p)
        report = {
            "split": "dev", "n": len(p), "classes": list(CLASSES),
            "inference_sha256": sha256(code).hexdigest(),
            "weights_sha256": sha256((run / "weights.npz").read_bytes()).hexdigest(),
            "dev_probability_sha256": sha256(p.astype("<f8").tobytes()).hexdigest(),
        }
        (run / "summary.json").write_text(json.dumps(report), encoding="utf-8")
        registered[name] = Run(report, vault.y.copy(), p, t)

    save("parent")
    save("slim")
    save("child", extra=True)
    parent = registered["parent"]
    data = {
        **parent.report, "run": "parent", "fold": 9, "index_base": 0, "feature_count": 2,
        "thresholds": parent.thresholds.tolist(),
        "cases": [{"class": "STTC", "kind": "FN", "error_index": 2,
                   "control": {"dev_index": 4}, "reference": {"dev_index": 0}},
                  {"class": "CD", "kind": "FP", "error_index": None}],
        "records": {str(i): {"truth": vault.y[i].tolist(), "raw_scores": parent.p[i].tolist(),
                             "probabilities": parent.p[i].tolist()} for i in (4, 0, 2)},
    }
    ledger = tmp_path / "cases.json"
    ledger.write_text(json.dumps(data), encoding="utf-8")
    return ledger, vault, registered, save


def test_joint_gap_and_equal_width_with_one_selected_replay(runs):
    ledger, vault, _, _ = runs
    child, slim = rr.replay("parent", ledger, ["child", "slim"], vault=vault)
    assert vault.calls == ["dev"]
    result = json.loads(child.read_bytes())
    assert result["source_ledger_sha256"] == sha256(ledger.read_bytes()).hexdigest()
    assert result["parent_feature_count"] == 2 and result["feature_count"] == 8
    assert set(result["records"]) == {"0", "2", "4"}
    example = result["records"]["2"]
    assert example["parent_raw_scores"] == example["parent_probabilities"] == [.25] * 5
    assert example["raw_scores"] == example["probabilities"] == [.5 + 9 / 256] * 5
    pair, absent = result["pairs"]
    assert absent["error_index"] is None and "raw_gap" not in absent
    assert pair["parent_raw_gap"] == -.25 and pair["parent_block_gap"] == -.125
    assert pair["added_block_gap"] == 9 / 256
    assert pair["raw_gap"] == -.125 + 9 / 256
    assert [t["feature"] for t in pair["largest_added_terms"]] == ["g1", "g5", "g2", "g3", "g4"]
    assert not pair["error_fixed"] and pair["control_lost"]
    assert pair["tuned"] == {"error": "both_wrong", "control": "loss", "reference": "both_correct"}
    assert pair["fixed_05"]["error"] == "win"
    equal = json.loads(slim.read_bytes())["pairs"][0]
    assert equal["added_block_gap"] == 0 and equal["largest_added_terms"] == []
    assert equal["parent_block_gap"] == equal["raw_gap"] == equal["parent_raw_gap"]
    with pytest.raises(FileExistsError):
        rr.replay("parent", ledger, ["child"], vault=vault)
    assert vault.calls == ["dev"] and json.loads(child.read_bytes()) == result


def test_seed_roles_do_not_override_parent_width_or_transitions(runs):
    ledger, vault, _, _ = runs
    data = json.loads(ledger.read_bytes())
    data.update(run="seed_v0", feature_count=1)
    data["cases"][0].update(kind="FP", error_index=4, control={"dev_index": 2}, reference=None)
    ledger.write_text(json.dumps(data), encoding="utf-8")
    path, = rr.replay("parent", ledger, ["child"], vault=vault)
    result = json.loads(path.read_bytes())
    assert result["source_run"] == "seed_v0" and result["parent_feature_count"] == 2
    assert result["pairs"][0]["tuned"]["error"] == "loss"
    assert result["pairs"][0]["parent_block_gap"] == .125


@pytest.mark.parametrize(("edit", "rename", "message"), [
    ("", True, "feature names"),
    ("z[1] = 1", False, "parent feature mismatch"),
    ("z[0] += .01", False, "Probability replay mismatch"),
])
def test_reject_mismatches_before_publishing_any_child(runs, edit, rename, message):
    ledger, vault, _, save = runs
    save("bad", extra=True, edit=edit, rename=rename)
    with pytest.raises(ValueError, match=message):
        rr.replay("parent", ledger, ["child", "bad"], vault=vault)
    assert not list((rr.ROOT / "arena").glob("*/program_ledger.json"))


@pytest.mark.parametrize("fault", ["registration", "truth", "parent_score", "missing", "negative"])
def test_reject_inconsistent_inputs(runs, fault):
    ledger, vault, registered, _ = runs
    data = json.loads(ledger.read_bytes())
    if fault == "registration":
        registered["child"].report["weights_sha256"] = "changed"
    elif fault == "truth":
        data["records"]["0"]["truth"][0] = 0
    elif fault == "parent_score":
        data["records"]["2"]["raw_scores"][0] += 1
    elif fault == "missing":
        data["cases"][0]["reference"]["dev_index"] = 1
    else:
        data["records"]["-2"] = data["records"]["4"]
    ledger.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        rr.replay("parent", ledger, ["child"], vault=vault)
    assert not (rr.ROOT / "arena" / "child" / "program_ledger.json").exists()
