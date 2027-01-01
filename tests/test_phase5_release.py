"""Public release checks that never load the vault or the private result archive."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from harness import metrics, seal
from scripts.reference_pairs import HYBRID, OPT12


ROOT = Path(__file__).resolve().parents[1]


def _report():
    return json.loads((ROOT / "results/benchmarks/phase5.json").read_bytes())


def test_published_seal_claim_and_aggregate_match_registered_t():
    policy = seal.sealed_policy()
    report = _report()
    frozen = report["frozen_summary"]
    registered = json.loads((ROOT / "arena/T/metrics.json").read_bytes())
    assert (seal.SELECTED / "fold10.claim").read_bytes() == (policy.digest + "\n").encode("ascii")
    assert policy.digest == frozen["seal_digest"] == report["sha256"]["seal.sha256"]
    assert sha256(policy.source).hexdigest() == frozen["inference_sha256"] == registered["inference_sha256"]
    assert sha256(policy.weights).hexdigest() == frozen["weights_sha256"] == registered["weights_sha256"]
    assert sum(map(len, (policy.source, policy.weights, policy.thresholds))) == frozen["deployment_bytes"]
    thresholds = np.load(BytesIO(policy.thresholds), allow_pickle=False)
    assert frozen["classes"] == registered["classes"] == list(metrics.SUPERCLASS_NAMES)
    for summary in (registered, frozen):
        assert summary["metrics"]["at_val_tuned"]["thresholds"] == dict(zip(frozen["classes"], thresholds))
    assert frozen["n"] == report["n_test"] == 2155
    assert report["n_dev"] == registered["n"] == 2146
    assert metrics.extract_point_map(frozen["metrics"]) == {
        k: v["point"] for k, v in report["track_a"]["hl"].items()
    }


def test_all_published_bootstrap_pairs_share_consistent_points_and_valid_counts():
    report = _report()
    a, b = report["track_a"], report["track_b3"]
    assert not a["unavailable"]
    assert len(a["references"]) == 6
    assert report["historical_points_verified"] == dict.fromkeys(a["references"], 28)
    assert (report["n_bootstrap"], report["boot_seed"]) == (1000, 2026)
    pairs = [(a["hl"], ref, a["hl_minus_reference"][k]) for k, ref in a["references"].items()]
    pairs.extend([
        (b["b3"], a["hl"], b["b3_minus_hl"]),
        (b["b3"], a["references"][OPT12], b["b3_minus_opt_fold10_12"]),
        (b["b3"], a["references"][HYBRID], b["b3_minus_hybrid"]),
    ])
    for left, right, pair in pairs:
        assert len(pair["metrics"]) == 28
        assert pair["n_valid_pairs"] == dict.fromkeys(pair["metrics"], 1000)
        for name, m in pair["metrics"].items():
            assert left[name]["point"] == m["model_a_point"]
            assert right[name]["point"] == m["model_b_point"]
            assert m["delta"] == left[name]["point"] - right[name]["point"]
            assert 0 < m["p_value_two_sided"] <= 1
            assert m["statistically_significant_95"] == (m["ci95_low"] > 0 or m["ci95_high"] < 0)
