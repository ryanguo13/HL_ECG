"""Replay a dev case ledger against a round parent and its prefix-preserving children."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

from harness.data_vault import DataVault
from policies.interface import CLASSES
from scripts import seed_diagnostics as diag
from scripts.record_run import ROOT
from scripts.replay_pairs import explain_difference
from scripts.tournament import checked_run


class _Selection(NamedTuple):
    """Give the guarded diagnostics replay only the selected dev strips."""

    indices: list[int]
    x: np.ndarray
    y: np.ndarray

    def load(self, split):
        if split != "dev":
            raise ValueError("Only dev rows can be replayed")
        return self.x, self.y


class _Replay(NamedTuple):
    name: str
    report: dict
    names: tuple[str, ...]
    coef: np.ndarray
    thresholds: np.ndarray
    vectors: np.ndarray
    scores: np.ndarray
    probabilities: np.ndarray


def _select(ledger, vault):
    if (ledger["split"] != "dev" or ledger["fold"] != 9 or ledger["index_base"] != 0
            or ledger["classes"] != list(CLASSES) or not ledger["records"]):
        raise ValueError("Expected a nonempty zero-based Fold 9 case ledger")
    x, y = vault.load("dev")
    if len(x) != len(y) or ledger["n"] != len(y):
        raise ValueError("Unexpected dev size")
    indices = []
    for key, row in ledger["records"].items():
        i = int(key)
        if str(i) != key or not 0 <= i < len(y) or not np.array_equal(row["truth"], y[i]):
            raise ValueError(f"Invalid dev index or truth at {key}")
        indices.append(i)
    for case in ledger["cases"]:
        if case["class"] not in CLASSES or case["kind"] not in ("FN", "FP"):
            raise ValueError("Unknown case label or error kind")
        for i in _members(case).values():
            if i is not None and (type(i) is not int or i not in indices):
                raise ValueError(f"Missing record for dev index {i}")
    return _Selection(indices, x[indices], y[indices]), y


def _members(case):
    return {"error": case["error_index"], **{
        role: case[role]["dev_index"] if case.get(role) is not None else None
        for role in ("control", "reference")
    }}


def _observe(name, selected, labels):
    registered = checked_run(ROOT, name)
    summary, code, weights, y, p, t, mean, _ = diag._load_run(name)
    if (not np.array_equal(y, labels) or not np.array_equal(y, registered.y)
            or not np.array_equal(p, registered.p) or not np.array_equal(t, registered.thresholds)
            or any(summary[k] != registered.report[k] for k in ("inference_sha256", "weights_sha256"))):
        raise ValueError(f"{name}: dev order or registration mismatch")
    i = selected.indices
    names, vectors, raw, _ = diag._replay(selected, code, weights, y[i], p[i], len(mean))
    if len(set(names)) != len(names) or weights["coef"].shape != (len(names), len(CLASSES)):
        raise ValueError(f"{name}: invalid feature names or joint coefficients")
    return _Replay(name, registered.report, names, weights["coef"], t, vectors, raw, p[i])


def _gap(child, a, b, c, width):
    coef = child.coef[:, c]
    if width == len(child.names):
        # A pruned branch can reduce exactly to its complete parent.
        return {"parent_block_gap": float(((a - b) * coef).sum()),
                "added_block_gap": 0.0, "largest_added_terms": []}
    delta = explain_difference(child.names, coef, a, b, width)
    delta["parent_block_gap"] = delta.pop("seed_block_gap")
    return delta


def _pair(case, positions, selected, parent, child):
    members = _members(case)
    c = CLASSES.index(case["class"])
    pair = {"class": case["class"], "kind": case["kind"],
            **{role + "_index": i for role, i in members.items()}}
    # Case roles can originate from the seed, whose errors the parent may
    # already have fixed. Record actual parent-to-child changes separately.
    for mode, before, after in (("tuned", parent.thresholds[c], child.thresholds[c]),
                                ("fixed_05", 0.5, 0.5)):
        changes = {}
        for role, i in members.items():
            if i is None:
                continue
            k = positions[i]
            old = (parent.probabilities[k, c] > before) == selected.y[k, c]
            new = (child.probabilities[k, c] > after) == selected.y[k, c]
            changes[role] = ("both_correct" if new else "loss") if old else ("win" if new else "both_wrong")
        pair[mode] = changes
    if members["error"] is None:
        return pair
    pair["error_fixed"] = pair["tuned"]["error"] in ("win", "both_correct")
    if members["control"] is None:
        return pair
    pair["control_lost"] = pair["tuned"]["control"] in ("loss", "both_wrong")
    a, b = (positions[members[role]] for role in ("error", "control"))
    delta = _gap(child, child.vectors[a], child.vectors[b], c, len(parent.names))
    gap = float(child.scores[a, c] - child.scores[b, c])
    if not np.isclose(gap, delta["parent_block_gap"] + delta["added_block_gap"], atol=1e-9, rtol=1e-9):
        raise ValueError(f"{child.name}: linear contributions do not add up")
    return {**pair, **delta, "raw_gap": gap,
            "parent_raw_gap": float(parent.scores[a, c] - parent.scores[b, c])}


def _ledger(source, digest, selected, parent, child):
    width = len(parent.names)
    if child.names[:width] != parent.names:
        raise ValueError(f"{child.name}: feature names do not preserve the parent prefix")
    positions = {i: k for k, i in enumerate(selected.indices)}
    records = {}
    for i, k in positions.items():
        if not np.array_equal(child.vectors[k, :width], parent.vectors[k]):
            raise ValueError(f"{child.name}: parent feature mismatch at dev index {i}")
        row = {"truth": selected.y[k].astype(int).tolist()}
        for prefix, run in (("parent_", parent), ("", child)):
            row[prefix + "raw_scores"] = run.scores[k].tolist()
            row[prefix + "probabilities"] = run.probabilities[k].tolist()
            row[prefix + "predicted"] = (run.probabilities[k] > run.thresholds).astype(int).tolist()
        records[str(i)] = row
    result = {
        "run": child.name, "parent": parent.name, "source_run": source["run"],
        "source_ledger_sha256": digest, "split": "dev", "fold": 9, "index_base": 0,
        "classes": list(CLASSES), "n": source["n"], "records": records,
        "pairs": [_pair(case, positions, selected, parent, child) for case in source["cases"]],
    }
    for prefix, run in (("parent_", parent), ("", child)):
        result[prefix + "feature_count"] = len(run.names)
        result[prefix + "thresholds"] = run.thresholds.tolist()
        for key in ("inference_sha256", "weights_sha256", "dev_probability_sha256"):
            result[prefix + key] = run.report[key]
    return result


def replay(parent, ledger, children, *, vault=None):
    """Validate the entire batch before exclusively creating any output."""
    names = [parent, *children]
    if (not children or len(set(n.casefold() for n in names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names)):
        raise ValueError("Use distinct, simple registered run names")
    targets = {n: ROOT / "arena" / n / "program_ledger.json" for n in children}
    for path in targets.values():
        if path.exists():
            raise FileExistsError(path)
    content = Path(ledger).read_bytes()
    source, digest = json.loads(content), sha256(content).hexdigest()
    selected, labels = _select(source, DataVault() if vault is None else vault)
    baseline = _observe(parent, selected, labels)
    if source["run"] == parent:
        if (any(source[key] != baseline.report[key] for key in ("weights_sha256", "inference_sha256"))
                or not np.array_equal(source["thresholds"], baseline.thresholds)
                or source["feature_count"] != len(baseline.names)):
            raise ValueError("Source ledger differs from the parent registration")
        for k, i in enumerate(selected.indices):
            row = source["records"][str(i)]
            if (not np.array_equal(row["raw_scores"], baseline.scores[k])
                    or not np.array_equal(row["probabilities"], baseline.probabilities[k])):
                raise ValueError(f"Parent ledger replay mismatch at dev index {i}")
    pending = {}
    for name in children:
        result = _ledger(source, digest, selected, baseline, _observe(name, selected, labels))
        pending[name] = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    for name, data in pending.items():
        with targets[name].open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(data)
    return list(targets.values())


def neighbors(parent):
    """Mine a new champion's errors without replacing its existing replay ledger."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", parent):
        raise ValueError("Expected a registered parent")
    path = ROOT / "arena" / parent / "neighbors.json"
    if path.exists():
        raise FileExistsError(path)
    registered = checked_run(ROOT, parent)
    ledger = diag.build_ledger(parent)
    if (ledger["weights_sha256"] != registered.report["weights_sha256"]
            or ledger["inference_sha256"] != registered.report["inference_sha256"]
            or not np.array_equal(ledger["thresholds"], registered.thresholds)):
        raise ValueError("Parent changed during diagnostics")
    data = json.dumps(ledger, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(data + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument("ledger", type=Path)
    parser.add_argument("children", nargs="+")
    args = parser.parse_args(argv)
    for path in replay(args.parent, args.ledger, args.children):
        print(path)


if __name__ == "__main__":
    main()
