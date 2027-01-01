"""Numerical and reproducibility checks on the three public fit summaries."""

import csv
import json
import re
from statistics import fmean

import pytest

from scripts.next_hl import view


def _published():
    page = (view.PUBLIC / "view.html").read_text(encoding="utf-8")
    raw, = re.findall(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    return page, json.loads(raw)


def test_offline_artifact_is_reproducible_and_compact():
    page, data = _published()
    assert page == view.render()
    assert len(page.encode("utf-8")) < 150_000
    assert not re.search(r"(https?://|\bsrc=|\bhref=|@import|url\(|fetch\(|XMLHttpRequest)", page, re.I)
    assert all(s not in page for s in ("scores_sha256", "probabilities_sha256", "inner_macro_auroc"))
    assert 'choose("C");' in page
    assert "仅限 fit" in page and "均未晋级" in page and "+0.001000" in page
    assert data["n"] == sum(data["fold_n"]) == 17072
    assert len(data["fold_n"]) == 5


def test_all_22_arms_match_public_ledger_and_fold_rows():
    _, data = _published()
    phases = {p: json.loads((view.PUBLIC / f"grouped_{p}.json").read_bytes()) for p in ("first", "second")}
    with (view.PUBLIC / "lineage.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    arms = data["arms"]
    assert len(arms) == len(rows) == 22
    assert set(arms) == {r["arm"] for r in rows} == set().union(*(p["summary"] for p in phases.values()))
    assert {key for key, a in arms.items() if a["role"] == "candidate"} == set("ABCDE")
    for row in rows:
        key = row["arm"]
        entry, source = arms[key], phases[row["phase"]]
        folds, summary = source["folds"][key], source["summary"][key]
        assert entry["phase"] == row["phase"] and entry["role"] == row["role"]
        assert entry["max_bytes"] == int(row["max_bytes"])
        assert entry["p95_ms"] == float(row["mean_fold_cpu_p95_ms"])
        assert entry["checks"] == source["decisions"].get(key, {}).get("checks", {})
        assert entry["auroc"] == summary["auroc"]
        assert entry["auprc"] == summary["auprc"]
        assert entry["delta"] == pytest.approx(summary["auroc"] - arms["T"]["auroc"], abs=1e-14)
        assert entry["fold_delta"] == [f["macro"]["delta_auroc"] for f in folds]
        assert entry["up"] == sum(d > 0 for d in entry["fold_delta"])
        assert entry["class_delta"] == summary["by_class"]
        assert set(entry["class_delta"]) == {"NORM", "MI", "STTC", "CD", "HYP"}
        assert set(entry["groups"]) == set(summary["groups"]) and len(entry["groups"]) == 7
        for name, group in entry["groups"].items():
            rows_here = [f["groups"][name] for f in folds]
            for field in ("rate", "delta_rate"):
                assert group[field] == pytest.approx(fmean(r[field] for r in rows_here), abs=1e-14)
            for field in ("fixed", "introduced"):
                assert group[field] == sum(r[field] for r in rows_here)
        for field in ("fp", "fn", "wins", "losses", "both_wrong"):
            assert entry["counts"][field] == int(row[field]) == sum(f["decisions"][field] for f in folds)


def test_default_candidate_and_no_advance_conclusion():
    _, data = _published()
    candidates = {k: a for k, a in data["arms"].items() if a["role"] == "candidate"}
    assert max(candidates, key=lambda k: candidates[k]["delta"]) == "C"
    assert all(a["delta"] < .001 and not a["checks"]["macro"] for a in candidates.values())
    c = candidates["C"]
    assert c["up"] == 5 and c["delta"] == pytest.approx(.00034445558255798755)
    assert c["class_delta"]["MI"] == pytest.approx(.0012158373577945357)
    assert c["groups"]["MI_only"]["delta_rate"] == pytest.approx(-.002374064090383002)
    assert c["counts"]["wins"] == 247 and c["counts"]["losses"] == 191
