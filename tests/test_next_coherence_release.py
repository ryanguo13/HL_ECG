"""Reconcile the public fit-only O release, including secondary decisions."""

import csv
import json

import pytest

from scripts.next_hl import coherence, coherence_ledger as ledger
from scripts.next_hl.coherence_design import NAMES, width
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


def _bundle():
    return [_read(k) for k in ("grouped_coherence", "coherence_pairs", "coherence_cases",
                               "deploy_coherence", "coherence_replay")]


def test_coherence_public_release():
    text = ledger.build()
    assert text.encode() == (PUBLIC / "coherence_lineage.csv").read_bytes()
    rows = list(csv.DictReader(text.splitlines()))
    assert tuple(r["arm"] for r in rows) == NAMES
    assert [r["arm"] for r in rows if r["role"] == "candidate"] == ["O"]
    assert [r["arm"] for r in rows if r["role"] == "pruned"] == list(coherence.CUTS)
    for row in rows:
        assert int(row["new_columns"]) == width(row["arm"])
        assert (row["gate"] == "not_eligible") == (row["arm"] != "O")
    data, pairs, cases, _, _ = _bundle()
    assert not any(f'"{k}":' in json.dumps(cases) for k in ("fit_index", "patient_id", "filename"))
    assert data["decisions"] == {"O": coherence.gate(data)}
    assert data["effects"] == coherence.effects(data)
    assert cases["tracked"]["total"]["new_fn"]["n"] == 43
    assert cases["tracked"]["total"]["recovered_fn"]["n"] == 11
    assert cases["groups"]["MI_only"]["total"]["shared_jk"]["mass"] == 211874
    for x, y in zip(cases["groups"]["MI_only"]["folds"], pairs["groups"]["MI_only"]["folds"], strict=True):
        for k in NAMES:
            for ref in ("K", "T"):
                a, b = (v["arms"][k]["vs"][ref] for v in (x, y))
                for field in ("fixed", "introduced", "wins", "losses", "both_wrong"):
                    assert a[field] == b[field]
    for group in pairs["groups"].values():
        assert group["total"]["arms"]["K"] == group["total"]["arms"]["Ozero"]


@pytest.mark.parametrize("field", ["qualify", "grid", "control", "audit", "selection", "reversal", "retention"])
def test_invalid_aggregate_rejected(field):
    data, pairs, cases, deploy, replay = _bundle()
    if field == "qualify":
        result = data["decisions"]["O"]
        result["pass_fit"] = not result["pass_fit"]
    elif field == "grid":
        data["matched_grid"]["mean"]["Oshift"]["MI_only"] += .001
    elif field == "control":
        replay["all_grid_max_abs_error"]["Ozero_vs_K"] = 2e-10
    elif field == "audit":
        replay["training_partitions_checked"] = 14
    elif field == "selection":
        data["folds"]["O"][1]["chosen"] = [1000, 10]
    elif field == "reversal":
        deploy["reverse_order_bitwise_equal"] = False
    else:
        pairs["groups"]["MI_only"]["total"]["arms"]["O"]["vs"]["K"]["retained_over_T"] += 1
    with pytest.raises(ValueError):
        ledger.verify(data, pairs, cases, deploy, replay)
