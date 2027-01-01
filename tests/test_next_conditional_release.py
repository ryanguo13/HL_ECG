"""AD audit of the released artifacts, without fit files or waveform access."""

import csv
from io import StringIO

import numpy as np
import pytest

from scripts.next_hl import conditional_ledger as ledger
from scripts.next_hl.conditional import NAMES, gate
from scripts.next_hl.split import PUBLIC


def test_release_and_single_candidate():
    text = ledger.build()
    assert (PUBLIC / "conditional_lineage.csv").read_bytes() == text.encode("utf-8")
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(r["arm"] for r in rows) == NAMES
    assert [r["arm"] for r in rows if r["role"] == "candidate"] == ["AD"]
    assert all(r["gate"] == "not_eligible" for r in rows[1:])
    assert [int(r["total_columns"]) for r in rows] == [4886, 4886, 4886, 4310, 4310, 4502, 3350]
    data, cases = map(ledger._read, ("grouped_conditional", "conditional_cases"))
    decision = gate(data, cases)
    assert data["decisions"] == {"AD": decision}
    assert rows[0]["gate"] == ("advance" if decision["pass_fit"] else "stop")
    for row in rows:
        arm = row["arm"]
        folds = data["folds"]
        delta = [a["macro"]["auroc"] - b["macro"]["auroc"]
                 for a, b in zip(folds[arm], folds["AC"], strict=True)]
        assert float(row["delta_vs_AC"]) == pytest.approx(np.mean(delta), abs=5.1e-11)
        assert int(row["folds_up_vs_AC"]) == sum(d > 0 for d in delta)


def test_deleted_arms_and_duplicate_agree_on_identical_pairs():
    data, joint = map(ledger._read, ("grouped_conditional", "conditional_cases"))
    for group in joint["groups"].values():
        for row in group["folds"]:
            arms = row["arms"]
            for name in NAMES:
                vs = arms[name]["vs"]["AC"]
                assert vs["fixed"] + vs["shared"] == arms["AC"]["loss"]
                assert vs["introduced"] + vs["shared"] == arms[name]["loss"]
                if name != "AD":
                    removed = arms[name]["vs"]["AD"]
                    lost = arms["AD"]["vs"]["AC"]["fixed"] - removed["retained_over_AC"]
                    assert 0 <= lost <= removed["introduced"]
            assert not any(arms["ADdup"]["vs"]["AC"][k] for k in ("fixed", "introduced", "wins", "losses"))
    assert [r["chosen"] for r in data["folds"]["AC"]] == [r["chosen"] for r in data["folds"]["ADdup"]]


@pytest.mark.parametrize("field", ["dup_AC", "off_ACoff", "unchanged_outputs", "ridge", "scores", "mean", "probability"])
def test_partition_rejects_corruption(field):
    replay = ledger._read("conditional_replay")
    folds = ledger._read("grouped_conditional")["folds"]
    row = replay["partitions"][-1]
    key = "controls" if field in row["controls"] else "max_error"
    row[key][field] = 1e-7 if field == "ridge" else 2e-10
    with pytest.raises(ValueError, match="tolerance exceeded"):
        ledger._partitions(replay, folds)


def test_missing_fold_and_control():
    replay = ledger._read("conditional_replay")
    folds = ledger._read("grouped_conditional")["folds"]
    del replay["partitions"][0]["controls"]["dup_AC"]
    with pytest.raises(ValueError, match="training support or controls"):
        ledger._partitions(replay, folds)
    replay["partitions"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        ledger._partitions(replay, folds)


def test_projection_retains_coincident_errors():
    assert ledger._projection({"100": 5, "101": 4, "010": 1}, [0, 1]) == {"10": 9, "01": 1}
