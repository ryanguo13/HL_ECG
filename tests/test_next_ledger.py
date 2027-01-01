import csv
from io import StringIO
import json

from scripts.next_hl.ledger import build
from scripts.next_hl.split import PUBLIC


def test_public_lineage_is_complete():
    text = build()
    assert (PUBLIC / "lineage.csv").read_text(encoding="utf-8") == text
    rows = list(csv.DictReader(StringIO(text)))
    assert len(rows) == len(set(r["arm"] for r in rows)) == 22
    assert {r["arm"] for r in rows if r["gate"] == "stop"} == set("ABCDE")
    assert not any(r["gate"] == "advance" for r in rows)


def test_shared_error_ledger_matches_held_out_totals():
    overlap = json.loads((PUBLIC / "overlap_grouped.json").read_bytes())
    evidence = json.loads((PUBLIC / "grouped_second.json").read_bytes())
    assert overlap["new_arms"] == list("ABECD")
    for name, totals in overlap["classes"].items():
        rows = [r["classes"][name] for r in evidence["folds"]["T"]]
        for source, target in (("loss", "t_loss"), ("pairs", "pairs"), ("fp", "t_fp"), ("fn", "t_fn")):
            assert totals[target] == sum(r[source] for r in rows)
        assert 0 < totals["shared_loss"] < totals["t_loss"]
    for key, view, group in [("all", "classes", "CD"), ("CD_other", "groups", "CD_other")]:
        dx = overlap["cd_dx"][key]
        for branch in ("D", "X"):
            for metric in ("fixed", "introduced", "loss"):
                assert dx[f"{branch}_{metric}"] == sum(
                    r[view][group][metric] for r in evidence["folds"][branch])
