"""Release checks consume only the public Gen-6 summaries."""

import pytest
from scripts.next_hl import constraint_release as release


def test_rebuild_dev_ledger():
    assert release.build() == (release.PUBLIC / "constraint_dev_lineage.csv").read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ("artifact", "fold", "decision", "point", "confidence", "gate"))
def test_reject_inconsistent_evidence(change):
    dev, refit = release._read("constraint_dev"), release._read("constraint_refit")
    if change == "artifact":
        refit["arms"]["K"]["weights_sha256"] = "0" * 64
    if change == "fold":
        dev["official_fold"] = 8
    if change == "decision":
        dev["comparisons"]["Kpruned_vs_K"]["tuned"]["per_class"]["HYP"]["losses"] += 1
    if change == "point":
        dev["models"]["K"]["metrics"]["threshold_free"]["macro_auroc"] += .001
    if change == "confidence":
        dev["bootstrap"]["patient"]["K_vs_T"]["n_valid_pairs"] -= 1
    if change == "gate":
        dev["strong_dev_evidence"] = not dev["strong_dev_evidence"]
    with pytest.raises(ValueError):
        release.verify_dev(dev, refit)
