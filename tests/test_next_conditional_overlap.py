import pytest

from scripts.next_hl import conditional_overlap as overlap
from scripts.next_hl.order_ledger import _read


def test_two_tied_layers_and_invalid_bits():
    def bits(*wrong):
        return "".join(str(int(k in wrong)) for k in overlap.codec.MODELS)
    # AC ties, AD strictly correct. ADcov is correct, ADmean tied.
    hist = {bits("AC", "ADmean"): 1, bits(): 1}
    assert overlap.project(hist) == {"0111": [1, 0]}
    assert overlap.project({bits("AD", "ADmean"): 1, bits(): 1}) == {"1000": [0, 1]}
    with pytest.raises(ValueError):
        overlap.project({"10": 2})


def test_public_fold_projections():
    result = overlap.audit()
    assert result == _read("conditional_overlap")
    expected = {"MI": [565, 443, 19, 467], "MI_only": [233, -67, 169, -372],
                "MI_norm": [61, 428, -49, 1001], "MI_only_HYP_neg": [32, -5, -11, -175],
                "MI_other_rest": [227, 68, -23, -116]}
    for key, panel in result["groups"].items():
        net = [0.] * 4
        for row in panel["folds"]:
            for bits, (a, b) in row["cells2"].items():
                net[int(bits[:2], 2)] += (a-b) / 2
        assert net == expected[key]
        assert sum(panel["leave_fold_out"])/5 == pytest.approx(panel["gain"])
    assert sum(x > 0 for x in result["groups"]["MI_only"]["leave_fold_out"]) == 3
