"""Check the offline chart against the public aggregate file only."""

import json
import re

import pytest

from scripts import phase5_figure as fig


def test_page_is_current_offline_and_aggregate_only():
    doc = fig.render(fig.SOURCE.read_bytes())
    assert doc == fig.OUTPUT.read_text(encoding="utf-8")
    assert "T 低于 A4b 12 导联" in doc and "B3 与 Hybrid 差异不显著" in doc
    assert "未经多重比较校正" in doc and "默认" in doc
    assert "default-src 'none'" in doc and "aria-live=" in doc
    assert not re.search(r"https?://|fetch\(|\bsrc=|\bhref=|XMLHttpRequest|\.npz", doc)
    assert doc.count('data-focus="1"') == 4
    assert doc.count('scope="row"') == 9


def test_all_216_estimates_intervals_and_counts_match():
    data = json.loads(fig.SOURCE.read_bytes())
    match = re.search(r'<script type="application/json" id="data">(.*?)</script>',
                      fig.OUTPUT.read_text(encoding="utf-8"))
    values = json.loads(match.group(1))
    pairs = [data["track_a"]["hl_minus_reference"][k] for k in fig.REFERENCES]
    pairs.extend(data["track_b3"][k] for k in fig.B3)
    assert len(values) == 24
    for i, (_, macro, prefix) in enumerate(fig.METRICS):
        for j, key in enumerate([macro, *(prefix + c for c in data["class_names"])]):
            for actual, pair in zip(values[6 * i + j], pairs, strict=True):
                m = pair["metrics"][key]
                assert actual == [
                    m["model_a_point"], m["model_b_point"], m["delta"], m["ci95_low"],
                    m["ci95_high"], m["p_value_two_sided"], pair["n_valid_pairs"][key],
                ]


@pytest.mark.parametrize(("key", "value"), [
    ("delta", .25), ("model_a_point", .5), ("p_value_two_sided", -.1),
    ("ci95_low", 1.1), ("ci95_high", float("nan")),
])
def test_rejects_inconsistent_or_invalid_aggregate(key, value):
    data = json.loads(fig.SOURCE.read_bytes())
    data["track_b3"]["b3_minus_hybrid"]["metrics"]["f1_vt_HYP"][key] = value
    with pytest.raises(ValueError, match="f1_vt_HYP"):
        fig.render(json.dumps(data).encode())
