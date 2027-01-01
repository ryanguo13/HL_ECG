"""Exercise the report SVG against the two public fit summaries. No ECG caches."""

from itertools import combinations
import json
from unicodedata import east_asian_width
from xml.etree import ElementTree as ET

import pytest

from scripts.next_hl import constraint_figure as fig


@pytest.fixture
def inputs():
    return [json.loads((fig.PUBLIC / name).read_bytes())
            for name in ("grouped_constraint.json", "constraint_pairs.json")]


def test_figure_reproduces_and_marks_only_the_j_reversal(inputs):
    actual = fig.render(*inputs)
    assert actual == fig.render(*inputs)
    assert actual.encode("utf-8") == (fig.PUBLIC / "constraint.svg").read_bytes()
    svg = ET.fromstring(actual)
    nodes = {n.get("id"): n for n in svg if n.get("id")}
    assert all(s in actual for s in ("fit 患者分组五折", "原分 Macro-AUROC", "相对 T", "0.93255886",
                                      "+0.0010 只是晋级的必要条件", "Jall 和 Kall 均为对照"))
    assert float(nodes["threshold"].get("x1")) == 424.
    assert nodes["threshold"].get("stroke-dasharray")
    for name, mode, hard, opened, diff in (
        ("J", "inner", "+0.00105617", "+0.00085656", "+0.00019961"),
        ("J", "fixed", "+0.00105617", "+0.00131972", "−0.00026356"),
        ("K", "inner", "+0.00175461", "+0.00201817", "−0.00026356"),
        ("K", "fixed", "+0.00175461", "+0.00201817", "−0.00026356"),
    ):
        k, other = name + "-" + mode, name + "all-" + mode
        assert nodes[k + "-value"].text == hard
        assert nodes[other + "-value"].text == opened
        assert nodes[name + "-difference-" + mode + "-value"].text == diff
        x = float(nodes[k].get("cx"))
        points = [tuple(map(float, p.split(","))) for p in nodes[other].get("points").split()]
        x2 = sum(a for a, _ in points) / 4
        assert float(nodes[k].get("cy")) == sum(b for _, b in points) / 4
        assert x == pytest.approx(204 + 220000 * float(hard), abs=.002)
        assert x2 == pytest.approx(204 + 220000 * float(opened), abs=.002)
        assert (x > x2) == (name == "J" and mode == "inner")


def test_canvas_bounds_and_label_clearance(inputs):
    svg = ET.fromstring(fig.render(*inputs))
    _, _, width, height = map(float, svg.get("viewBox").split())
    boxes = []
    for n in svg:
        tag = n.tag.split("}")[-1]
        if tag == "line":
            for i in "12":
                assert 0 < float(n.get("x" + i)) < width
                assert 0 < float(n.get("y" + i)) < height
            continue
        if tag == "text":
            x, y, size = map(float, (n.get("x"), n.get("y"), n.get("font-size")))
            # One em for CJK. Allow more than a standard monospace cell for Latin digits.
            advance = size * sum(1 if east_asian_width(c) in "WF" else .65 for c in n.text)
            start = x - advance / 2 if n.get("text-anchor") == "middle" else x
            box = (start, y-size, start+advance, y+.25*size)
        elif tag == "circle":
            x, y, r = map(float, (n.get("cx"), n.get("cy"), n.get("r")))
            box = (x-r, y-r, x+r, y+r)
        elif tag == "polygon":
            points = [tuple(map(float, p.split(","))) for p in n.get("points").split()]
            xs, ys = zip(*points)
            box = (min(xs), min(ys), max(xs), max(ys))
        else:
            assert tag in ("title", "desc", "rect")
            continue
        assert 0 < box[0] < box[2] < width and 0 < box[1] < box[3] < height
        boxes.append(box)
    for a, b in combinations(boxes, 2):
        assert a[2]+2 <= b[0] or b[2]+2 <= a[0] or a[3]+2 <= b[1] or b[3]+2 <= a[1]


def test_reject_changed_grid_pair_totals_and_fit_configuration(inputs):
    group, pairs = inputs
    group["matched_grid"]["grid"] = [100, 1]
    with pytest.raises(ValueError, match="grid"):
        fig.render(*inputs)
    group["matched_grid"]["grid"] = [10, 10]
    group["folds"]["Jall"][3]["chosen"] = [10, 10]
    with pytest.raises(ValueError, match="choices"):
        fig.render(*inputs)
    group["folds"]["Jall"][3]["chosen"] = [100, 1]
    pairs["groups"]["MI_only"]["folds"][4]["arms"]["K"]["loss"] += .5
    with pytest.raises(ValueError, match="pair ledger"):
        fig.render(*inputs)
