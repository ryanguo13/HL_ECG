"""Draw the registered fit comparisons using only the two public aggregate ledgers."""

import json
from math import isclose
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET

PUBLIC = Path(__file__).resolve().parents[2] / "arena/next"
WIDTH, HEIGHT = 1152, 486
LEFT, SCALE = 204, 220_000
HARD, OPEN = "#006963", "#A54319"
INK, MUTED, RULE, GOLD = "#152F42", "#435D6C", "#D6E0E4", "#846015"
ARMS = ("J", "Jall", "K", "Kall")
ROWS = (166, 216, 280, 330)


def _check(a, b):
    if not isclose(a, b, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Inconsistent five-fold aggregates")


def values(grouped, pairs):
    """Both settings use the same original T. Intersect the two fold ledgers."""
    grid, folds = grouped["matched_grid"], grouped["folds"]
    if grid["grid"] != [10, 10] or set(grouped["decisions"]) != {"J", "K"}:
        raise ValueError("Unexpected grid or candidate set")
    gains = {}
    t = [r["macro"]["auroc"] for r in folds["T"]]
    for k in ("T", *ARMS):
        records = folds[k]
        if [r["fold"] for r in records] != list(range(5)):
            raise ValueError("Expected five outer folds in order")
        selected = [r["macro"]["auroc"] for r in records]
        _check(fmean(selected), grouped["summary"][k]["auroc"])
        for name in ("MI_only", "STTC_MI"):
            rows = pairs["groups"][name]["folds"]
            for record, row in zip(records, rows, strict=True):
                group = record["groups"][name]
                if (row["outer"] != record["fold"] or row["pairs"] != group["pairs"]
                        or row["arms"][k]["loss"] != group["loss"]):
                    raise ValueError("Unaligned pair ledger")
        if k == "T":
            continue
        chosen = [r["chosen"] for r in records]
        expected = [[10, 10]] + ([[100, 1]] if k == "Jall" else [[10, 10]]) * 4
        if chosen != expected:
            raise ValueError("Parameter choices changed")
        fixed = [r["macro"] for r in grid["folds"][k]]
        _check(fmean(fixed), grid["mean"][k]["macro"])
        for choice, a, b in zip(chosen, selected, fixed, strict=True):
            if choice == grid["grid"]:
                _check(a, b)
        for key, scores in (("inner", selected), ("fixed", fixed)):
            gains[k, key] = fmean(a - b for a, b in zip(scores, t, strict=True))
        _check(gains[k, "inner"], grouped["summary"][k]["delta"])
    rows = [(k, mode, gains[k, mode], gains[k + "all", mode])
            for k in ("J", "K") for mode in ("inner", "fixed")]
    if [a > b for _, _, a, b in rows] != [True, False, False, False] or any(
            min(a, b) <= 0 or max(a, b) > .0021 or abs(a-b) < .0001 for _, _, a, b in rows):
        raise ValueError("Review figure title or plotting bounds")
    return fmean(t), rows


def _x(delta):
    return LEFT + SCALE * delta


def render(grouped, pairs):
    base, rows = values(grouped, pairs)
    title = "内层选参时 J 领先 Jall，固定参数后反转。K 始终低于 Kall"
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(WIDTH),
                     height=str(HEIGHT), viewBox=f"0 0 {WIDTH} {HEIGHT}", role="img",
                     attrib={"aria-labelledby": "title description",
                             "font-family": "Arial, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    ET.SubElement(svg, "title", id="title").text = title
    ET.SubElement(svg, "desc", id="description").text = (
        "fit 患者分组五折原分 Macro-AUROC 相对 T 的增益。圆点为硬约束，菱形为全开对照。"
        "每行右侧给出两点数值及硬约束减全开的差。固定参数和两支全开对照均不参与晋级。")

    def text(x, y, s, size=17, color=INK, weight=400, anchor="start", **attrs):
        attr = {"x": str(x), "y": str(y), "fill": color, "font-size": str(size),
                "font-weight": str(weight), "text-anchor": anchor, **attrs}
        ET.SubElement(svg, "text", attr).text = s

    def line(x1, y1, x2, y2, color=RULE, width=1, **attrs):
        ET.SubElement(svg, "line", {"x1": str(x1), "x2": str(x2), "y1": str(y1), "y2": str(y2),
                                    "stroke": color, "stroke-width": str(width), **attrs})

    def mark(x, y, hard, key):
        if hard:
            ET.SubElement(svg, "circle", cx=f"{x:.3f}", cy=str(y), r="7", fill=HARD, id=key)
        else:
            pts = " ".join(f"{x+dx:.3f},{y+dy}" for dx, dy in ((-9, 0), (0, -9), (9, 0), (0, 9)))
            ET.SubElement(svg, "polygon", points=pts, fill=OPEN, id=key)

    ET.SubElement(svg, "rect", x="0", y="0", width=str(WIDTH), height=str(HEIGHT), fill="#FFFFFF")
    text(30, 44, title, 28, weight=700)
    text(31, 78, f"fit 患者分组五折  ·  原分 Macro-AUROC 按外折等权平均  ·  基准 T = {base:.8f}", 18, MUTED)
    text(32, 120, "参数设置 (λ, m)", 16, MUTED, 600)
    text(LEFT, 120, "相对 T 的 Macro-AUROC 增益", 16, MUTED, 600)
    mark(715, 114, True, "hard")
    text(731, 120, "硬约束", 16, HARD, 700)
    mark(862, 114, False, "open")
    text(878, 120, "全开对照", 16, OPEN, 700)
    text(1051, 120, "硬约束 − 全开", 16, MUTED, 600, "middle")
    for y in (134, 248, 362):
        line(30, y, WIDTH-30, y)
    for i in range(5):
        gain = i / 2000
        x = _x(gain)
        color = GOLD if i == 2 else MUTED
        if i == 2:
            line(x, 134, x, 362, GOLD, 2, id="threshold", **{"stroke-dasharray": "5 5"})
        else:
            line(x, 134, x, 362, RULE if i else "#94ABB7")
        text(x, 386, f"{gain:+.4f}" if i else "0", 16, color, 700 if i == 2 else 400, "middle")
    for (name, mode, a, b), y in zip(rows, ROWS, strict=True):
        if mode == "inner":
            text(31, y+33, name, 24, weight=700)
        text(71, y+6, "内层选参" if mode == "inner" else "固定 (10, 10)")
        line(round(_x(a), 3), y, round(_x(b), 3), y, "#768E9B", 3)
        mark(_x(a), y, True, name + "-" + mode)
        mark(_x(b), y, False, name + "all-" + mode)
        for x, v, color, key in ((750, a, HARD, name), (901, b, OPEN, name + "all"),
                                 (1051, a-b, INK, name + "-difference")):
            text(x, y+6, f"{v:+.8f}".replace("-", "−"), 18, color, 600, "middle",
                 id=key + "-" + mode + "-value", **{"font-family": "Consolas, monospace"})
    line(31, 420, 59, 420, GOLD, 2, **{"stroke-dasharray": "5 5"})
    text(71, 426, "+0.0010 只是晋级的必要条件。固定参数只用于归因，Jall 和 Kall 均为对照，不参与晋级。", 17)
    text(31, 461, "Jall 有 4 折选中 (100, 1)，其余 1 折及 J、K、Kall 的各折均选中 (10, 10)。差值按舍入前的数值计算。", 16, MUTED)
    ET.indent(svg, "  ")
    return ET.tostring(svg, encoding="unicode") + "\n"


def main():
    source = [json.loads((PUBLIC / f"{k}.json").read_bytes())
              for k in ("grouped_constraint", "constraint_pairs")]
    (PUBLIC / "constraint.svg").write_text(render(*source), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
