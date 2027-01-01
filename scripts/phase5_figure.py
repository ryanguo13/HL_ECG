"""Build the standalone, offline Fold 10 paired forest plot from aggregate results."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/benchmarks/phase5.json"
OUTPUT = ROOT / "results/figures/phase5.html"
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
METRICS = (
    ("AUROC", "macro_auroc", "auroc_"),
    ("AUPRC", "macro_auprc", "auprc_"),
    ("F1 · 固定 0.5", "f1_macro_at_0_5", "f1_05_"),
    ("F1 · 开发集调阈", "f1_macro_at_val_tuned", "f1_vt_"),
)
REFERENCES = {
    "opt_fold10_12": "A4b 12 导联",
    "opt_fold10_24": "A4b 24 掩码",
    "opt_fold10_36": "A4b 36 通道",
    "opt_fold10_late_fusion_scalar": "（12 + 24）统一权重",
    "opt_fold10_late_fusion_per_class": "（12 + 24）逐类权重",
    "opt_fold10_hybrid_3way_fusion": "Hybrid",
}
B3 = {
    "b3_minus_opt_fold10_12": "opt_fold10_12",
    "b3_minus_hl": "hl",
    "b3_minus_hybrid": "opt_fold10_hybrid_3way_fusion",
}


def _pairs(data):
    track, blend = data["track_a"], data["track_b3"]
    if (tuple(data["class_names"]) != CLASSES or blend["weights"] != {"hl": .5, "opt_fold10_12": .5}
            or set(track["hl_minus_reference"]) != set(REFERENCES)
            or {key for key in blend if key.startswith("b3_minus_")} != set(B3)):
        raise ValueError("Review changed Phase 5 classes, comparisons or fusion weights")
    refs = {**track["references"], "hl": track["hl"]}
    for key, label in REFERENCES.items():
        yield "T", label, key == "opt_fold10_12", track["hl_minus_reference"][key], track["hl"], refs[key]
    for key, ref in B3.items():
        yield "B3", REFERENCES.get(ref, "T"), True, blend[key], blend["b3"], refs[ref]


def _values(pair, first, second, key, draws):
    m = pair["metrics"][key]
    a, b, d, lo, hi, p = (m[k] for k in (
        "model_a_point", "model_b_point", "delta", "ci95_low", "ci95_high", "p_value_two_sided"))
    n = pair["n_valid_pairs"][key]
    if (not all(math.isfinite(v) for v in (a, b, d, lo, hi, p))
            or not (0 <= a <= 1 and 0 <= b <= 1 and -1 <= lo <= hi <= 1 and 0 <= p <= 1)
            or type(n) is not int or not 0 < n <= draws
            or a != first[key]["point"] or b != second[key]["point"]
            or not math.isclose(a - b, d, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"Invalid paired estimates for {key}")
    return [a, b, d, lo, hi, p, n]


def _signed(x):
    return f"{x:+.5f}".replace("-", "−")


def _headline(label, model, ref, row):
    a, b, d, lo, hi, p, _ = row
    if p >= .05:
        title = f"{model} 与 {ref} 差异不显著"
    else:
        title = f"{model} {'高于' if d > 0 else '低于'} {ref}"
    return f"""<section class="{model} summary">
        <div class="kicker">{label} · Macro-AUROC</div>
        <h2>{title}</h2>
        <div><strong>{_signed(d)}</strong> <span>{a:.5f} − {b:.5f}</span></div>
        <p>95% CI [{_signed(lo)}, {_signed(hi)}]　<span>双侧 p = {p:.4f}</span></p>
    </section>"""


def render(source: bytes) -> str:
    """Whitelist 24 numeric endpoints × nine pairs. No row-level or archive input."""
    data = json.loads(source)
    pairs = list(_pairs(data))
    values = []
    for _, macro, prefix in METRICS:
        for key in (macro, *(prefix + cls for cls in CLASSES)):
            values.append([_values(pair, a, b, key, data["n_bootstrap"])
                           for _, _, _, pair, a, b in pairs])
    headings = (_headline("主比较", "T", "A4b 12 导联", values[0][0])
                + _headline("探索性比较", "B3", "Hybrid", values[0][-1]))
    rows = []
    for i, (model, ref, focus, *_) in enumerate(pairs):
        mark = " group-start" if i == len(REFERENCES) else ""
        rows.append(f"""<tr class="{model}{mark}" data-focus="{int(focus)}">
          <th scope="row"><span><b>{model}</b> − {ref}</span><small class="points"></small></th>
          <td class="plot" aria-hidden="true"><div class="rail">
            <i class="ci"></i><i class="dot"></i></div></td>
          <td class="estimate"><strong></strong><small></small></td>
          <td class="p"></td><td class="n"></td>
        </tr>""")
    options = "".join(f"<option>{name}</option>" for name, _, _ in METRICS)
    classes = "".join(f"<option>{item}</option>" for item in ("五类宏平均", *CLASSES))
    return PAGE.substitute(
        headings=headings, rows="\n".join(rows), metrics=options, classes=classes,
        draws=f'{int(data["n_bootstrap"]):,}', records=f'{int(data["n_test"]):,}',
        seed=int(data["boot_seed"]), digest=sha256(source).hexdigest()[:16],
        payload=json.dumps(values, separators=(",", ":"), allow_nan=False),
    )


PAGE = Template("""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Fold 10 · 心电图诊断策略的配对差异</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
:root{--ink:#102e3a;--muted:#49616c;--line:#cbd9dc;--paper:#fff;--t:#006a60;--b:#8f430e}
body{margin:0;background:#f3f6f5;color:var(--ink);font:16px/1.5 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums}main{width:min(1160px,95%);margin:32px auto 48px}
h1,h2,p{margin:0}h1{font-size:clamp(1.65rem,3vw,2.3rem);line-height:1.28;letter-spacing:-.025em}
h2{font-size:1.16rem;line-height:1.35}.muted,small,.summary p,.summary span,footer{color:var(--muted)}
.top,.controls,.caption,.meta{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
.top{border-top:4px solid var(--ink);padding:15px 0 18px}.meta{color:var(--muted);font-size:.91rem}
.kicker{font-size:.83rem;font-weight:700;color:var(--accent,var(--muted));letter-spacing:.035em}
.T{--accent:var(--t)}.B3{--accent:var(--b)}
.headings{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:16px}
.summary,.sheet{background:var(--paper);border:1px solid var(--line);border-radius:10px}
.summary{padding:15px 21px;border-left:5px solid var(--accent)}.summary h2{margin:.35rem 0 .1rem}
.summary strong{font-size:1.72rem;color:var(--accent);letter-spacing:-.03em;margin-right:10px}
.summary p,.summary span{font-size:.9rem}.summary span{white-space:nowrap}.sheet{padding:20px 24px}
.controls{justify-content:flex-start;gap:15px 24px;padding-bottom:16px}
label{display:flex;align-items:center;gap:9px;font-size:.92rem;font-weight:600}
select,button{font:inherit;color:var(--ink);background:white;border:1px solid #859ba1;border-radius:6px;
padding:7px 10px;min-height:42px;cursor:pointer}button{margin-left:auto;font-size:.9rem}
input{height:19px;width:19px;margin:0;accent-color:var(--t);cursor:pointer}
:focus-visible{outline:3px solid #0069c7;outline-offset:3px}
.caption{background:#edf3f3;border-radius:6px;padding:12px 14px}
.caption span{font-size:.875rem;color:var(--muted)}#status{font-size:1.02rem}
table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:.94rem}
thead{color:var(--muted);font-size:.82rem;text-align:right}
th,td{text-align:right;padding:9px 4px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left;width:23%}thead th:nth-child(2){width:35%}thead th:nth-child(3){width:24%}
th[scope=row]{font-weight:600}th b,.estimate strong{color:var(--accent)}
td strong{font-size:1rem}small{display:block;font-size:.82rem;font-weight:400;white-space:nowrap}
tr.group-start th,tr.group-start td{border-top:2px solid #749099}
tbody tr:hover{background:#f4f8f7}.rail,.axis{position:relative;margin:0 15px}
.axis{display:flex;justify-content:space-between;align-items:center;gap:10px}
.axis span:nth-child(2){position:absolute;left:50%;transform:translateX(-50%)}
.rail{height:30px;display:flex;align-items:center;background:linear-gradient(var(--line),var(--line)) center/100% 1px no-repeat}
.rail:before{content:"";position:absolute;left:50%;height:calc(100% + 30px);border-left:1.5px dashed #718890}
.ci,.dot{position:absolute;display:block;color:var(--accent)}.ci{height:10px;left:var(--low);width:var(--span);
border-inline:2px solid;background:linear-gradient(currentColor,currentColor) center/100% 2px no-repeat}
.dot{left:var(--point);width:8px;height:8px;background:currentColor;border:1px solid white;
border-radius:50%;transform:translateX(-50%)}.B3 .dot{transform:translateX(-50%) rotate(45deg);border-radius:1px}
.guide{font-size:.87rem;color:var(--muted);padding-top:13px}
footer{margin-top:17px;font-size:.88rem;padding:0 6px}footer p{margin:.35rem 0}
code{font-size:.86rem;overflow-wrap:anywhere}
@media(max-width:940px){
main{width:96%}.sheet{padding:14px}table{font-size:.88rem}small{font-size:.78rem}
th:first-child{width:24%}thead th:nth-child(2){width:30%}thead th:nth-child(3){width:27%}}
@media(max-width:790px){
main{width:calc(100% - 24px);margin:12px auto}.headings{grid-template-columns:1fr;gap:10px}
.summary{padding:12px 14px}.summary strong{font-size:1.45rem}.controls{gap:12px}
label:has(select){width:100%;justify-content:space-between}select{width:72%}
.caption{display:block}.caption span{display:block;margin-top:4px}.sheet{padding:12px}
table,thead,tbody{display:block}thead tr{display:block}
thead th:not(:nth-child(2)){position:absolute;clip-path:inset(50%);height:1px;width:1px;overflow:hidden}
thead th:nth-child(2){width:100%;display:block;margin-top:4px}
tbody tr{display:grid;grid-template-columns:1fr auto;gap:0 6px;padding:10px 0;border-bottom:1px solid var(--line)}
tbody th,tbody td,tr.group-start th,tr.group-start td{display:block;padding:0;border:0}
tbody th:first-child{grid-row:1;grid-column:1 / -1;width:100%;display:flex;justify-content:space-between;
flex-wrap:wrap;gap:4px;align-items:center}tbody th b{margin-right:0}.points{margin-left:auto}
.plot{grid-column:1 / -1;grid-row:2;padding:6px 4px}.rail:before{height:100%}
.estimate{text-align:left;grid-column:1;grid-row:3/5}.p,.n{font-size:.81rem}
.p:before{content:"双侧 p  "}.n:before{content:"有效数  "}tr.group-start{border-top:2px solid #749099}
}
@media print{body{background:white;font-size:11pt}main{width:100%;margin:0}.controls{display:none}
tr,.summary{break-inside:avoid}.sheet{padding:10px}*{print-color-adjust:exact}}
</style></head><body><main>
<header class="top">
<div><div class="kicker">HL_ECG　/　PTB-XL　/　FOLD 10</div><h1>心电图诊断策略的配对差异</h1></div>
<div class="meta">$records 条记录　·　$draws 次配对抽样</div></header>
<div class="headings">$headings</div>
<noscript>上方列出两项预设比较。请在浏览器中启用 JavaScript 以查看可切换的森林图。</noscript>
<section class="sheet" id="chart" hidden aria-labelledby="status">
<div class="controls">
  <label>指标<select id="metric">$metrics</select></label>
  <label>诊断类别<select id="category">$classes</select></label>
  <label><input type="checkbox" id="focus">只看主比较与 B3</label>
  <button type="button" id="reset">恢复默认</button>
</div>
<div class="caption"><h2 id="status" aria-live="polite" aria-atomic="true"></h2>
<span>← 参照更高　│　研究策略更高 →</span></div>
<table aria-labelledby="status" aria-describedby="guide">
  <thead><tr><th scope="col">策略 − 参照</th>
  <th scope="col"><div class="axis"><span id="min"></span><span>0</span><span id="max"></span></div></th>
  <th scope="col">差值及 95% CI</th><th scope="col">双侧 p</th><th scope="col">有效数</th></tr></thead>
  <tbody>$rows</tbody>
</table>
<p id="guide" class="guide">圆点表示 T，菱形表示 B3。横线为差值的 95% 置信区间，虚线为零差值。同一视图共用横轴，切换后刻度会随区间范围更新。差值使用原始分数单位。有效数为可用于计算该项差值的配对抽样次数。</p>
</section>
<footer><p><b>T</b> 仅使用原始 12 导联波形。<b>B3</b> 将 T 与 A4b 12 导联的概率等权平均。
<b>Hybrid</b> 融合 36、12、24 通道三个模型。12 + 24 的两个参照分别采用统一权重和逐类权重。</p>
<p>主比较仅为 T 减 A4b 12 导联的 Macro-AUROC。其余比较均属探索性，双侧 p 值未经多重比较校正。
显著性水平为 0.05，差异不显著不能证明等效。调阈 F1 使用各自的 Fold 9 阈值。</p>
<p>所有比较共享按记录有放回的抽样，随机种子 $seed。区间采用百分位法，未校正同一患者内的相关性。
参照归档缺少行标识，无法排除标签完全相同的记录发生互换。</p>
<p>数据来源　<code>results/benchmarks/phase5.json</code>　·　SHA-256 前 16 位 <code>$digest</code></p>
</footer></main>
<script type="application/json" id="data">$payload</script>
<script>
"use strict";
const byId = id => document.getElementById(id);
const payload = JSON.parse(byId("data").textContent);
const metric = byId("metric"), category = byId("category"), focusOnly = byId("focus");
const rows = Array.from(document.querySelectorAll("tbody tr"));
const signed = x => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(5);
function draw() {
  const values = payload[metric.selectedIndex * category.options.length + category.selectedIndex];
  const show = row => !focusOnly.checked || row.dataset.focus === "1";
  const active = values.filter((v, i) => show(rows[i]));
  const extent = Math.max(...active.map(v => Math.max(Math.abs(v[2]), Math.abs(v[3]), Math.abs(v[4]))));
  const unit = Math.pow(10, Math.floor(Math.log10(extent || .01)));
  const limit = Math.ceil(extent * 1.07 / unit) * unit || .01;
  const pos = number => 50 + 50 * number / limit;
  byId("min").textContent = "−" + +limit.toPrecision(4);
  byId("max").textContent = "+" + +limit.toPrecision(4);
  rows.forEach((row, i) => {
    row.hidden = !show(row);
    if (row.hidden) return;
    const [a,b,d,low,high,p,n] = values[i];
    row.querySelector(".points").textContent = a.toFixed(5) + " − " + b.toFixed(5);
    row.querySelector(".estimate strong").textContent = signed(d);
    row.querySelector(".estimate small").textContent = "[" + signed(low) + ", " + signed(high) + "]";
    row.querySelector(".p").textContent = p.toFixed(4);
    row.querySelector(".n").textContent = n.toLocaleString("en-US");
    row.style.setProperty("--low", pos(low) + "%");
    row.style.setProperty("--span", (pos(high) - pos(low)) + "%");
    row.style.setProperty("--point", pos(d) + "%");
  });
  byId("status").textContent = category.value + "　" + metric.value + "　·　" + active.length + " 组比较";
}
[metric, category, focusOnly].forEach(control => control.addEventListener("change", draw));
byId("reset").addEventListener("click", () => {
  metric.selectedIndex = category.selectedIndex = 0;
  focusOnly.checked = false;
  draw();
});
draw();
byId("chart").hidden = false;
</script></body></html>
""")


if __name__ == "__main__":
    html = render(SOURCE.read_bytes())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8", newline="\n")
