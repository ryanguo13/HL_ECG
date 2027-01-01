"""Rebuild the offline fit-only comparison from the three published summaries."""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean


PUBLIC = Path(__file__).resolve().parents[2] / "arena/next"
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
GROUPS = ("HYP_CD", "HYP_no_STTC", "STTC_MI", "STTC_no_MI", "HYP_other", "MI_only", "CD_other")
CANDIDATES = ("A", "B", "C", "D", "E")
NAMES = {
    "T": "完整基线", "A": "逐拍电压与传导", "A0": "单模板电压与传导",
    "B": "同拍复极关系", "B0": "复极边际统计", "C": "早期除极的空间次序",
    "C0": "单导联最大负面积", "D": "重复传导形态", "D0": "单模板传导",
    "D1": "去除连续性", "E": "分层等权排序", "F": "原频率排序", "X": "心拍同步与节律",
}
JOINT = ("A", "A0", "B", "B0", "C", "C0", "D", "D0", "D1")
ROSTER = set(NAMES) | {key + "_joint" for key in JOINT}


def _check(value, target, key, tol=1e-12):
    if not isclose(value, target, rel_tol=0, abs_tol=tol):
        raise ValueError(f"Inconsistent public values for {key}")


def snapshot(root=PUBLIC):
    """Keep aggregates only. Reconcile fold means, totals and publication rounding."""
    data = {k: json.loads((root / f"grouped_{k}.json").read_bytes()) for k in ("first", "second")}
    with (root / "lineage.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(ROSTER) or {r["arm"] for r in rows} != ROSTER:
        raise ValueError("Expected all 22 distinct arms")
    if data["first"]["summary"]["T"] != data["second"]["summary"]["T"]:
        raise ValueError("Inconsistent T baseline")
    gates = {k: v for phase in data.values() for k, v in phase["decisions"].items()}
    if set(gates) != set(CANDIDATES) or any(g["pass_fit"] or g["checks"]["macro"] for g in gates.values()):
        raise ValueError("The published no-advance conclusion has changed")
    baseline = data["first"]["folds"]["T"]
    sizes = [row["n"] for row in baseline]
    arms = {}
    for row in rows:
        key = row["arm"]
        phase = data[row["phase"]]
        s, folds = phase["summary"][key], phase["folds"][key]
        role = "candidate" if key in gates else "baseline" if key == "T" else "control"
        if row["role"] != role or row["gate"] != ("stop" if key in gates else ""):
            raise ValueError(f"Unexpected lineage role or verdict for {key}")
        if [f["fold"] for f in folds] != list(range(5)) or [f["n"] for f in folds] != sizes:
            raise ValueError(f"Unexpected fold order or sizes for {key}")
        delta = [f["macro"]["delta_auroc"] for f in folds]
        _check(fmean(delta), s["delta"], key)
        _check(fmean(f["macro"]["auroc"] for f in folds), s["auroc"], key)
        _check(sum(v > 0 for v in delta), s["positive_folds"], key)
        _check(int(row["folds_up"]), s["positive_folds"], key)
        for field, label in (("fit_group_macro_auroc", "auroc"), ("fit_group_macro_auprc", "auprc"),
                             ("delta_vs_T", "delta")):
            _check(float(row[field]), s[label], key, 5.1e-11)
        for label in CLASSES:
            _check(fmean(f["classes"][label]["delta_auroc"] for f in folds), s["by_class"][label], key)
        hard = {}
        for group in GROUPS:
            g = s["groups"][group]
            for k in ("rate", "delta_rate"):
                _check(fmean(f["groups"][group][k] for f in folds), g[k], key)
            for k in ("fixed", "introduced"):
                _check(sum(f["groups"][group][k] for f in folds), g[k], key)
            hard[group] = {k: g[k] for k in ("rate", "delta_rate", "fixed", "introduced")}
        counts = {}
        for k in ("fp", "fn", "wins", "losses", "both_wrong"):
            counts[k] = int(row[k])
            _check(counts[k], s["decisions"][k], key)
            _check(counts[k], sum(f["decisions"][k] for f in folds), key)
        base = key.removesuffix("_joint")
        arms[key] = dict(title=NAMES[base] + (" · 固定同一正则" if key.endswith("_joint") else ""),
                         role=role, phase=row["phase"], auroc=s["auroc"], auprc=s["auprc"],
                         delta=s["delta"], up=s["positive_folds"], fold_delta=delta,
                         class_delta={k: s["by_class"][k] for k in CLASSES},
                         groups=hard, counts=counts, checks=gates[key]["checks"] if key in gates else {},
                         max_bytes=int(row["max_bytes"]), p95_ms=float(row["mean_fold_cpu_p95_ms"]))
    return dict(n=sum(sizes), fold_n=sizes, arms=arms)


def render(root=PUBLIC):
    compact = json.dumps(snapshot(root), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return _PAGE.replace("@@DATA@@", compact.replace("<", "\\u003c"))


_PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>HL_ECG · 患者分组五折对照</title>
<style>
:root{--bg:#f4f6f5;--paper:#fff;--ink:#142e37;--sub:#516972;--rule:#d8e1e0;--faint:#edf2f1;--good:#006e59;--bad:#a43725;--accent:#15577b;--goal:#936019;--mono:Consolas,"SFMono-Regular",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Segoe UI","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:24px 34px 40px}
.top,.flex,.selectbar,.footer{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
.top{border-bottom:1px solid #bdcdcc;padding-bottom:16px;color:var(--sub);font-size:13px}
.brand{display:flex;align-items:center;gap:10px;font-size:14px;letter-spacing:.03em}
.brand b{font:700 17px var(--mono);color:var(--ink)}
.scope{font-weight:650;color:var(--accent)}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(26px,3.3vw,36px);letter-spacing:-.025em;line-height:1.3;margin:24px 0 7px}
h2{font-size:19px;line-height:1.5}
h3{font-size:16px}
.muted,small,.note,.footer{color:var(--sub)}
.note,small,.footer{font-size:13px}
.num,.key,.delta{font-family:var(--mono);font-variant-numeric:tabular-nums}
.positive{color:var(--good)}
.negative{color:var(--bad)}
.unchanged{color:var(--sub)}
button,select{font:inherit;color:inherit;cursor:pointer}
:is(button,select,summary):focus-visible{outline:3px solid #2b78b2;outline-offset:3px}
.quick{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin:20px 0}
.quick button{display:grid;text-align:left;grid-template-columns:auto 1fr;align-items:center;gap:4px 9px;border:1px solid #cbd8d7;background:#fff;border-radius:9px;padding:12px 14px;line-height:1.5}
.quick button:hover{border-color:var(--accent)}
.quick [aria-pressed=true]{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);background:#edf5fa}
.quick .key{font-size:18px;font-weight:700}
.quick .delta{font-size:18px;font-weight:650;grid-column:1/-1}
.quick small{font-size:13px;color:var(--sub)}
.selectbar{background:#153640;color:#fff;padding:16px 22px;border-radius:12px 12px 0 0}
.selectbar label{font-weight:650}
.selectbar select{margin-left:12px;color:var(--ink);background:white;border:1px solid transparent;border-radius:6px;padding:8px 9px;max-width:100%;min-width:280px}
.selectbar small{color:#deebed}
.panel{border:1px solid var(--rule);background:white;border-radius:12px;padding:21px 23px;margin-top:14px;min-width:0}
.primary{border-radius:0 0 12px 12px;margin:0}
.metrics{display:grid;grid-template-columns:1.1fr 1fr 1fr 1fr;gap:18px}
.metric{min-width:0}
.metric:not(:first-child){border-left:1px solid var(--rule);padding-left:22px}
.metric b{display:block;font:650 clamp(22px,2.35vw,29px)/1.45 var(--mono);letter-spacing:-.035em}
.metric small{display:block}
.metric .desc{font-size:13px;color:var(--sub)}
.gate{display:flex;align-items:baseline;gap:6px 17px;flex-wrap:wrap;margin-top:15px;padding-top:13px;border-top:1px solid var(--rule);font-size:13px}
.gate strong{font-size:14px}
.intro{display:flex;align-items:baseline;gap:6px 18px;margin:24px 0 0;flex-wrap:wrap}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.chart{--label:61px;--number:96px}
.chart .note{margin-top:4px;min-height:41px}
.axis,.barrow{display:grid;grid-template-columns:var(--label) minmax(0,1fr) var(--number);align-items:center;column-gap:8px}
.axis{font:12px var(--mono);margin:6px 0;color:var(--sub)}
.axis span{display:flex;justify-content:space-between;position:relative}
.axis i{position:absolute;left:50%;transform:translateX(-50%);font-style:normal}
.barrow{min-height:36px}
.barrow .num{text-align:right;font-size:14px;white-space:nowrap}
.barrow .name{font-size:14px}
.barrow+.barrow{border-top:1px solid #f1f4f3}
.track{position:relative;height:13px;background:#f0f4f4;border-radius:2px}
.track:before{content:"";position:absolute;top:-6px;bottom:-6px;left:50%;width:1px;z-index:1;background:#70878b}
.fill{display:block;position:absolute;top:1px;bottom:1px;background:currentColor;border-radius:2px}
.goal{position:absolute;top:-8px;bottom:-8px;border-left:2px dashed #ad761d;z-index:2}
.mean{margin-top:7px;border-top:1px solid #bacac9;padding-top:6px;font-weight:650}
.goaltext{color:var(--goal);margin-top:9px;font-size:13px}
.goaltext:before{display:inline-block;content:"";height:12px;border-left:2px dashed #ad761d;margin-right:8px;vertical-align:-1px}
.subtext{margin-top:12px;border-top:1px solid var(--rule);padding-top:11px}
.legend{font-size:13px;display:flex;gap:16px;flex-wrap:wrap}
.counts{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-top:15px}
.counts b{font:650 23px/1.4 var(--mono);display:block}
table{border-collapse:collapse;width:100%;font-size:14px;margin:13px 0 10px}
th,td{padding:10px 8px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--faint);font-weight:400}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--sub);background:#f3f6f5;font-size:13px}
.focus{background:#edf6f8}
.focus th{font-weight:650;color:#184f65}
.focus th:after{content:"相关";font-size:11px;margin-left:9px;color:var(--accent)}
td{font-family:var(--mono)}
details{padding:15px 0;border-bottom:1px solid #cbd8d7;color:var(--sub);font-size:14px}
summary{cursor:pointer;font-weight:650;color:var(--ink);font-size:15px}
details p{margin-top:8px}
.footer{padding-top:13px;overflow-wrap:anywhere}
@media(max-width:900px){
 main{padding:17px 22px 32px}.panel{padding:17px}.quick button{padding:10px}.quick .delta{font-size:16px}.quick small{font-size:12px}
 .metric:not(:first-child){padding-left:14px}.chart{--label:51px;--number:84px}.barrow .num{font-size:13px}
 .axis,.barrow{column-gap:5px}.axis{font-size:11px}.charts{gap:10px}
}
@media(max-width:760px){
 .charts{grid-template-columns:1fr;gap:0}.metrics{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.metric:nth-child(3){padding:0;border:0}
 .counts{grid-template-columns:repeat(3,1fr)}.chart .note{min-height:0;margin-bottom:14px}
 .selectbar{padding:14px 17px;gap:6px}.selectbar>div{width:100%}.selectbar select{display:block;margin:6px 0 0;width:100%;min-width:0}
 .quick{gap:6px}.quick button{display:flex;flex-direction:column;justify-content:center;gap:3px;padding:8px 3px}.quick small{display:none}.quick .delta{font-size:13px}
 table,tbody{display:block}thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
 tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));padding:10px 8px;gap:8px 4px;border-bottom:1px solid var(--rule)}
 tbody th{grid-column:1/-1;font-weight:650;white-space:normal}
 th,td{border:0;text-align:left;font-size:13px;padding:0}
 td:before{content:attr(data-label);display:block;color:var(--sub);font:12px/1.5 "Microsoft YaHei",sans-serif}
}
@media(max-width:480px){
 main{padding:14px 12px 25px}.top{gap:7px;padding-bottom:12px}.brand{font-size:13px}
 h1{margin-top:17px;font-size:25px}.muted{font-size:14px}.panel{padding:15px 13px}
 .quick{margin:15px 0;gap:4px}.quick button{border-radius:6px}.quick .delta{font-size:11px;letter-spacing:-.045em}
 .metric b{font-size:21px}.metric .desc,.note{font-size:12px}.metrics{gap:10px}
 .counts b{font-size:20px}.flex{gap:5px}.chart{--number:82px;--label:47px}.axis{font-size:10px}
 .barrow .name{font-size:13px}.footer{gap:6px}.gate{gap:5px 12px}
}
@media(max-width:350px){.quick .delta{font-size:10px}.metric b{font-size:19px}.axis{font-size:9px}td{font-size:12px}}
</style>
</head>
<body>
<main>
  <header class="top"><div class="brand"><b>HL_ECG</b> 患者分组五折对照</div><span class="scope" id="scope">仅限 fit · 五折外层验证</span></header>
  <h1>五个候选均未晋级，保留 T</h1>
  <p class="muted" id="lead"></p>
  <nav class="quick" id="quick" aria-label="切换正式候选，数值为相对 T 的宏平均差"></nav>
  <div class="selectbar">
    <div><label for="arm">全部 22 支</label><select id="arm"></select></div>
    <small id="role"></small>
  </div>
  <section class="panel primary" aria-label="当前策略汇总" aria-live="polite">
    <div id="metrics" class="metrics"></div>
    <div id="gate" class="gate"></div>
  </section>
  <div class="intro"><h2>AUROC 变化</h2><div class="legend"><span class="positive">＋ 高于 T</span><span class="negative">− 低于 T</span><span>两图同尺度，随策略调整</span></div></div>
  <div class="charts">
    <section class="panel chart">
      <h3>五个外折</h3>
      <p class="note">每折分别计算五类的宏平均。晋级线只用于五折均值。</p>
      <div id="folds"></div>
      <div class="goaltext">宏平均晋级线 +0.001000</div>
    </section>
    <section class="panel chart">
      <h3>五个诊断类别</h3>
      <p class="note">每类先算同折差，再对五折等权平均。</p>
      <div id="classes"></div>
      <p class="note subtext" id="floor"></p>
    </section>
  </div>
  <section class="panel">
    <div class="flex"><h2>固定 0.5 阈值下的改判</h2><span class="note">每条记录的每个标签分别计数</span></div>
    <div id="counts" class="counts"></div>
  </section>
  <section class="panel">
    <div class="flex"><h2>困难组的逆序变化</h2><div class="legend"><span class="positive">− 逆序减少</span><span class="negative">＋ 逆序增加</span></div></div>
    <p class="note" id="groupnote"></p>
    <table aria-label="各困难组的逆序率、相对 T 的百分点变化和配对改动">
      <thead><tr><th scope="col">比较组</th><th scope="col">T 逆序率</th><th scope="col">当前逆序率</th><th scope="col">变化（百分点）</th><th scope="col">修复对数</th><th scope="col">新增对数</th><th scope="col">净修复对数</th></tr></thead>
      <tbody id="groups"></tbody>
    </table>
    <p class="note">阳性排在阴性之后计 1 对，同分计半对。逆序率按折等权平均，修复和新增按折求和，两者的变化方向可能不同。分组会重叠，不能相加。</p>
  </section>
  <details>
    <summary>验证口径与分组定义</summary>
    <p>仅使用 fit 的五个患者互斥外折。每折重拟合词典、统计量与分类头，外折留出记录不参与选参。此页未使用开发集或独立测试集。图中外折编号为 0 至 4，与数据集官方折号无关。</p>
    <p>AUROC 使用校准前原始分数。所有差值均为当前策略减 T。宏平均增益须至少为 +0.001，至少 4 折为正，每类平均差不得低于 −0.002。正式候选还须通过各自的困难组与机制检验。后缀 _joint 表示新增观测块和原始块采用相同的正则强度。</p>
    <p>NORM 为正常，MI 为心肌梗死，STTC 为 ST/T 改变，CD 为传导障碍，HYP 为心肌肥厚。伴随标签仅用于离线分组。仅 MI 组的阳性只含 MI。CD 或 HYP 合并其他异常组的阳性须同时带有至少一种其他异常。这三组的正负两侧均排除 NORM，阴性均为不含目标标签的记录。</p>
    <p>阈值判断用校准概率严格大于 0.5。改对指 T 错而当前策略正确，改错则相反。净改对为两者之差。部署体积计推理源码、数值参数及五个占位阈值，取各外折最大值。延迟为各折单线程 CPU P95 的均值。</p>
  </details>
  <footer class="footer"><span id="deploy"></span><span>数据源 · grouped_first.json / grouped_second.json / lineage.csv</span></footer>
  <noscript>请启用本地 JavaScript 以切换策略和查看各项差值。</noscript>
</main>
<script id="data" type="application/json">@@DATA@@</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const {n,arms} = JSON.parse(el("data").textContent);
const T = arms.T, goal = .001;
const candidates = ["A","B","C","D","E"];
const related = {A:["HYP_CD","HYP_no_STTC"],B:["STTC_MI"],C:["MI_only"],D:["CD_other"],
                 E:["HYP_other","STTC_MI"],F:["HYP_other","STTC_MI"],X:["CD_other"],T:[]};
const groups = {HYP_CD:"伴 CD 的 HYP",HYP_no_STTC:"无 STTC 的 HYP",STTC_MI:"伴 MI 的 STTC",
  STTC_no_MI:"无 MI 的 STTC",HYP_other:"HYP 合并其他异常",MI_only:"仅 MI 对其他异常",CD_other:"CD 合并其他异常"};
const checks = {macro:"宏平均增益",folds:"上升折数",class_floor:"单类下限",target:"目标组逆序率",
 no_STTC:"无 STTC 组",vs_template:"优于单模板",vs_marginal:"优于边际统计",fp_tradeoff:"漏报与误报",
 group_vs_T_and_F:"困难组优于 T 和 F",macro_vs_F:"宏平均优于 F",class_gain:"目标类增益"};
const roles = {candidate:"正式候选",control:"对照",baseline:"基线"};
const sign = x => x > 0 ? "+" : x < 0 ? "−" : "";
const value = (x,d=6) => x!==0 && Math.abs(x)<.5*10**-d ? sign(x)+Math.abs(x).toExponential(1) : sign(x)+Math.abs(x).toFixed(d);
const tone = x => x>0 ? "positive" : x<0 ? "negative" : "unchanged";
const count = x => x.toLocaleString("zh-CN");
const net = x => sign(x) + count(Math.abs(x));
const badge = (x,txt) => `<span class="num ${tone(x)}">${txt}</span>`;
const line = (label,txt,desc,css="") => `<div class="metric"><small>${label}</small><b class="${css}">${txt}</b><span class="desc">${desc}</span></div>`;
function bars(entries,scale,mean){
  const tick = scale.toFixed(4);
  const axis = `<div class="axis"><b></b><span>−${tick}<i>0</i>+${tick}</span></div>`;
  function row(label,x,isMean=false){
    const width = Math.abs(x)/scale*50;
    const left = x<0 ? 50-width : 50;
    const gate = isMean ? `<span class="goal" style="left:${50+50*goal/scale}%"></span>` : "";
    return `<div class="barrow ${isMean?"mean":""}"><span class="name">${label}</span>
      <span class="track" aria-hidden="true"><span class="fill ${tone(x)}" style="left:${left}%;width:${width}%"></span>${gate}</span>
      ${badge(x,value(x))}</div>`;
  }
  return axis + entries.map(([k,x])=>row(k,x)).join("") + (mean===undefined?"":row("均值",mean,true));
}
function choose(key){
  const a = arms[key], c = a.counts, family = key[0];
  el("arm").value = key;
  for(const b of el("quick").querySelectorAll("button")) b.setAttribute("aria-pressed",String(b.value===key));
  el("role").textContent = (a.phase==="first"?"第一批":"第二批")+" · "+roles[a.role]+(a.role==="candidate"?" · 未晋级":"");
  el("metrics").innerHTML =
    line("Macro-AUROC",a.auroc.toFixed(6),"T 为 "+T.auroc.toFixed(6))+
    line("相对 T 的宏平均差",value(a.delta),"晋级要求 ≥ +0.001000",tone(a.delta))+
    line("上升折数",a.up+" / 5",key==="T"?"全部持平":"至少 4 折上升")+
    line("Macro-AUPRC",a.auprc.toFixed(6),"T 为 "+T.auprc.toFixed(6));
  const fail = Object.keys(a.checks).filter(k=>!a.checks[k]).map(k=>checks[k]);
  el("gate").innerHTML = a.role==="candidate"
    ? `<strong class="negative">未通过</strong><span>${fail.join("、")}</span>`
    : `<strong>${roles[a.role]}</strong><span>${key==="T"?"其余策略均与同一外折的 T 比较。":"用于检查机制或正则强度，不参加晋级。"} </span>`;
  const classes = Object.entries(a.class_delta);
  const scale = Math.ceil(Math.max(goal,...a.fold_delta.map(Math.abs),...Object.values(a.class_delta).map(Math.abs))*11000)/10000;
  el("folds").innerHTML = bars(a.fold_delta.map((x,i)=>["外折 "+i,x]),scale,a.delta);
  el("classes").innerHTML = bars(classes,scale);
  const low = classes.reduce((p,q)=>p[1]<q[1]?p:q);
  el("floor").innerHTML = (key==="T"?"五类均与自身持平。":`最低为 ${low[0]} ${badge(low[1],value(low[1]))}。`)+"单类下限为 −0.002000。";
  const cols = [["改对",count(c.wins),"positive"],["改错",count(c.losses),"negative"],
    ["净改对",net(c.wins-c.losses),tone(c.wins-c.losses)],["共同错误",count(c.both_wrong),""],["误报",count(c.fp),""],["漏报",count(c.fn),""]];
  el("counts").innerHTML = cols.map(([k,v,cl])=>`<div><small>${k}</small><b class="${cl}">${v}</b></div>`).join("");
  const first = related[family], keys = first.concat(Object.keys(groups).filter(k=>!first.includes(k)));
  el("groupnote").textContent = key==="T"?"基线与自身比较，变化量均为零。":"相关组置顶。逆序率越低越好，净修复对数为修复减新增。";
  el("groups").innerHTML = keys.map(k=>{
    const g = a.groups[k], improvement = g.fixed-g.introduced;
    return `<tr class="${first.includes(k)?"focus":""}"><th scope="row">${groups[k]}</th>
      <td data-label="T 逆序率">${(100*T.groups[k].rate).toFixed(4)}%</td>
      <td data-label="当前逆序率">${(100*g.rate).toFixed(4)}%</td>
      <td data-label="变化（百分点）" class="${tone(-g.delta_rate)}">${value(100*g.delta_rate,5)}</td>
      <td data-label="修复对数">${count(g.fixed)}</td><td data-label="新增对数">${count(g.introduced)}</td>
      <td data-label="净修复对数" class="${tone(improvement)}">${net(improvement)}</td></tr>`;
  }).join("");
  el("deploy").textContent = key+" · 最大部署体积 "+count(a.max_bytes)+" B · 平均单折 P95 "+a.p95_ms.toFixed(3)+" ms";
}
el("scope").textContent = `仅限 fit · ${count(n)} 条记录 · 五折外层验证`;
el("lead").textContent = `正式候选中，C 的增益最大。五折均高于 T，宏平均 AUROC 提升 ${arms.C.delta.toFixed(6)}，低于晋级所需的 0.001。`;
const options = [["正式候选",candidates],["基线与机制对照",["T","A0","B0","C0","D0","D1","F","X"]],
                 ["固定同一正则",Object.keys(arms).filter(k=>k.endsWith("_joint")).sort()]];
el("arm").innerHTML = options.map(([label,keys])=>`<optgroup label="${label}">${keys.map(k=>`<option value="${k}">${k} · ${arms[k].title}</option>`).join("")}</optgroup>`).join("");
el("arm").addEventListener("change",event=>choose(event.target.value));
el("quick").innerHTML = candidates.map(k=>`<button type="button" value="${k}" aria-label="${k} ${arms[k].title}，宏平均差 ${value(arms[k].delta)}">
 <span class="key">${k}</span><small>${["电压与传导","同拍复极","早期除极","重复传导","分层排序"][candidates.indexOf(k)]}</small>
 <span class="delta ${tone(arms[k].delta)}">${value(arms[k].delta)}</span></button>`).join("");
for(const button of el("quick").querySelectorAll("button")) button.addEventListener("click",()=>choose(button.value));
choose("C");
</script>
</body>
</html>
'''


if __name__ == "__main__":
    (PUBLIC / "view.html").write_text(render(), encoding="utf-8", newline="\n")
