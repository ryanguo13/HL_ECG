# 复现 Gen-4 的 fit 分组验证

[裁决报告](research.md) · [预注册](preregister.md) · [第二批条件](second.md) · [折分摘要](split.json) · [逐臂登记](lineage.csv)

继续到 Gen-5 时，先完成本页的原始 fit 分组验证、C 和近邻复盘。保留同一 PowerShell 会话及 `Invoke-GroupedFitStep` 函数，再按 [G 的复现步骤](order_research.md#复现与部署)运行。H 用原 T 和 C 的同折预测，并读取 G 作为对照。H 不将 G 的观测或分数用于训练。八格消融中间的六支无需参与 G、H 的计算。

## 数据边界与版本

在仓库根目录用 PowerShell 运行。仅复用只读解释器。本轮实际环境为 Python 3.12.14、NumPy 2.2.6、SciPy 1.16.3、scikit-learn 1.7.2，Windows，i5-12600KF。分组、样本顺序和时间开销都应在注明环境的前提下比较。不同机器的浮点运算、压缩包字节和推理时间可能有差异。

评测入口 [split.py](../../scripts/next_hl/split.py) 使用底座的版本、分组投影、诊断码与批读取函数。只读取官方 1–8 折的记录组。分组投影用于核对资产、排序和患者互斥，进入策略的只有单条波形，训练另用五列目标。未加载官方 9、10 折的记录或既有终测归档。不得运行正式终测入口。所有逐条结果和索引位于被忽略的 `results/cache/next_hl/`，不纳入版本库。

原 T 登记分数的单独复核使用历史 `results/cache/T/fit_diagnostics.npz` 和 `weights.npz`，只读这两项历史缓存。缺少它们时，仍可从原始 fit 波形复现全部新五折实验。历史核查使用登记留一表重算指标，另抽 12 条波形检查特征、截距、标定和留一恒等式。历史文件未保存完整帽矩阵对角线，不能从中独立还原全部留一计算。该进程与外折训练互不传递权重或观测。

## 只用公开结果检查

以下命令不需要原始数据。测试仅使用合成输入或已提交的公开聚合结果。总表生成器逐折核对基准一致性、门槛、模型部署证据和样本计数。新表记录分组验证，不向原有 `arena/lineage.csv` 的条件留一及 dev 字段填入不兼容的数值。

```powershell
$python = 'C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$nextTests = (Get-ChildItem tests/test_next_*.py).FullName
& $python -B -m pytest -q -W error $nextTests
& $python -B -m scripts.next_hl.ledger
& $python -B -m scripts.next_hl.view
```

## 从原始 fit 重建

以下顺序复现已完成的实验。重新计算会更新本轮私有缓存。波形映射约 3.82 GiB，15 套 Fisher 观测约 1.47 GiB，另有固定观测、新块、网格分数及外折参数。用分片和内存映射限制工作集。词典与观测用 5 个进程，附加特征用 4 个进程，进程内各限单线程，求解使用 4 个 BLAS 线程。实际首轮在约 73 秒内完成 15 个词典和 70 个分片，首批网格与校准约 90 秒，第二批约 39 秒。这里只给出分项耗时，不含原始数据读取、附加观测、评测和审计。

```powershell
function Invoke-GroupedFitStep {
    param([string]$Module, [string[]]$Arguments = @())
    $context = & $python -B scripts/check_context_window.py --json | ConvertFrom-Json
    if ($context.handoff_required) { throw 'Stop for the repository handoff protocol.' }
    & $python -B -W error -u -m "scripts.next_hl.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed module $Module" }
}

Invoke-GroupedFitStep split
Invoke-GroupedFitStep observe prepare
# 可选的独立历史登记检查。缺少旧 T 缓存时跳过这一行。
Invoke-GroupedFitStep historical
Invoke-GroupedFitStep observe run
Invoke-GroupedFitStep blocks A,B
Invoke-GroupedFitStep nested first
Invoke-GroupedFitStep decide first
```

`prepare` 只从已筛选的 fit 读取波形，先用 48 条训练波形及 12 条留出波形做接线检查。此临时词典不进入正式验证。`run` 严格按每个训练子集的原始顺序抽取 T 的 512 条词典样本。每条波形的无拟合描述量只需计算一次，各词典独立编码。每个分片的首条记录用 15 套单条推理核验。词典、波形、折分和观测分片均有摘要，防止部分更新后混用。本轮重新生成一次，70 份分片全部逐字节一致。

按首批 T 的结果，C、D 两项条件均在 5/5 折满足，才执行下列第二批。第二批的 X 使用历史 X 的观测定义，按新折分独立拟合。分层成对目标 E 未晋级，不执行观测与 E 合用的四格实验。无候选晋级，因此没有 dev 阶段命令。

```powershell
Invoke-GroupedFitStep blocks C,D,X
Invoke-GroupedFitStep nested C,D
Invoke-GroupedFitStep decide second
Invoke-GroupedFitStep verify
Invoke-GroupedFitStep neighbors
& $python -B scripts/check_context_window.py
& $python -B -c "import json,pathlib; from scripts.next_hl.overlap import summarize,index,OOF; p=pathlib.Path('arena/next/overlap_grouped.json'); assert summarize(*index(),list('ABECDX'),OOF)==json.loads(p.read_bytes())"
```

`decide` 遇到已发布结果时核对内容，拒绝静默覆盖差异。`overlap` 的命令行首次生成方式为 `python -B -m scripts.next_hl.overlap A B E C D X`，已发布文件存在时只用上面的内存比较。若重新计时，可运行以下命令。计时文件与总表会随机器负荷变化，需将新测值与已登记值分开解释。

```powershell
Invoke-GroupedFitStep deploy first
Invoke-GroupedFitStep deploy second
Invoke-GroupedFitStep ledger
Invoke-GroupedFitStep view
```

## 复核范围

- [110 个外折模型的复核](replay.json)覆盖 22 个方案 × 5 折。逐一核对网格选择、内层校准、留出分数及概率摘要。在原始正规方程上校验分块岭解，以各正负层的得分投影校验 E/F 配对解，未重新构造成对设计矩阵。最大方程残差分别为 8.40×10⁻¹² 以下和 1.40×10⁻¹⁵ 以下。重新计算全部留出概率的最大绝对差为 3.34×10⁻¹⁵ 以下。
- [首批部署](deploy_first.json)与[第二批部署](deploy_second.json)按每外折 32 条等距留出记录执行底座原生正反序校验。各次预测用独立的单条数据副本。相同源码、相同外折且压缩参数完全一致时复用计时，并核对两份独立的概率缓存。正反序逐位一致，单条推理相对批量缓存的最大绝对误差低于 1.6×10⁻¹⁴。每支的 P95 基于抽样，不能代替全量部署压测。
- 体积统计包含独立推理源码、压缩权重和五个 0.5 阈值的 NPY 文件。C、D 包含 A 的公共代码。对照与完整版共用测量函数，有些删列对照仍计算随后丢弃的量，因而不能将列数减少直接解读成延迟收益。所有已测部署包都小于 64 MB。
- [共同损失](overlap_grouped.json)与[近邻诊断](neighbors.json)均按外折内记录配对。没有进行跨折排名，也没有公开任何本轮逐条预测、训练索引或原始波形。

## Gen-5 连续 QRS 相位与导联间转向

运行 G 后再执行下列命令。四支及各自的等惩罚版本均用独立名称。每份 H 观测先核对前 93 列与 C 完全一致，再核对有向和绝对面积的相位列、有限性及面积上界。原始批量与独立单条推理都只读 fit 波形。登记脚本只依赖公开汇总。重测延迟会改变部署文件及表中相应字段。

```powershell
Invoke-GroupedFitStep blocks H
Invoke-GroupedFitStep trajectory fit
Invoke-GroupedFitStep trajectory score
Invoke-GroupedFitStep trajectory replay
Invoke-GroupedFitStep trajectory pairs
Invoke-GroupedFitStep deploy trajectory
Invoke-GroupedFitStep trajectory_ledger
```
