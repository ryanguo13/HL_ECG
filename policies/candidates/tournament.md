# Phase 4 复现与审计

## 固定输入

第一轮以[完整 F3](../../arena/F3/metrics.json)为父本。参见[预注册](../../arena/ideas.md)和[上一阶段复现说明](README.md)。每次运行只给评测器一个两文件目录。四支各自从父本生成一份独立程序，全部参数从 fit 重新学习，推理只输入一条原始波形。X 添加相位同步和节律，Y 添加 fit 词典残差，Z 添加分频空间关系，W 只增加一个电压交互。

从新检出目录开始时先复现父本及本轮四支。已有同名缓存时，先用 `scripts.tournament.checked_run` 核实登记。构建器、评测器和登记脚本都拒绝覆盖已有输出。运行期间不要在其他终端并行加载 fit。开发时在启动每个评测前查看主会话的上下文监控，达到交接门槛立即收尾。

```powershell
$python = 'C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe'
& $python -B -m scripts.build_candidate F3
& $python -B scripts/check_context_window.py
& $python -B -m harness.evaluate_policy results/cache/sources/F3 --save F3
& $python -B -c "from scripts.tournament import checked_run, ROOT; checked_run(ROOT, 'F3')"
```

## 单个分支与删减

以下以 X 为例。四支全部跑完后再选一次冠军。只有新分支需要用 `scripts.record_run` 登记，复现已入库结果跳过登记，直接核对。重跑延迟受负载影响，历史登记保留首次值。

```powershell
& $python -B -m scripts.build_round X
& $python -B scripts/check_context_window.py
& $python -B -m harness.evaluate_policy results/cache/sources/X --save X
& $python -B -c "from scripts.tournament import checked_run, ROOT; checked_run(ROOT, 'X')"
```

对胜者使用 `--prune`，缓存名加 `_pruned`。若新增块导致主指标下降，额外使用 `--block`，缓存名加 `_block`。分块对照只用于归因。它保持相同推理代码，用父本惩罚的五个值和新增块的三个相对倍数，按 fit 留一误差选取一组。每条受试记录的五个留一分数都来自同一组惩罚。含词典的策略在整个 fit 上学习一次无监督词典，因此其岭回归留一以该词典为条件。

新登记的调用形式为 `python -B -m scripts.record_run X results/cache/sources/X --stage P4R1 --parent F3`。删减版与分块对照都以对应完整分支为登记父节点。旁路归因对照不得参加四选一。

## 复核流程

```powershell
& $python -B -m scripts.tournament 1
# 按上面的步骤重拟合四选一胜者的删减版，随后复核。
& $python -B -m scripts.tournament 1 --pruned
& $python -B -m scripts.round_summary 1
```

第一条命令对父本和四支检验 10 组配对，加入删减版后共 15 组。每次复核都会重算已有的逐行决定和汇总并检查一致性。晋级按未舍入的 dev Macro-AUROC，删减版还须满足字节数更少。配对中的一条记录可以贡献多个标签判断。

首次建立程序账本时执行 `python -B -m scripts.round_replay F3 arena/seed_v0/program_ledger.json W X Y Z`，可在末尾追加胜者的删减版。此命令只为缺少程序账本的候选执行。它逐值核对抽选记录的父本前缀、推理输出和原始分差。每项贡献都是在同一个重拟合头中计算。原始分差可以相加，概率差不能这样分解。

## 第二轮

父本为完整 Y。R 在 Y 上附加 X 的全部同步观测，S 附加六带对数协方差，T 对形态量添加有界奇、偶函数，U 按自检锚点分窗汇总同一词典的一阶残差。U 使用相对锚点的半开区间 −80 至 100 ms 和 100 至 400 ms，后一拍的 QRS 窗可截断前一拍的复极窗。部署不访问其他候选的分数或权重。

使用同一构建器和评测器，将登记阶段换为 `P4R2`，完整分支登记父本为 Y。正式评测后按下列顺序复核。已有 Y 近邻记录时直接使用它。首次建立记录可执行 `python -B -c "from scripts.round_replay import neighbors; print(neighbors('Y'))"`，它会回放全部 dev 预测，不会覆盖 Y 在第一轮的程序账本。

```powershell
& $python -B -m scripts.tournament 2
# 完成胜者的删减重拟合及登记后再执行后续命令。
& $python -B -m scripts.tournament 2 --pruned
& $python -B -m scripts.round_summary 2
& $python -B -m scripts.round2_mechanisms
& $python -B -m scripts.round_replay Y arena/Y/neighbors.json R S T U
```

回放时另加入胜者的删减版。机制核查中的 factorial 比较 F3、X、Y、R 四格，probe 检验只加分带对数协方差的 S 在 Z 和 Y 各自独有修复中的表现。S 没有 Z 的包络，两者的观察量不同。

## 数据边界

所有评测只用 fit 和 dev。两次预测分别按正序、逆序独立执行，要求概率逐位一致。源码、压缩权重和五个阈值均计入部署字节。只提交可复现的程序与去标识账本。工作缓存和逐条预测保留在本地被忽略的 `results/cache/`。完整目录经 [Phase 1 评测底座](../../harness/README.md) 审计，本文所有命令均不会解锁终测。
