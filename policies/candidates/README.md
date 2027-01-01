# Phase 3 候选复现

先阅读 [预注册及裁决次序](../../arena/ideas.md)、[种子错例](../../arena/seed_v0/research.md) 与 [评测协议](../../harness/README.md)。五个分支共享种子观测量。每个分支单独训练，推理时无需读取其他策略的参数、概率或数据。

| 分支 | 训练和部署内容 | 指标口径 |
| --- | --- | --- |
| F2 | RR 间期、相位对齐的中位心拍、相对中位拍偏差最大的心拍 | 固定特征的精确留一 |
| F3 | 自检锚点、电压组合、间期、分区 Q 波、ST/T 和近似空间向量角度 | 固定特征的精确留一 |
| F4 | 解析小波包络、跨频带调制和分带对数协方差，沿用种子质量权重 | 固定特征的精确留一 |
| F1 | 拟合 PCA 和对角高斯混合词典，编码局部一阶与二阶残差 | 条件留一，整个 fit 共用同一无监督词典 |
| F5 | 在基础分数和波形门控量上拟合闭式残差复查器 | 固定惩罚值，内外两层留一 |

F2、F3、F4 由构建器把对应目录的 `extension.py` 与种子程序合成一份源码。F1 和 F5 还需定制训练流程，通过各自的 `builder.py` 拼装。最终部署体积按实际执行的整份推理源码及参数、阈值文件核算。所有输入均由评测底座提供。

## 单个分支

以下以 F2 为例。在仓库根目录执行。其他分支换成相应代号。每次创建新的输出目录，工具会拒绝覆盖缓存和既有登记。

```powershell
$python = 'C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe'
& $python -B -m scripts.build_candidate F2
& $python -B scripts/check_context_window.py
& $python -B -m harness.evaluate_policy results/cache/sources/F2 --save F2
```

若刷新最佳成绩，按预注册删去一个特征块并从头重拟合。删减前后独立选参。F5 的两个惩罚值固定，不重复搜索。

```powershell
& $python -B -m scripts.build_candidate F2 --prune
& $python -B scripts/check_context_window.py
& $python -B -m harness.evaluate_policy results/cache/sources/F2_pruned --save F2_pruned
```

## 登记和配对

首次登记须先按 [种子说明](../seed_v0/README.md) 创建种子缓存。若 Git 已包含相应登记，只需对新生成的缓存调用 `scripts.record_run.verify` 核对源码、参数、部署大小、标签顺序、阈值及指标。延迟取决于机器和后台负载。

```powershell
& $python -B -m scripts.record_run F2 results/cache/sources/F2 --stage P3 --parent seed_v0
& $python -B -m scripts.record_run F2_pruned results/cache/sources/F2_pruned --stage P3 --parent F2
& $python -B -m scripts.compare_runs policies/seed_v0 results/cache/sources/F2
& $python -B -m scripts.compare_runs results/cache/sources/F2 results/cache/sources/F2_pruned
& $python -B -m scripts.replay_pairs F2 F2_pruned
```

`program_ledger.json` 固定回放种子的十组极端错例。按五类原始得分和概率核查每条记录，并把“错例减去异真值正确对照”的原始分数差拆成两部分。第一部分用重新拟合的权重乘以种子特征差，第二部分用新增特征及其权重计算。两部分相加须能恢复该策略自己的原始分数差。这个分解不能解释不同策略间的因果效应。

`arena/comparisons/` 保存从基准到挑战者的完整改对、改错和始终错的行号，使用 dev 零起顺序。每行可有多个标签判断。阈值变化可能改变决策，因此同时报告各自的最优 F1 阈值与统一的 0.5 阈值。

当八个主比较策略均已登记且同名缓存完整时，用下列命令核对 28 组配对并重建汇总。F4 附加脚本按种子的质量权重分组，并复核剔除极端个例后的 STTC 排序。其结果包含分组统计，不保存波形。

```powershell
& $python -B -m scripts.family_summary seed_v0 F2 F2_pruned F3 F3_pruned F4 F1 F5
& $python -B -m scripts.quality_subgroups F4
```
