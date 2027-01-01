# HL_ECG

将 **Heuristic Learning（启发式学习，HL）** 范式应用于 **12 导联心电图（ECG）诊断**的基础实验仓库。本项目灵感源自 Jiayi Weng (`trinkle23897`) 的文章 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/#zh)，依托本地 `PTB-XL` v1.0.3 数据集与 [`MyCAD`](file:///C:/Users/jguo121/Documents/MyCAD) 神经网络基准体系，探索**零神经网络、零反向传播、零预训练权重、推理期零 Token** 的纯代码与非神经网络统计策略能达到怎样的诊断精度、可解释性与压缩比。

> **完整研究与工程规划书请见：[PLAN.md](./PLAN.md)**

## 当前状态

**Phase 4 已完成，Fold 10 仍封存。** 从完整 F3 出发，[第一轮](arena/round1/research.md)晋级 Y，[第二轮](arena/round2/research.md)晋级完整 T。T 在 Fold 9 的 Macro-AUROC 为 0.92706029。三个档位均为单策略，按实际源码、参数和阈值合计字节。下表的 Y、T 和 T_pruned 留一分数均以固定 fit 词典为条件。

[评测说明](harness/README.md) · [种子复现](policies/seed_v0/README.md) · [候选复现](policies/candidates/README.md) · [两轮复现](policies/candidates/tournament.md) · [部署前沿](arena/pareto.md)

开发集结果见 [28 组候选配对比较](arena/family_summary.md)。各分支的研究账本记录了结构改动、错例与局限。

[F1 局部词典](arena/F1/research.md) · [F2 心拍同步](arena/F2/research.md) · [F3 形态规则](arena/F3/research.md) · [F4 小波与协方差](arena/F4/research.md) · [F5 条件复查](arena/F5/research.md)

| 策略 | fit 留一 Macro-AUROC | Fold 9 Macro-AUROC | Fold 9 Macro-AUPRC | 调阈值 Macro-F1 | 部署字节 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [seed_v0](arena/seed_v0/metrics.json) | 0.90043 | 0.89554 | 0.74775 | 0.70682 | 18,200 |
| [seed_univariate · Micro](arena/seed_univariate/metrics.json) | 0.89763 | 0.89433 | 0.74508 | 0.70679 | 15,690 |
| [F2 心拍同步，去除离群拍残差](arena/F2_pruned/metrics.json) | 0.92148 | 0.91293 | 0.77571 | 0.73860 | 48,494 |
| [F3 形态规则](arena/F3/metrics.json) | 0.92589 | 0.91901 | 0.79870 | 0.74991 | 41,676 |
| [F4 分带小波与 SPD](arena/F4/metrics.json) | 0.91634 | 0.90892 | 0.77864 | 0.73168 | 52,864 |
| [F1 局部词典，固定词典留一](arena/F1/metrics.json) | 0.92669 | 0.91557 | 0.80600 | 0.74573 | 70,300 |
| [F5 条件复查，嵌套留一](arena/F5/metrics.json) | 0.90320 | 0.89869 | 0.76037 | 0.71192 | 23,062 |
| [Y 第一轮胜者](arena/Y/metrics.json) | 0.93347 | 0.92578 | 0.81940 | 0.76058 | 93,843 |
| [T_pruned · Compact](arena/T_pruned/metrics.json) | 0.93448 | 0.92642 | 0.82143 | 0.76182 | 104,555 |
| [T · Full](arena/T/metrics.json) | 0.93520 | 0.92706 | 0.82298 | 0.76243 | 115,082 |

完整种子保留为各分支的共同基准。开发集分数仅用于结构比较，不能直接与历史 Fold 10 成绩判定胜负。[研究账本](arena/seed_v0/research.md) · [错例诊断卡](arena/seed_v0/diagnostics.html) · [预注册](arena/ideas.md) · [历次实验](arena/lineage.csv)

## 核心规则与基准靶标

| 维度 | 约束 / 靶标 |
| :--- | :--- |
| **HL 合规红线** | 训练与推理均严禁神经网络（含随机/冻结 NN 变体）、反向传播与梯度下降（含 GBDT）、预训练权重、推理期 LLM 调用及元数据泄露（主赛道仅输入单条 `12 × 5000` 波形） |
| **允许方法** | 确定性信号处理与小波/SPD 变换、纯代码心电形态学与临床准则、无监督 PCA/GMM/Fisher Vector、闭式解岭回归（含对偶 Woodbury）与 LOOCV 单调概率标定 |
| **主评测协议** | PTB-XL 5 大超类多标签分类（`NORM / MI / STTC / CD / HYP`），官方零患者泄漏 `ptbxl_strat_fold`：`fit` Folds 1–8 (`17,072`) / `dev` Fold 9 (`2,146`) / 封存 `test` Fold 10 (`2,155`) |
| **Tier 1 / 2 / 3 靶标** | `Legacy TimesNet` (`0.8336` seed42) / `RF_PSF` (`0.8849`) → `CardiacCRT` (`0.9156`) → `CRT` (`0.9281`) / `TimesNetOpt A4b 12-Lead` (`0.9283`, Fold 10 Macro-AUROC) |

## 规划目录结构

```text
HL_ECG/
├── README.md        # 项目概览与核心约束
├── PLAN.md          # 完整研究与工程规划书（Phase 0–5）
├── harness/         # [Phase 1] 只读评测底座、Fold 10 封存锁、合规审计与 Bootstrap
├── policies/        # [Phase 2–4] 统一策略契约、seed_v0、F1–F5 候选与封存定稿
├── skills/          # 面向 ECG 的 explore-ecg-policy 探索指南
├── prompts/         # 四选一锦标赛标准任务提示词
├── arena/           # 探索账本（ideas.md、lineage.csv、错例诊断记录）
├── results/         # 基准对比表、帕累托曲线与阶段报告
└── tests/           # 零泄漏、指标一致性与合规红线单元测试
```
