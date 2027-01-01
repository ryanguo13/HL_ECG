# HL_ECG

将 **Heuristic Learning（启发式学习，HL）** 范式应用于 **12 导联心电图（ECG）诊断**的基础实验仓库。本项目灵感源自 Jiayi Weng (`trinkle23897`) 的文章 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/#zh)，依托本地 `PTB-XL` v1.0.3 数据集与 [`MyCAD`](file:///C:/Users/jguo121/Documents/MyCAD) 神经网络基准体系，探索**零神经网络、零反向传播、零预训练权重、推理期零 Token** 的纯代码与非神经网络统计策略能达到怎样的诊断精度、可解释性与压缩比。

> **完整研究与工程规划书请见：[PLAN.md](./PLAN.md)**

## 当前状态

- **Phase 1** 已建立 Track A 评测底座。真实 Fold 10 仍封存。运行方法、划分核验来源和封存格式见 [评测说明](harness/README.md)。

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
