# MyCAD 四项历史基线的来源与比较范围

这四行取自 MyCAD 的 **Task A1 原始 12 导联**。未找到同一批模型在官方折上的逐条概率，因此只能比较点估计。表内区间来自各模型的原始报告。无法据此计算 T 减该模型的配对区间、双侧 p 值或有效配对数。

| 模型 | 可训练参数 | 入选轮次与权重 | Macro-AUROC [历史 95% CI] | Macro-AUPRC | Macro-F1 @0.5 | Macro-F1 @dev |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| RF_PSF v1.2 | 863,963 | 10 raw | 0.88492197 [0.87637, 0.89391] | 0.74202702 | 0.64857283 | 0.68175058 |
| CardiacCRT | 1,977,169 | 14 ema | 0.91556812 [0.90759, 0.92277] | 0.79515401 | 0.70730630 | 0.71843302 |
| Euclidean_SSM | 863,963 | 15 ema | 0.92680619 [0.91947, 0.93357] | 0.82221906 | 0.72761352 | 0.74653845 |
| CRT | 2,525,285 | 12 ema | 0.92813017 [0.92059, 0.93461] | 0.82750930 | 0.73191366 | 0.75001163 |

## 可比范围

MyCAD 的 `lab/experiments/track_a_ecg/` 下文简称 A1 目录。其 `results.json` 中的 `dataset` 与 `protocol` 记载了 500 Hz、10 秒、12 导联原始波形，五列依次为 NORM、MI、STTC、CD、HYP。按官方患者互斥折过滤空标签后，Folds 1–8 训练 17,072 条，Fold 9 验证 2,146 条，Fold 10 测试 2,155 条。

- A1 训练 20 轮，批量 64，种子 42，采用 AdamW 和二元交叉熵。每轮用 Fold 9 Macro-AUROC 比较原权重（raw）和指数移动平均权重（ema），再选全程最佳。T 的连续超参数及概率校准只用 fit，Fold 9 用于结构选择和阈值。两方均在各自的 Fold 9 概率上按类别最大化 F1，严格大于阈值才判正。
- A1 的 `run_track_a.py` 第 486–527、758–766 行用种子 42 按记录有放回抽取 1,000 组，跳过任一类全正或全负的抽样，取 2.5% 和 97.5% 分位数。原汇总将端点保留五位小数。此次 [Phase 5 预注册](../../arena/phase5.md) 采用种子 2026 和共享抽样，保留无效抽样的影响。两套区间需分列。
- RF_PSF 取 A1 v1.2，排除早期未缩放诊断版本。A1 的 Euclidean_SSM 为 0.92680619，A2 鲁棒性实验的无扰动结果为 0.92470。原 `TRACK_A_ECG_REPORT.md` 第 2 节将差异归因于门控实现变更。A1 的 TimesNetOpt 虽也约为 0.9283，但其 AUPRC 为 0.82857，两个 F1 为 0.73175 和 0.75166。Phase 5 配对使用另一组 A4b 训练产物。

## 逐条概率查验

查验仅覆盖 MyCAD 的文件名、生成源码和汇总，未加载模型、原始记录或逐条归档。

1. A1 的 `run_track_a.py` 第 768–810、1047–1086 行把 `a1_test_probs` 留在内存中，供 RF_PSF 与其他模型的内部配对使用。持久化内容为检查点、阈值和统计汇总。已有的 RF_PSF 配对结果不能换算成 T 的配对结果。
2. `scripts/Benchmark_12_24_36/evaluation/evaluate_12_24_36_suite.py` 写入 `results/cache/master_eval_probs.npz` 的官方折模型为 TimesNetOpt 及其融合。另一个 `scripts/CRT_main/evaluate_and_plot_crt.py` 使用 `results/weights/` 的独立检查点，官方折概率在内存中参与统计，输出的 `crt_research_master.json` 不提供 A1 的逐条概率。
3. `tests/infer/run_testset_inference.py` 生成的 `testset_predictions_fold10.csv` 和 `testset_probs.npz` 对应 34 张数字化临床心电图。文件名的 Fold 10 指所用检查点。Challenge 2021 输出也属于其他样本。

## 复核方法

在 A1 目录中，逐项将 `results.json` 的 `task_a1_12lead[模型键]` 与 `checkpoints/a1_12lead_<模型键小写>_summary.json` 比较。四个完整对象均相等。模型键为表中名称，RF_PSF 省去版本号。读取 `test_macro_auroc`、`test_macro_auroc_ci95`、`test_macro_auprc`、`test_f1_macro_at_0_5` 和 `test_f1_macro_val_tuned` 可复核表格。

| 相对 A1 目录的文件 | 原始文件 SHA-256 |
| --- | --- |
| `results.json` | `3b34914e046b8df50d8efe0467ac445f2d7257e7c8b687be5d28e130542e2140` |
| `run_track_a.py` | `b3597a96fb10d46ff3d9f952f67b0896cacf4f6df5f85676dddd9b1b135a3fed` |
| `TRACK_A_ECG_REPORT.md` | `54f0e282e8d18fed9552d263b03d520cf1c666b7704fd63843055d0e5ad418c7` |
