# HL_ECG 跨对话接力状态单（`HANDOFF.md`）

## 1. 当前接力元数据

| 字段 | 当前值 |
| :--- | :--- |
| **当前活跃代数（Active Gen）** | `Gen-1`（由 Phase 0 规划会话首次派发） |
| **主工作区路径** | `C:\Users\jguo121\Documents\NKW\HL_ECG` |
| **GitHub 同步（所有接棒代强制执行）** | `origin` = [ryanguo13/HL_ECG](https://github.com/ryanguo13/HL_ECG)，首次推送至 `c1fe6b7`。每次阶段性本地提交后及交接启动前必须立即执行 `git push origin main`，包括独立的 `HANDOFF.md` 提交。核对远端 SHA 与本地 HEAD 一致。严格遵守 `.gitignore`，严禁推送大缓存、原始数据与未封存的 Fold 10 数据。 |
| **Orca 工作区选择器** | `identity:wt2:local:f09379bf-6c79-4114-8161-73647a596904` |
| **模型与推理档位契约** | `codex` / `gpt-6.3-astra` / `xhigh`（主对话、原生 subagent 与 Orca worker 一致） |
| **上下文窗口交接区间** | `70.0% – 80.0%`（由 `scripts/check_context_window.py` 实时判定） |
| **Fold 10 测试集封存状态** | **`LOCKED`（未触碰 — 严禁在 Phase 5 `freeze.md` + `seal.sha256` 完成前读取）** |
| **Python 解释器** | `C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe` |

## 2. 已完成基线与最新提交

- **Phase 1 已验收**（接口与封存锁起于 `7424150`，复现见 [评测说明](harness/README.md)）。
  - `python -B -m pytest -q -W error` 全部 122 项通过，含本机资产核验与合成封存演练。实际环境为 Python 3.12.14、NumPy 2.2.6、SciPy 1.16.3、scikit-learn 1.7.2。
  - 官方分组患者交集均为零。按 MyCAD 顺序全量流式验证 fit 17,072 条、dev 2,146 条，波形均有限。Fold 10 只核对分组和 MyCAD 既有审计汇总的 2,155 条，未打开真实 Fold 10 记录组。实际过滤计数留到 Phase 5。
  - 四个主评测函数和配对 Bootstrap 已对照本机 MyCAD 源码。常规与稀疏合成数据各 1,000 次共享抽样、28 项统计均逐位一致。无效抽样按原实现传播 NaN，另报有效配对数。

- **Phase 0（已完成，root commit `ab9146f`）**：
  - 完成项目规划书 `PLAN.md`、项目概览 `README.md`、`.gitignore`、`.gitattributes` 并初始化 `main` 分支。
  - 已核验本地 PTB-XL 数据集路径与 `MyCAD` 零泄漏 Fold 10 神经网络基准（`RF_PSF 0.8849` / `Opt 24-Lead 0.8662` / `CardiacCRT 0.9156` / `Euclidean_SSM 0.9268` / `CRT 0.9281` / `TimesNetOpt A4b 12-Lead 0.9283` / `36-Lead 0.9287` / `Hybrid 0.9308`）。
- **接力与子代理治理设施（已完成，见当前 `HEAD` 提交）**：
  - `AGENTS.md`：单主对话不变量、`gpt-6.3-astra` `xhigh` subagent 策略、70%–80% 自动交接六步法与 HL 红线。
  - `scripts/check_context_window.py`：零依赖 Codex 实时上下文占用检测脚本（已用真实 `rollout-*.jsonl` 校验通过）。
  - `skills/explore-ecg-policy/SKILL.md`：面向 ECG 的 HL 错例诊断、预注册、假设审计与剪枝指南。
  - `HANDOFF.md`：本接力文件。

## 3. 当前已验证成绩（`fit` LOOCV / `dev` Fold 9 / `test` Fold 10）

| 策略 | 状态 | `fit` LOOCV Macro-AUROC | `dev` (Fold 9) Macro-AUROC | `test` (Fold 10) Macro-AUROC | 部署体积 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `seed_v0` | Phase 2 基准 | 0.90042771 | 0.89553763 | `LOCKED` | 18,200 B | CPU P95 1.167 ms，调阈值 F1 0.70682 |
| `seed_univariate` | 已剪枝对照 | 0.89763052 | 0.89433454 | `LOCKED` | 15,690 B | CPU P95 1.094 ms，调阈值 F1 0.70679 |
| `F2` | 含离群拍残差 | 0.92067076 | 0.91228596 | `LOCKED` | 51,865 B | 调阈值 F1 0.74000 |
| `F2_pruned` | F2 内优胜 | 0.92147687 | 0.91292600 | `LOCKED` | 48,494 B | 调阈值 F1 0.73860 |
| `F3` | 形态规则 | 0.92588772 | 0.91901322 | `LOCKED` | 41,676 B | 调阈值 F1 0.74991 |
| `F3_pruned` | 删五项电压量 | 0.92582022 | 0.91837623 | `LOCKED` | 41,488 B | 调阈值 F1 0.75024 |
| `F4` | 分带小波与 SPD | 0.91633559 | 0.90892235 | `LOCKED` | 52,864 B | 调阈值 F1 0.73168 |
| `F1` | 条件留一，固定 fit 词典 | 0.92668758 | 0.91556895 | `LOCKED` | 70,300 B | 调阈值 F1 0.74573 |
| `F5` | 嵌套留一 | 0.90319928 | 0.89868675 | `LOCKED` | 23,062 B | 调阈值 F1 0.71192 |

## 4. `Gen-1` 立即执行队列（Phase 1 → Phase 5）

请各代主对话积极派发 `gpt-6.3-astra`（`xhigh`）原生 subagent 并行实现互不冲突的模块。每完成一个阶段、一次提交或一次代理批次均须运行 `scripts/check_context_window.py`，并按 `AGENTS.md` 第 4 节同步 GitHub 和交接。

1. **Phase 1：不可变评测底座与零泄漏数据桥接（已完成，策略迭代期间保持只读）**
   - `pyproject.toml` + `harness/data_vault.py`：只读对接 `D:\dataset\ptbxl_preprocessed_mycad\ptbxl_keypoints.h5` 与 PTB-XL v1.0.3 CSV；严格校验 `ptbxl_strat_fold` 样本数 **`17,072 / 2,146 / 2,155`** 与零患者重叠；Track A 仅暴露 `(12, 5000)` 波形，**屏蔽外部关键点**；实现 `seal.sha256` 密码学封存锁，未封存前硬拒绝读取 Fold 10。
   - `harness/metrics.py`：与 `C:\Users\jguo121\Documents\MyCAD\utils\metrics.py` 逐位对齐（`compute_threshold_free_metrics`、`tune_thresholds_f1`、`compute_thresholded_metrics`、`evaluate_multilabel_predictions` 及 1,000 次配对 Bootstrap `boot_seed=2026`）。
   - `policies/interface.py` + `harness/audit_rules.py` + `harness/evaluate_policy.py`：统一契约 `fit -> artifact` / `predict_proba(x_12x5000) -> (5,)`；AST + 运行时拦截 `torch.nn` 可学习层、`autograd`、`GBDT/XGBoost/LightGBM`、外部网络/LLM 调用与元数据路径访问；统计推理代码 + 参数文件总字节数及 CPU 单条 ECG P95 延迟。
   - `tests/`：编写并跑通全套 `pytest` 单元测试，提交 `main`，然后检查上下文窗口。

2. **Phase 2：种子策略 `policies/seed_v0/` 与 `dev`（Fold 9）错例谱系（已完成）**
   - 实现极简闭式起点（纯代码导联质量门控 + 基础频域/统计特征 + Woodbury/Cholesky 闭式岭回归 + `fit` 帽子矩阵 LOOCV 单调概率标定）。
   - 评测 `dev`（Fold 9），在 `arena/` 生成首轮混淆矩阵与典型漏报/误报诊断账本（区分“观察量缺失” vs. “判别器混淆”），提交并检查上下文窗口。

3. **Phase 3：预注册 `arena/ideas.md` 与五大异构策略族 `F1–F5`（已完成，完整 F3 晋级）**
   - 跑分前先提交 `arena/ideas.md`，派发并行 subagent 在各自独立目录实现 `F1 (HL-FV-12Lead)`、`F2 (HL-BeatSync)`、`F3 (HL-CardioRules)`、`F4 (HL-WaveletSPD)`、`F5 (HL-DiffDx)`。
   - 在相同 `fit -> dev` 口径下配对比较“改对 / 改错”，执行至少一次打破全局均值线性假设的实验，冲击 **Tier 1 (`> 0.890`) → Tier 2 (`> 0.916`)**。

4. **Phase 4：两轮四选一进化锦标赛与体积帕累托压缩**
   - 以 Phase 3 胜出策略为起点，运行两轮 `4-way`（`W/X/Y/Z` → `R/S/T/U`）演化锦标赛（优先用 Orca child-worktree worker 或隔离目录 subagent），每轮晋级后执行冗余规则剪枝，维护 `arena/lineage.csv`。
   - 产出三个单策略体积档位：`Micro (< 16 KB)`、`Compact (< 2 MB)`、`Full (< 64 MB)`，力争在 `dev` 上逼近 **Tier 3 (`0.925–0.930+`)**。

5. **Phase 5：定稿封存、Fold 10 单次终测与 Track B 跨范式协同**
   - 定稿写入 `policies/selected/freeze.md` 与 `seal.sha256`；解锁 Fold 10 执行单次终测，并与 `MyCAD` 全部神经网络基线做 1,000 次配对 Bootstrap。
   - 开展 Track B（`24-Mask beat_aligned HL` 与 `HL + TimesNetOpt` 晚概率融合检验）及综合报告。

## 5. 关键发现与已淘汰假设（随代数累加）

- Gen-1 在 `a4102e3` 固定 Phase 1 评测底座，`cc9007f` 预注册 F1–F5，`60d83d0` 预注册种子删减对照。中间文件位于本机 `results/cache/`，复现见 [种子说明](policies/seed_v0/README.md)。
- 两个种子均在 fit 选出 λ=1。删去全程导联间相关系数节省 2,510 B，dev Macro-AUROC 下降 0.001203。固定 0.5 阈值时改对 114、改错 143 个标签判断。保留完整版作主基准，简化版作为 Micro 候选。
- [诊断卡](arena/seed_v0/diagnostics.html) 的 10 组漏报与误报覆盖 9 条不同错例。dev #647 同时出现 NORM 误报和 STTC 漏报，三条导联被完全降权。不得由极值个例推断疾病机制。下一步按 [预注册](arena/ideas.md) 和 [研究账本](arena/seed_v0/research.md) 实施异构结构对照。
- `ff68354` 和 `be90a18` 实现 F1–F5。F2 首次试跑在 fit 阶段因极稀疏合成检峰回归中止，未观察 dev，修复后重跑。已验证心拍同步相较全程统计有增益，但去掉离群流后整体排序更好。F3 完整版优于删减版，主要提升在 MI 与 STTC。详见 [配对汇总](arena/family_summary.md)。
- 五族加种子和两组删减共 8 策略、28 组配对均已核查，另有种子自身删减对照。F1 的 fit 条件留一虽高于 F3，但 dev AUROC 较低，AUPRC 较高，不据此调参。完整 F3 按主指标胜出，体积 41,676 B，dev AUPRC 0.798695，CPU P95 3.201 ms。触发 F3 的两个 HYP 极端错误仍未修复。开发集结论不能替代 Fold 10 终测。

## 6. 接力谱系日志（Relay Lineage）

| 代数 | 状态 | 起止提交 | 关键产出 / 交接原因 | 交接时上下文占用 |
| :--- | :--- | :--- | :--- | :---: |
| `Gen-0`（Antigravity 规划会话） | Done | `ab9146f` → Relay Bootstrap Commit | 完成 `PLAN.md`、Git 初始化及 Codex 接力/监控设施，派发 `Gen-1` | N/A |
| `Gen-1`（Codex `gpt-6.3-astra` `xhigh`） | Active | 起于 `c1fe6b7` | 已完成 Phase 1–3，完整 F3 晋级，Fold 10 仍封存 | `< 70%` |
