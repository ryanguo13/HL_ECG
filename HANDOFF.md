# HL_ECG 跨对话接力状态单（`HANDOFF.md`）

## 1. 当前接力元数据

| 字段 | 当前值 |
| :--- | :--- |
| **当前活跃代数（Active Gen）** | `Gen-3`，接手 Phase 5。Phase 1–4 已完成，Track A 定稿候选为完整 T。 |
| **交接前最新成果提交** | `4fae1e1735e948140c274036cbc679b80878a981`，已与 GitHub 主分支核对。交接提交只更新本文件。 |
| **主工作区路径** | `C:\Users\jguo121\Documents\NKW\HL_ECG` |
| **GitHub 同步（所有接棒代强制执行）** | `origin` = [ryanguo13/HL_ECG](https://github.com/ryanguo13/HL_ECG)，首次推送至 `c1fe6b7`。每次阶段性本地提交后及交接启动前必须立即执行 `git push origin main`，包括独立的 `HANDOFF.md` 提交。核对远端 SHA 与本地 HEAD 一致。严格遵守 `.gitignore`，严禁推送大缓存、原始数据与未封存的 Fold 10 数据。 |
| **Orca 工作区选择器** | `identity:wt2:local:f09379bf-6c79-4114-8161-73647a596904` |
| **模型与推理档位契约** | `codex` / `gpt-6.3-astra` / `xhigh`（主对话、原生 subagent 与 Orca worker 一致） |
| **上下文窗口交接区间** | `70.0% – 80.0%`（由 `scripts/check_context_window.py` 实时判定） |
| **Fold 10 测试集封存状态** | **`LOCKED`（未触碰 — 严禁在 Phase 5 `freeze.md` + `seal.sha256` 完成前读取）** |
| **Python 解释器** | `C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe` |

## 2. 已完成基线与最新提交

- **Gen-2 交接验收**。在 `4fae1e1` 复验 `python -B -m pytest -q -W error`，349 项通过。两轮独立四选一及各自胜者的删减、S/U 的分块正则对照已完成。21 条策略登记，新增 36 组逐行配对（两轮各 15，R 的交叉对照 2，S/U 分块 4）。完整 T 的 fit 条件留一 0.93520018，Fold 9 Macro-AUROC 0.92706029。原生子代理均已完成。本运行时没有独立 `close_agent`，已用代理列表确认无在途子任务。未启动 Orca worker。所有阶段提交均已推送。未创建真实 `policies/selected/`、终测领取记录或 `results/cache/frozen_run/`。
- **Phase 4 可复现入口**。阅读[第一轮裁决](arena/round1/research.md)、[第二轮裁决](arena/round2/research.md)、[部署前沿](arena/pareto.md)与[构建、复现和逐行核查](policies/candidates/tournament.md)。两轮预注册分别为 `5804f54`、`7b70d25`，四支实现分别为 `7be2e0f`、`a6a02f3`，结果分别为 `6330ea3`、`4fae1e1`。评测底座及原有策略未改动。

- **Gen-1 交接验收**。完整 `python -B -m pytest -q -W error` 为 229 passed。F3 完整版胜出，Phase 4 尚未派发。已核对 28 组配对的两套阈值及索引分区，原始数据、缓存和权重未上传。无真实封存文件、终测领取记录或终测成绩。原生子代理均已完成，本次运行时未提供独立的 `close_agent`，已通过代理列表核实零运行中的子代理。没有启动 Orca worker。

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
| `W` | HYP 单项交互 | 0.92588993 | 0.91901979 | `LOCKED` | 41,905 B | 调阈值 F1 0.74903 |
| `X` | 心拍同步与节律 | 0.93208874 | 0.92463261 | `LOCKED` | 70,211 B | 调阈值 F1 0.75613 |
| `Y` | 第一轮晋级 | 0.93347191 | 0.92578452 | `LOCKED` | 93,843 B | 调阈值 F1 0.76058 |
| `Z` | 小波与协方差 | 0.92883588 | 0.91990999 | `LOCKED` | 76,359 B | 调阈值 F1 0.75232 |
| `Y_pruned` | 去掉二阶 Fisher | 0.93134958 | 0.92485599 | `LOCKED` | 79,147 B | 调阈值 F1 0.76035 |
| `R` | Y 加 X 同步块 | 0.93523948 | 0.92616149 | `LOCKED` | 122,387 B | 调阈值 F1 0.75829 |
| `S` | Y 加分带对数协方差 | 0.93295704 | 0.92528300 | `LOCKED` | 113,952 B | 调阈值 F1 0.76313 |
| `T` | 第二轮晋级，Full | 0.93520018 | 0.92706029 | `LOCKED` | 115,082 B | 调阈值 F1 0.76243 |
| `U` | 分时相 Fisher | 0.93440943 | 0.92505521 | `LOCKED` | 124,862 B | 调阈值 F1 0.76048 |
| `T_pruned` | 去偶对称项，Compact | 0.93447728 | 0.92642197 | `LOCKED` | 104,555 B | 调阈值 F1 0.76182 |
| `S_block` | 归因，新增块惩罚 ×10 | 0.93340729 | 0.92603147 | `LOCKED` | 113,987 B | 调阈值 F1 0.76066 |
| `U_block` | 归因，与 U 逐位相同 | 0.93440943 | 0.92505521 | `LOCKED` | 124,862 B | 调阈值 F1 0.76048 |

Y、Y_pruned 和所有第二轮策略的留一均以固定 fit 词典为条件。完整 T 的 dev Macro-AUPRC 0.82297900，Macro-F1 在 0.5 / 各自调阈值为 0.73893991 / 0.76242829。原登记单线程 CPU P95 5.023375 ms。Micro 为 seed_univariate，Compact 为 T_pruned，Full 为 T。三档独立推理，Track A 唯一终测对象为完整 T。

## 4. `Gen-3` 立即执行队列（Phase 5）

1. **核验交接及封存状态。** 启动按 `AGENTS.md` 依次完整阅读四份文件。指定解释器加 `-B` 核对本代会话 ID 与上下文，确认交接提交父提交为 `4fae1e1`，核对本地和远端 SHA。每次阶段提交立即推送，重实验前、子阶段、子代理收束和提交后检查窗口。不要重复启动主对话。
2. **先复核已选 T，避免重新选型。** 运行 `python -B -c "from scripts.tournament import checked_run, ROOT; print(checked_run(ROOT, 'T').report['weights_sha256'])"`。缓存为 `results/cache/sources/T` 和 `results/cache/T`。权重应为 `d89d62afe92516c41f7fdab64d7415d02329b889552df29d25ee224cc7d0ba45`，推理源码为 `14582fd0dd6f7e1f419cb486ce47979f140ba2ad3e0dca756a03c688f5d616e0`。原始阈值按五列为 0.470、0.155、0.320、0.300、0.185，直接使用已验证的 `thresholds.npy` 字节。不要从显示值重建。无缓存时看[第二轮复现](policies/candidates/tournament.md)重建同版，核实登记，不覆盖已有文件。
3. **先做 Phase 5 的封存前排练。** `python -B -m scripts.frozen_run` 无参数只写临时合成包，Gen-2 已通过。读 [评测口径与严格清单](harness/README.md)、`harness/seal.py`、`harness/evaluate_policy.py`、`scripts/frozen_run.py` 和 `scripts/reference_pairs.py`。派发独立子代理用合成输入检查真实接线和单次故障恢复，准备 Track B、23 子类及 100 Hz 附录，确保主赛道一次性读数和其他模态严格隔离。不要将任意带 test 成员的真实基线归档用于封存前排练。
4. **正式定稿和单次领取。** 预先写清分析计划、实际范围与可用配对基线。仅当 Phase 5 就绪时，按只读底座格式写入 `policies/selected/freeze.md`、`choice/` 三件套和 `seal.sha256`，核实源码、权重和阈值与原登记一致。单独提交并推送已评审的定稿。禁止推送原始数据、缓存或逐条测试结果。校验实际清单摘要后，使用 `python -B -m scripts.frozen_run --execute <清单文件本身的SHA256>` 一次。走已有 `evaluate_frozen()`，禁止另行直接调用或重训。真实领取在读取前即永久消耗。检查 `policies/selected/fold10.claim` 与本地 `results/cache/frozen_run/result.npz`，只用 `load_result(expected_digest=...)` 读回。发生故障先保护现有凭据与部分输出，禁止重试已领取的终测。
5. **配对与报告。** 仅在封存后核验 MyCAD `results/cache/master_eval_probs.npz` 与 `results/logs/master_12_24_36_comparison.json`。已查生成源码和文件名，未打开实存内容。核对 `evaluate_12_24_36_suite.py`、`utils/ptbxl_data.py` 的 H5 原序、官方折、过滤、无洗牌和类序，缓存没有行 ID，相同标签的换序不能仅靠比真值排除。使用 `scripts.reference_pairs.reference_pairs` 的内存接口，传入已核验的 dev/test 数组、主汇总中的 class_names 和可用的 Hybrid 原始权重，执行 seed=2026 的 1,000 次配对抽样，列出 95% CI、双侧 p 和有效对数。12/24/36 与 Hybrid 分开解释。其他模型在 `run_track_a.py` 仅查到汇总和权重，需查明有无同源逐条概率。禁止从汇总推算配对显著性或加载神经网络。明确无法配对的项。
6. **Track B 与泛化附录。** B3 使用单独的等权 HL 与 A4b 12-Lead 概率平均、dev 调阈值，绝不回流到 T。B1 二值观测量在 `policies/track_b/mask_features.py`，仅已做合成测试。24 通道为前 12 QRS、后 12 STT，RR 用多导联 QRS 中心间距代理。需另行完成 beat_aligned 的隔离数据桥、B1/B2 单一统计头与复核，落实 23 子类 / 100 Hz 附录。若单次封存边界与附录读取存在冲突，保留原底座和领取纪律，先用 fit/dev 完成可验证部分并说明限制。更新研究报告与 README。

## 5. 关键发现与已淘汰假设（随代数累加）

- Gen-1 在 `a4102e3` 固定 Phase 1 评测底座，`cc9007f` 预注册 F1–F5，`60d83d0` 预注册种子删减对照。中间文件位于本机 `results/cache/`，复现见 [种子说明](policies/seed_v0/README.md)。
- 两个种子均在 fit 选出 λ=1。删去全程导联间相关系数节省 2,510 B，dev Macro-AUROC 下降 0.001203。固定 0.5 阈值时改对 114、改错 143 个标签判断。保留完整版作主基准，简化版作为 Micro 候选。
- [诊断卡](arena/seed_v0/diagnostics.html) 的 10 组漏报与误报覆盖 9 条不同错例。dev #647 同时出现 NORM 误报和 STTC 漏报，三条导联被完全降权。剔除该条后 F4 对 STTC 的 AUROC 增益仍为 0.01852，但降权组只有 4 条，无法据此判断抗伪差能力。F5 在 CD 阳性组减少部分 MI 误报，也增加漏报，不采用全组统一扣分。
- `ff68354` 和 `be90a18` 实现 F1–F5。F2 首次试跑在 fit 阶段因极稀疏合成检峰回归中止，未观察 dev，修复后重跑。已验证心拍同步相较全程统计有增益，但去掉离群流后整体排序更好。F3 完整版优于删减版，主要提升在 MI 与 STTC。详见 [配对汇总](arena/family_summary.md)。
- 五族加种子和两组删减共 8 策略、28 组配对均已核查，另有种子自身删减对照。F1 的 fit 条件留一虽高于 F3，但 dev AUROC 较低，AUPRC 较高，不据此调参。完整 F3 按主指标胜出，体积 41,676 B，dev AUPRC 0.798695，CPU P95 3.201 ms。触发 F3 的两个 HYP 极端错误仍未修复。开发集结论不能替代 Fold 10 终测。

- Gen-2 从 F3 0.91901322 到 Y 0.92578452，再到 T 0.92706029。W 的 HYP 机制未通过，Z 整体略升但 STTC 排序下降。X 对 CD 的 AUROC 有增益，与 Y 合用时边际增益变小，见[四格消融](arena/round2/rs.md)。Y 删二阶残差后五类排序下降。T 加入 272 项有界奇对称响应和 272 项偶对称幅度响应，完整策略共 1,895 列，固定 0.5 相对 Y 改对 93、改错 74。去掉偶对称项后改对 54、改错 60，dev 主指标降 0.00063832，保留完整 T。
- S 的分块惩罚只在 fit 中选择，新增块十倍惩罚后超过 Y 约 0.000247。U 的 fit 与 dev 排序方向相反，词典及标签核查通过，分块对照还原同一预测。两项对照均不参与晋级。[机制与边界](arena/round2/tu.md)。所有开发集结果只支持结构裁决，不等于独立终测。

## 6. 接力谱系日志（Relay Lineage）

| 代数 | 状态 | 起止提交 | 关键产出 / 交接原因 | 交接时上下文占用 |
| :--- | :--- | :--- | :--- | :---: |
| `Gen-0`（Antigravity 规划会话） | Done | `ab9146f` → Relay Bootstrap Commit | 完成 `PLAN.md`、Git 初始化及 Codex 接力/监控设施，派发 `Gen-1` | N/A |
| `Gen-1`（Codex `gpt-6.3-astra` `xhigh`） | Done | `c1fe6b7` → `99e7774` | Phase 1–3 完成，229 项测试通过，完整 F3 晋级。触发 HANDOFF_NOW，Fold 10 仍封存。 | 70.05% 触发 |
| `Gen-2`（Codex `gpt-6.3-astra` `xhigh`） | Done | `9229cdd` → `4fae1e1` | 两轮锦标赛、剪枝、归因与三档部署完成，349 项测试通过。已合成排练单次落盘。Fold 10 仍封存。 | 71.17% 触发 |
| `Gen-3`（Codex `gpt-6.3-astra` `xhigh`） | Active | 起于 Gen-2 独立交接提交 | Phase 5 封存前排练、完整 T 单次终测、配对和附录 | 待检查 |
