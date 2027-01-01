# HL_ECG 跨对话接力状态单（`HANDOFF.md`）

## 1. 当前接力元数据

| 字段 | 当前值 |
| :--- | :--- |
| **当前活跃代数（Active Gen）** | `Gen-2`，接手 Phase 4。Phase 1–3 已完成。 |
| **交接前最新成果提交** | `99e7774a6d57539eef4a77a4410aebd24b45f48c`，已与 GitHub 主分支核对。交接提交只更新本文件。 |
| **主工作区路径** | `C:\Users\jguo121\Documents\NKW\HL_ECG` |
| **GitHub 同步（所有接棒代强制执行）** | `origin` = [ryanguo13/HL_ECG](https://github.com/ryanguo13/HL_ECG)，首次推送至 `c1fe6b7`。每次阶段性本地提交后及交接启动前必须立即执行 `git push origin main`，包括独立的 `HANDOFF.md` 提交。核对远端 SHA 与本地 HEAD 一致。严格遵守 `.gitignore`，严禁推送大缓存、原始数据与未封存的 Fold 10 数据。 |
| **Orca 工作区选择器** | `identity:wt2:local:f09379bf-6c79-4114-8161-73647a596904` |
| **模型与推理档位契约** | `codex` / `gpt-6.3-astra` / `xhigh`（主对话、原生 subagent 与 Orca worker 一致） |
| **上下文窗口交接区间** | `70.0% – 80.0%`（由 `scripts/check_context_window.py` 实时判定） |
| **Fold 10 测试集封存状态** | **`LOCKED`（未触碰 — 严禁在 Phase 5 `freeze.md` + `seal.sha256` 完成前读取）** |
| **Python 解释器** | `C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe` |

## 2. 已完成基线与最新提交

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

## 4. `Gen-2` 立即执行队列（Phase 4 → Phase 5）

1. **核验接棒。** 按 `AGENTS.md` 顺序完整阅读启动资料。用指定解释器加 `-B` 运行 `scripts/check_context_window.py`，确认会话 ID 属于 Gen-2。核对 `git status --short --branch` 和远端 SHA。检查交接提交的父提交为 `99e7774`，并确认没有在途任务。每个子阶段、提交、子代理批次结束和每次重实验前都要检查窗口；每次提交和交接前立即推送 `origin main`。
2. **从完整 F3 开始。** 阅读 [F3 账本](arena/F3/research.md)、[配对比较](arena/family_summary.md)、[候选复现](policies/candidates/README.md) 和 [种子错例](arena/seed_v0/research.md)。本机被忽略目录 `results/cache/sources/F3` 是已组装的两文件策略，`results/cache/F3` 是已评测缓存。先用 `scripts.record_run.verify` 核验它们；独立工作树没有缓存时用 `scripts.build_candidate.sources("F3")` 在内存中取得同版源码。不要覆盖原登记。Phase 1 的 `harness/` 及既有候选保持只读。
3. **第一轮预注册后才跑分。** 以相同 F3 父本设计 W/X/Y/Z，写清每支的错例、反向预测、证伪条件和可删特征块，提交并推送。可优先检验 F3 遗留 HYP 误报、F2 的节律与中位心拍、F1 提高精确率的局部编码，以及 F4 分频空间关系。以上为待验证方向，尚无 Phase 4 结果。禁止外部投票，须为单一策略。将独立目录开发和合成测试派给 `gpt-6.3-astra` / `xhigh` 原生 subagent 或隔离工作树 worker。若用 Orca worker，先按 `AGENTS.md` 载入匹配版 orchestration 指南，禁止在主工作树再启动一个主对话。
4. **统一裁决和删减。** 本机实际可用内存有限，Gen-1 各次正式评测串行运行。每个候选使用新的缓存名，执行 `python -B -m harness.evaluate_policy <两文件目录> --save <名称>`。沿用 fit 内部选参和校准，dev 只做结构裁决、错例分析及 F1 调阈值。用 `scripts.record_run`、`scripts.compare_runs` 及逐对账本核对每支相对父本的回退，维护 `arena/lineage.csv`。按预注册选唯一晋级者并重拟合删减版。第二轮 R/S/T/U 在首轮胜者上重复，保留 Micro、Compact、Full 三个部署档位并测实际源码、参数和 CPU P95。
5. **Phase 5 尚未开始。** Track A 定稿前禁止创建真实解封材料或访问 Fold 10。定稿按 [评测说明](harness/README.md) 核验 `freeze.md`、`choice/` 和严格清单。先排练与 MyCAD 的行序校验和终测结果持久化，正式单次领取不可撤销。完成配对 Bootstrap、Track B 和泛化附录。保持 Track A 与其他模态严格隔离。

## 5. 关键发现与已淘汰假设（随代数累加）

- Gen-1 在 `a4102e3` 固定 Phase 1 评测底座，`cc9007f` 预注册 F1–F5，`60d83d0` 预注册种子删减对照。中间文件位于本机 `results/cache/`，复现见 [种子说明](policies/seed_v0/README.md)。
- 两个种子均在 fit 选出 λ=1。删去全程导联间相关系数节省 2,510 B，dev Macro-AUROC 下降 0.001203。固定 0.5 阈值时改对 114、改错 143 个标签判断。保留完整版作主基准，简化版作为 Micro 候选。
- [诊断卡](arena/seed_v0/diagnostics.html) 的 10 组漏报与误报覆盖 9 条不同错例。dev #647 同时出现 NORM 误报和 STTC 漏报，三条导联被完全降权。剔除该条后 F4 对 STTC 的 AUROC 增益仍为 0.01852，但降权组只有 4 条，无法据此判断抗伪差能力。F5 在 CD 阳性组减少部分 MI 误报，也增加漏报，不采用全组统一扣分。
- `ff68354` 和 `be90a18` 实现 F1–F5。F2 首次试跑在 fit 阶段因极稀疏合成检峰回归中止，未观察 dev，修复后重跑。已验证心拍同步相较全程统计有增益，但去掉离群流后整体排序更好。F3 完整版优于删减版，主要提升在 MI 与 STTC。详见 [配对汇总](arena/family_summary.md)。
- 五族加种子和两组删减共 8 策略、28 组配对均已核查，另有种子自身删减对照。F1 的 fit 条件留一虽高于 F3，但 dev AUROC 较低，AUPRC 较高，不据此调参。完整 F3 按主指标胜出，体积 41,676 B，dev AUPRC 0.798695，CPU P95 3.201 ms。触发 F3 的两个 HYP 极端错误仍未修复。开发集结论不能替代 Fold 10 终测。

## 6. 接力谱系日志（Relay Lineage）

| 代数 | 状态 | 起止提交 | 关键产出 / 交接原因 | 交接时上下文占用 |
| :--- | :--- | :--- | :--- | :---: |
| `Gen-0`（Antigravity 规划会话） | Done | `ab9146f` → Relay Bootstrap Commit | 完成 `PLAN.md`、Git 初始化及 Codex 接力/监控设施，派发 `Gen-1` | N/A |
| `Gen-1`（Codex `gpt-6.3-astra` `xhigh`） | Done | `c1fe6b7` → `99e7774` | Phase 1–3 完成，229 项测试通过，完整 F3 晋级。触发 HANDOFF_NOW，Fold 10 仍封存。 | 70.05% 触发 |
| `Gen-2`（Codex `gpt-6.3-astra` `xhigh`） | Active | 起于 Gen-1 独立交接提交 | 从 Phase 4 第一轮 W/X/Y/Z 预注册与独立开发开始 | 待检查 |
