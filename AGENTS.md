# HL_ECG Codex Execution & Relay Governance (`AGENTS.md`)

本文件自动适用于 `C:\Users\jguo121\Documents\NKW\HL_ECG` 内的所有 Codex 主对话、原生 subagent 与 Orca 子工作树 worker。

## 1. 启动必读顺序

每次新会话（包括接棒后的 `Gen-N` 主对话）启动后，立即完整阅读以下文件再开展工作：

1. `HANDOFF.md`（当前代数、最新提交、实测指标、Fold 10 封存状态与下一步原子任务）
2. `PLAN.md`（完整研究目标、双赛道设计、五大候选策略族与 Phase 1–5 验收标准）
3. `skills/explore-ecg-policy/SKILL.md`（ECG 启发式学习的错例驱动迭代与合规清单）

## 2. 单主对话不变量（Single Active Main Conversation）

任意时刻，主工作树 `C:\Users\jguo121\Documents\NKW\HL_ECG`（Orca 选择器 `identity:wt2:local:f09379bf-6c79-4114-8161-73647a596904`）**最多只允许存在一个活跃的 Codex 主对话**。一旦完成交接并确认回执，旧主对话必须立即停止一切后续操作并退出。

## 3. 模型与 Subagent 强制规范（`codex` / `gpt-6.3-astra` / `xhigh`）

- 所有接棒主对话、原生 subagent 与 Orca worker **必须**使用 **`gpt-6.3-astra`** 模型与 **`xhigh`** 推理档位。
- **积极派发 subagent 分摊工作，严禁把大段代码编写、日志检查或错例挖掘堆进主对话上下文**：
  - **原生 Codex Subagent（`spawn_agent` / `send_input` / `wait` / `close_agent`）**：用于并行开发互不冲突的模块与测试（例如 Phase 1 的 `harness/data_vault.py`、`harness/metrics.py`、`harness/audit_rules.py`）、`fit`/`dev` 错例分析、数学求解器校验，以及独立候选目录 `policies/candidates/<name>/`。结果验证完成后务必调用 `close_agent` 回收。
  - **Orca 监督子工作树 Worker**（适合需要 Git 工作树强隔离的任务，例如 Phase 4 四选一盲演锦标赛 `W / X / Y / Z` 与 `R / S / T / U`）：
    - 使用前先加载版本匹配指南：`C:\Users\jguo121\AppData\Local\Programs\Orca\resources\bin\orca.exe skills get orchestration`
    - 启动命令模板：
      ```powershell
      C:\Users\jguo121\AppData\Local\Programs\Orca\resources\bin\orca.exe orchestration worker-start --environment local --worktree new-child --name <branch-slug> --base-branch main --agent codex --model gpt-6.3-astra --effort xhigh --spec-file <spec-md-path> --json
      ```

## 4. 强制 70%–80% 上下文窗口交接协议

### 4.0 GitHub 同步（各代主对话必须执行）

主工作树的 `origin` 固定为 `https://github.com/ryanguo13/HL_ECG.git`。每次取得阶段性进展并在 `main` 完成本地提交后，立即执行 `git push origin main`，包括单独的交接提交。交接启动前须再次执行 `git push origin main` 并核实远端 `main` 与本地 `HEAD` 一致。遵守 `.gitignore`，提交前检查暂存内容，禁止推送大缓存、原始数据或任何未封存的 Fold 10 数据。推送失败时保留本地提交，排查原因并重试，不得强推或把未同步的进度写成已推送。

### 4.1 检查时机

**每完成一个子阶段、一次 Git 提交、一批 subagent 回收，以及启动任何重型实验步骤之前**，必须运行：

```powershell
C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe scripts\check_context_window.py
```

（亦可加 `--json` 获取结构化结果；该脚本基于零依赖标准库，计算实时上下文占用 `last_token_usage.total_tokens / model_context_window * 100%`。）

### 4.2 触发条件与交接六步法

一旦脚本输出 `handoff_required=True`（`usage_pct >= 70.0%`，即 `STATE=HANDOFF_NOW` [70%–80%] 或 `STATE=HANDOFF_URGENT` [>80%]），**立即停止启动新实验或新 subagent 批次**（预留 70%→80% 缓冲空间确保收尾不超窗），严格按顺序执行：

1. **收束在途任务**：等待并关闭所有活跃原生 subagent（`close_agent`）；若曾启动 Orca worker，核实 `worker-list` 中零运行中 worker。
2. **验证、提交与同步代码**：对已完成模块运行相关 `pytest` 测试，将可发布代码与实验产出干净提交至 `main`（`git status` 无未跟踪脏文件），立即执行 `git push origin main`。
3. **完整更新 `HANDOFF.md` 并推送**：递增代数（`Gen-N → Gen-(N+1)`），记录最新 commit SHA、已验证的 `fit` LOOCV 与 `dev`（Fold 9）分数、关键发现与已淘汰思路、Fold 10 封存状态、下一代可立即执行的原子任务清单，并在谱系表中追加本代交接记录。单独提交 `HANDOFF.md`（`git add HANDOFF.md; git commit -m "chore: handoff from Gen-N to Gen-(N+1)"`），立即执行 `git push origin main`。启动接棒主对话前用 `git ls-remote origin refs/heads/main` 核对远端 SHA 与 `git rev-parse HEAD` 一致。
4. **启动唯一接棒主对话**（`--prompt` 保持单引号纯文本，不含反引号、嵌套引号或换行）：
   ```powershell
   C:\Users\jguo121\AppData\Local\Programs\Orca\resources\bin\orca.exe agent launch --environment local --worktree 'identity:wt2:local:f09379bf-6c79-4114-8161-73647a596904' --agent codex --model gpt-6.3-astra --effort xhigh --prompt '你是 HL_ECG 工作区唯一接棒的独立 Codex 主对话。请立即完整阅读 AGENTS.md、HANDOFF.md 与 PLAN.md，核实当前 Git 状态与上下文监控脚本 scripts/check_context_window.py，按要求派发 gpt-6.3-astra xhigh subagent 继续推进下一阶段工作，并在上下文达到 70%-80% 时按协议交接给下一代主对话。' --json
   ```
5. **核实交付回执**：检查返回 JSON 中 `result.launch.prompt.outcome` 为 `"journaled"` 或 `"handed-to-terminal"`；若因传输异常返回错误并带 `operationId`，严格按 `orca-cli` 规范用 `--retry-launch <operationId>` 核查重试，**严禁盲目重复启动第二个主对话**。
6. **更新状态卡并退出**：可选执行 `orca.exe worktree set --environment local --worktree active --comment '<Gen-(N+1) status>' --json`；简要汇报交接回执、新句柄、最新 commit 与指标后**立即结束回合退出**。

## 5. HL 合规红线与本地只读资产

### 5.1 严禁事项（训练与推理全程）

- 严禁任何神经网络（CNN/ResNet/Transformer/SSM/MLP），**亦严禁随机或冻结 NN 变体（ROCKET/MiniROCKET/ELM/随机投影层）**。
- 严禁反向传播与梯度下降（autograd、SGD/Adam/AdamW/L-BFGS）；严格 HL 主赛道同时禁用 GBDT/XGBoost/LightGBM。
- 严禁预训练模型权重、外部数据集、教师/蒸馏信号或推理期 LLM API/Token。
- 严禁元数据泄露：主赛道推理接口仅接收单条 `12 × 5000` 心电波形，不读 `patient_id`、文件名编号、`report`、年龄/性别；Track A 严禁读取 `ptbxl_keypoints.h5` 中的外部 `QRS_on / QRS_off / T_off`。
- **Fold 10 测试集（2,155 条）在 Phase 5 写入 `policies/selected/freeze.md` 与 `seal.sha256` 前保持绝对封存。**

### 5.2 已核验只读环境与数据路径

- **Python 解释器**（只读复用，已预装 Python `3.11.16`、NumPy `2.4.6`、SciPy `1.17.1`、scikit-learn `1.9.1`、PyWavelets `1.8.0`、h5py `3.16.0`、wfdb `6.3.0`、pytest `9.2.0`、PyTorch `2.11.0+cu128`）：
  `C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe`
  （若用 PyTorch/CUDA 加速矩阵乘法/FFT/闭式求解，全程必须包裹 `torch.inference_mode()`，禁止任何 `torch.nn` 可学习层，且定稿推理策略必须支持纯 CPU NumPy/SciPy 确定性运行。）
- **只读参考仓库**：`C:\Users\jguo121\Documents\MyCAD`（**禁止修改**）。
- **只读 PTB-XL 数据**：
  - `D:\dataset\ptbxl_preprocessed_mycad\ptbxl_keypoints.h5`（`11.38 GiB`, `21,782` 条，`12 × 5000` @ 500 Hz）
  - `D:\dataset\mimic-iv-ecg-diagnostic-electrocardiogram\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\`（`ptbxl_database.csv`、`scp_statements.csv`、`records500/`、`records100/`）
- **硬件**：i5-12600KF（10C/16T）、`31.84 GiB` RAM、RTX 5060（`7.93 GiB` VRAM, CUDA 12.8）。
