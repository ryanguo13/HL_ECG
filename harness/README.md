# Track A 评测说明

## 本机复现

在仓库根目录用 PowerShell 执行。复用只读的 MyCAD 解释器时加 `-B`，无需向该环境安装项目。

```powershell
$python = 'C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe'
& $python -B -m pytest -q
& $python -B scripts/check_context_window.py
```

没有本地资产时，可在独立环境安装 `pyproject.toml` 的项目依赖及 `test` 额外依赖。用 `-m "not integration"` 跑合成测试。完整验收需要资产齐备并运行全部测试。可选的 PyTorch 运行时检查在未安装 PyTorch 时跳过。

Gen-1 在指定解释器实测 Python 3.12.14、NumPy 2.2.6、SciPy 1.16.3、scikit-learn 1.7.2、h5py 3.16.0、pandas 2.2.3、PyWavelets 1.10.0、pytest 9.2.0。历史规划中的环境快照与当前解释器有差异。逐位比较在同一解释器中执行。

## 样本顺序与封存边界

1. `DataVault` 根据 HDF5 文件长度、修改时间、SCP 字典摘要以及官方分组字段与 HDF5 根键顺序的联合摘要识别已审计资产。CSV 只投影 `ecg_id`、`patient_id`、`strat_fold` 和 `filename_hr`，用来关联记录并在过滤前核对患者互斥。候选程序没有数据路径或身份字段。
2. 对可用划分按 MyCAD 的 HDF5 原生顺序读取标签，剔除没有诊断超类的记录。实际计数必须是 fit 17,072、dev 2,146。五列依次为 NORM、MI、STTC、CD、HYP。波形只读 `ecg`，没有关键点、间期掩码或临床文本。
3. 封存期仅使用 MyCAD 的 `results/logs/mask_alignment_audit.json` 中已有的 `split_verification.ptbxl_strat_fold` 汇总核对 test 2,155 和零患者交集。独立检查 CSV 分组时可见划分归属，禁止打开 Fold 10 的 HDF5 记录组。过滤后的 test 数量须在 Phase 5 领取唯一终测权限后重新计数。集成测试对 HDF5 访问加拦截，越界即失败。
4. `vault.load("fit")` 和 `vault.load("dev")` 返回只读波形与标签。内存受限时使用 `vault.iter_batches("fit", batch_size=64)`。普通加载接口始终拒绝 test。

## 策略接口与复跑

候选目录只有两个执行入口。评测器审计后在内存中加载其源码快照，跳过包初始化及磁盘上的编译缓存。

| 文件 | 接口 | 数据边界 |
| --- | --- | --- |
| `training.py` | `fit(X_fit, y_fit) -> dict[str, np.ndarray]` | 只接收 fit，可用 `from .inference import ...` 复用推理函数 |
| `training.py` | 可选 `fit_diagnostics() -> dict[str, np.ndarray]` | 只存训练诊断量，推理阶段不可见 |
| `inference.py` | `Predictor(artifact).predict_proba(x)` | 从数值参数重新构建。每次传入独立、只读的 `(12,5000)` 波形，返回五个有限的浮点概率 |

仅允许数值数组，参数统一为小端序，禁用 pickle。评测器在独立模块实例中按正序和逆序预测并逐条要求结果完全一致。单线程 CPU P95 统计一次预热后的正序 `predict_proba` 调用耗时，排除 I/O、样本隔离复制和指标计算。部署体积计入 `inference.py`、压缩参数 `weights.npz` 和五个阈值的 `thresholds.npy`。

```powershell
& $python -B -m harness.evaluate_policy policies/seed_v0 --save seed_v0_run1
```

每次保存需用新名称。省略 `--save` 只打印报告。命令行只跑 fit → dev，缓存限于被 Git 忽略的 `results/cache/`。评测程序先完成训练、参数序列化与重载，再计算 dev 预测。超参及概率映射只允许用 fit 内部交叉验证。dev 以严格大于阈值判正，按 MyCAD 网格为每类选最大 F1，平局优先靠近 0.5。配对 Bootstrap 默认共享 1,000 次行索引抽样，种子 2026，模型差值方向为 A 减 B。

## Phase 5 专用封存格式

探索期不生成真实封存文件。定稿时，`policies/selected/seal.sha256` 按下列固定顺序逐行记录文件内容的 SHA-256 小写十六进制、两个 ASCII 空格、相对路径和 LF。不得省略文件或在 `choice/` 放入额外文件。

```text
freeze.md
choice/inference.py
choice/weights.npz
choice/thresholds.npy
```

`evaluate_frozen()` 核对封存字节，预检阈值、参数和合成输入，再由数据底座复核同一摘要，独占创建并落盘 `fold10.claim` 后才能读封存记录。领取后运行失败也会保留凭据，重新封存无法恢复次数。终测禁止重新训练和调阈值。

SHA-256 提供文件一致性校验，签发权限由受控工作树和 Git 评审保障。AST 与运行时审计用于发现违规代码，无法替代操作系统隔离或人工核查算法、常量和数据来源。只运行经审查的候选，每个进程串行评测。
