# HL_ECG 项目规划书：基于启发式学习（Heuristic Learning）的 12 导联心电图诊断研究

> **项目状态**：Phase 0（立项规划与仓库初始化完成，尚未编写或启动实验代码）  
> **核心灵感**：Jiayi Weng (`trinkle23897`), [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/#zh) (2026-12-24)  
> **本地参考项目**：`C:\Users\jguo121\Documents\MyCAD`  
> **首发基准数据集**：PTB-XL v1.0.3（500 Hz 12 导联，官方零患者泄漏 `ptbxl_strat_fold`）

---

## 1. 项目背景、核心思想与研究立意

### 1.1 Heuristic Learning（HL）范式解构

在 *Beating Neural Nets with Code*（2026.12.24）中，作者提出了一个极具颠覆性的视角：**“Code 是人工智能最早的形式，而人工智能也终将回归到 code。”**

- **传统神经网络路径（NN）**：在人类智力稀缺的条件下，我们编写粗粒度的网络结构，收集大量标注，依赖梯度下降（Backpropagation）迭代更新数百万连续权重。
- **启发式学习路径（Heuristic Learning, HL）**：直接将**策略本身表现为可执行程序代码与非神经网络统计规则**，由前沿 Coding Agent（或外部智能）根据评测反馈反复审视错例、提出结构性假设、修改代码与重跑对照实验。一旦策略定稿封存，**彻底丢弃大模型与神经网络**——推理期零 Token、零神经网络、零反向传播、完全确定性可复现。

该范式已在高维视觉与复杂博弈任务中获得强有力实证：

| 标杆任务 | HL 策略核心机制 | 关键指标（零 NN / 零梯度下降） | 对标神经网络基线 | 部署体积 |
| :--- | :--- | :--- | :--- | :--- |
| **ImageNet-1K** | `6.3 Astra` 生成 237 行推理 Python：9 尺度颜色与边缘梯度特征 + 992 簇 Fisher Vector（239,072 维）+ 闭式解 Ridge Regression + Top-25 候选上的 512 混淆类共现复查器 | **Top-1 66.0%** / Top-5 83.9% | AlexNet: 56.5% / 79.1%<br>ResNet-18: 69.8% / 89.1% | 62.18 MiB（权重） |
| **CIFAR-100（无 import 版）** | 纯代码规则与紧凑特征统计（无 kernel ridge、无外部库） | **Test Top-1 72.07%** | ResNet-20: 69.06% | **1.62 MB**（代码 + 规则） |
| **CIFAR-100（存图版）** | 含参考训练图的相似度匹配规则 | **Test Top-1 79.66%** | Wide ResNet-28-10: 81.15% | 79.93 MB |

### 1.2 为什么 12 导联心电图（ECG）是比自然图像更契合 HL 的高价值试验场？

自然图像面临遮挡、视角畸变与背景杂波，纯代码依然难以完整建模；相比之下，标准 12 导联心电图具有天然的物理、医学与部署三重契合优势：

1. **强物理与生理先验（vs. 任意二维投影）**：标准 12 导联（`I, II, III, aVR, aVL, aVF, V1–V6`）是心脏三维电偶极子向量（3D Vectorcardiogram, VCG）在固定解剖轴上的确定性线性投影，遵循严格的除极-复极生理时序（`P → PR → QRS → ST → T`）与明确物理量纲（幅值 `mV`、时限 `ms`）。这意味着显式几何变换、频谱/小波分析与电生理规则程序能以极高效率捕获核心判别信息。
2. **临床可解释性与可验证性刚需**：黑盒神经网络难以审计具体诊断依据，且在面对新病种或临床规则修正时存在灾难性遗忘风险。HL 产出的纯代码特征、门控逻辑与线性/统计权重可直接映射至临床心电学准则（如 Sokolow-Lyon 电压、QRS 时限、ST 段电平/斜率、病理性 Q 波、额面电轴偏移与冠脉解剖分区），天然支持单元测试、错例回归测试与局部无损更新（Continual Learning）。
3. **极致轻量化与边缘部署潜力**：零 GPU 依赖、确定性数值执行与字节级压缩能力，使其极其适配可穿戴设备、动态心电监测仪（Holter）与低功耗嵌入式医疗终端。

---

## 2. HL 合规红线与实验规则宪章

参照原博附录 `prompts/imagenet/6.3/seed.md` 的严格纪律，结合 ECG 信号特性制定本项目不可逾越的红线，并将在 Phase 1 中通过自动化检查脚本 `harness/audit_rules.py` 强制执行。

### 2.1 严禁项（训练期与推理期均不可触碰）

1. **严禁任何形式的神经网络**：包括 CNN、ResNet、Transformer、SSM、MLP 等全部深度模型，**亦严禁随机初始化或冻结权重的神经网络变体**（例如 ROCKET/MiniROCKET 随机卷积核、ELM 极限学习机、或深度随机投影层）。
2. **严禁反向传播与梯度下降优化器**：禁用 autograd、SGD、Adam、AdamW、L-BFGS 等任何基于梯度的参数迭代优化器。注：**GBDT / XGBoost / LightGBM 等梯度提升树在严格 HL 主赛道中同样禁用**（若需对比传统树模型表现，仅作为附录中的外部对照基线单列）。
3. **严禁预训练权重与教师蒸馏**：不得使用任何外部预训练模型、外部心电数据集或来自神经网络的教师概率/蒸馏信号。
4. **严禁推理期大模型调用**：定稿后的推理策略零 Token、零网络请求、离线确定性运行。
5. **严禁任何元数据泄露**：基础实验主赛道仅凭单条 `12 × L` 原始心电信号独立作答，严禁在特征或推理中读取 `patient_id`、文件名/记录编号、医生诊断文本（`report`）、年龄、性别等人口学或表格字段（注：`patient_id` 仅允许评测底座用于零重叠划分校验及训练内部 GroupKFold 分组隔离）。

### 2.2 允许项（HL 合法武器库）

1. **确定性数字信号处理与数学变换**：IIR/FIR 滤波、中值/多项式基线漂移去除、Hilbert 包络变换、确定性解析 Morlet/Gabor 小波与散射包络、心脏频段 FFT 功率谱及 `12 × 12` 跨导联互谱相干/协方差矩阵、对称正定（SPD）流形 Log-Euclidean 切空间投影、Kors 准正交 3D VCG 变换、一阶/二阶时间导数与空间离散度（GFP）。
2. **纯代码心电形态学与临床规则程序**：纯代码多导联 R 波检测、心拍切分、相位对齐与中位心搏（Median Beat）构建、异常早搏/伪差离群拍剥离、QRS/QT/PR 间期几何、J 点与 ST 段电平/斜率、病理性 Q 波检测、电轴计算与临床电压准则等。
3. **经典统计与闭式解学习**：训练集（`fit`）内无监督 PCA/SVD 白化、K-Means / 对角 EM-GMM 波形词典学习、Fisher Vector / VLAD 编码、闭式解多输出岭回归 $(X^\top X + D)^{-1} X^\top Y$ 及对偶 Woodbury 核岭回归、LDA / 马氏距离、多标签共现与鉴别诊断闭式重打分器、基于 `fit` 留一交叉验证（LOOCV）得分的非神经网络单调概率标定（闭式/凸统计标定）。
4. **计算加速规范**：允许使用 PyTorch / CUDA 执行**无梯度**的大规模批量矩阵乘法、FFT 与闭式线性方程求解（`torch.linalg.solve` / Cholesky），但必须全程处于 `torch.inference_mode()` 并显式验证零 autograd；**定稿推理策略必须支持纯 CPU（NumPy / SciPy）确定性运行**。

### 2.3 单策略原则与体积-性能帕累托副赛道

- **主赛道单策略原则**：最终交付必须是**单一内聚的推理策略**（单一代码目录与对应参数文件），禁止将多个独立黑盒/异构完整模型通过外部投票拼装成集成模型。
- **部署体积副赛道**：参照 CIFAR-100 实验思路，同步记录总部署体积（推理源码字节 + 参数文件字节，不含 OS 与基础 Python/NumPy 运行时），探索三个体积档位的帕累托前沿：
  - **Micro 档（`< 16 KB`）**：极简可审计临床规则 + 微型线性头；
  - **Compact 档（`< 2 MB`）**：紧凑型形态学/频谱/压缩词典策略；
  - **Full 档（`< 64 MB`）**：高维多尺度 Fisher Vector / SPD 切空间策略。

---

## 3. 本地环境、PTB-XL 数据资产与神经网络参照基线

### 3.1 本地硬件与软件环境（已核验）

| 组件 | 实测配置 |
| :--- | :--- |
| **CPU** | `12th Gen Intel(R) Core(TM) i5-12600KF`（10 核 / 16 线程） |
| **内存（RAM）** | `31.84 GiB`（全量 PTB-XL 500 Hz `float32` 波形约 `5.23 GB`，可完整常驻内存实现秒级特征提取与闭式求解） |
| **GPU** | `NVIDIA GeForce RTX 5060`（`7.93 GiB` VRAM，Compute Capability `12.0`，CUDA `12.8`） |
| **参考 Python 环境** | `C:\Users\jguo121\Documents\MyCAD\.venv`（Python `3.11.16`, NumPy `2.4.6`, SciPy `1.17.1`, scikit-learn `1.9.1`, PyWavelets `1.8.0`, h5py `3.16.0`, wfdb `6.3.0`, PyTorch `2.11.0+cu128`） |

> `HL_ECG` 后续在 Phase 1 将创建轻量级项目配置（`pyproject.toml`）与独立虚拟环境（或按需复用底层科学计算库），确保与 `MyCAD` 代码与依赖隔离。

### 3.2 本地 PTB-XL 数据集精确路径（已核验存在）

- **预打包 500 Hz 12 导联波形 + 关键点 HDF5**（约 `11.38 GiB` / `11,656.95 MB`，`21,782` 条记录，`12 × 5000` 采样点，含 `QRS_on / QRS_off / T_off`）：
  ```text
  D:\dataset\ptbxl_preprocessed_mycad\ptbxl_keypoints.h5
  ```
- **PTB-XL v1.0.3 原始数据库目录**：
  ```text
  D:\dataset\mimic-iv-ecg-diagnostic-electrocardiogram\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\
  ```
  关键文件：`ptbxl_database.csv`（`6.29 MB`）、`scp_statements.csv`（`0.01 MB`）、`records500/`、`records100/`。

### 3.3 基础实验核心任务定义与零患者泄漏划分

- **任务定义**：PTB-XL **5 大诊断超类多标签分类**（`NORM` 正常、`MI` 心肌梗死、`STTC` ST/T 改变、`CD` 传导障碍、`HYP` 心肌肥厚），输入为 500 Hz、10 秒、12 导联心电图（`shape = (12, 5000)`）。
- **主评测协议（官方零患者泄漏 `ptbxl_strat_fold`，剔除无诊断超类标签记录后）**：
  - **`fit`（训练集，Folds 1–8）**：**`17,072` 条**。所有无监督词典、均值/方差/PCA 统计、特征选择、岭回归求解、留一/K 折交叉验证与概率标定均严格限制在 `fit` 内。
  - **`dev`（开发验证集，Fold 9）**：**`2,146` 条**。用于 HL 错例诊断、`explore-ecg-policy` 结构分支选型、四选一锦标赛裁决及 `tune_thresholds_f1` 各类别最优 F1 阈值标定。
  - **`test`（独立封存测试集，Fold 10）**：**`2,155` 条**。与 `fit / dev` **患者 100% 零重叠**；HL 迭代期间由评测底座物理隔离锁死，仅在定稿写入 `freeze.md` 与 `seal.sha256` 后执行单次开箱终测。
- **对齐口径说明**：主对比表严格固定仅使用 `fit`（Folds 1–8）拟合参数 + `dev`（Fold 9）调阈值，保证与 `MyCAD` 全部神经网络基线 **100% 同训练样本公平对比**。附录可额外补充参照 Trinkle 协议、定稿后合并 `fit + dev`（Folds 1–9）闭式重拟合的结果作为参考。

### 3.4 本地 `MyCAD` 神经网络参照排行榜（我们的“AlexNet 与 ResNet-18 靶标”）

以下全部指标均直接摘自本地 `C:\Users\jguo121\Documents\MyCAD` 已完成的官方零泄漏 **Fold 10 Test（`N = 2,155`）** 评测结果：

| 参照模型 (`MyCAD`) | 类型 / 参数量 | 输入模态 | Macro-AUROC (95% CI) | Macro-AUPRC | `@0.5` Macro-F1 | `@val_tuned` Macro-F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `RF_PSF` | NN (`0.86M`) | 12-Lead ECG | `0.8849 [0.8764, 0.8939]` | `0.7420` | `0.6486` | `0.6818` |
| `Opt 24-Lead (A4b)` | NN (`2.64M`) | 24 Binary Masks | `0.8662 [0.8568, 0.8765]` | `0.6887` | `0.6416` | `0.6496` |
| `CardiacCRT` | NN (`1.98M`) | 12-Lead ECG | `0.9156 [0.9076, 0.9228]` | `0.7952` | `0.7073` | `0.7184` |
| `Euclidean_SSM` | NN (`0.86M`) | 12-Lead ECG | `0.9268 [0.9195, 0.9336]` | `0.8222` | `0.7276` | `0.7465` |
| `CRT` | NN (`2.53M`) | 12-Lead ECG | `0.9281 [0.9206, 0.9346]` | `0.8275` | `0.7319` | `0.7500` |
| **`TimesNetOpt (A4b) 12-Lead`** | **NN (`2.64M`)** | **12-Lead ECG** | **`0.9283 [0.9218, 0.9355]`** | **`0.8264`** | **`0.7546`** | **`0.7541`** |
| `TimesNetOpt (A4b) 36-Lead` | NN (`2.64M`) | 12 ECG + 24 Masks | `0.9287 [0.9217, 0.9355]` | `0.8267` | `0.7578` | `0.7520` |
| `TimesNetOpt 36+12+24 Hybrid` | 3-NN 集成 (`7.91M`) | Multimodal Fusion | `0.9308 [0.9240, 0.9376]` | `0.8320` | `0.7618` | `0.7548` |

> **补充基准参考**：  
> - 在历史 `stratified_seed42` 划分上，`Legacy TimesNet 12-Lead` 的 `Macro-AUROC = 0.8336`、`@val_tuned Macro-F1 = 0.6140`。  
> - Fold 10 五大超类细项靶标（`TimesNetOpt 12-Lead`）：`NORM = 0.9485`、`CD = 0.9231`、`STTC = 0.9375`、`MI = 0.9257`、`HYP = 0.9066`（AUROC）。

### 3.5 三级挑战目标（Target Ladder）

- **Tier 1（立住脚跟 — 击败早期深度基线）**：Fold 10 `Macro-AUROC > 0.890`，全面超越 `Legacy TimesNet` 与 `RF_PSF`。
- **Tier 2（核心突破 — 击败现代专用深度架构，对标“超越 AlexNet”）**：Fold 10 `Macro-AUROC > 0.916`，在零神经网络条件下击败 `1.98M` 参数的 `CardiacCRT`。
- **Tier 3（极限冲击 — 正面挑战 SOTA 神经网络，对标“逼近或击败 ResNet-18”）**：Fold 10 `Macro-AUROC` 冲击 **`0.925–0.930+`**（直面 `CRT 0.9281` 与 `TimesNetOpt A4b 0.9283`），并检验跨范式 `HL + TimesNetOpt` 晚融合能否在配对 Bootstrap 上统计显著突破纯神经网络上限（`> 0.931+`）。

---

## 4. 双赛道实验设计（衔接纯粹 HL 与 `MyCAD` 研究脉络）

| 赛道 | 定位 | 输入模态 | 关键点限制 | 主要对标基线（Fold 10） |
| :--- | :--- | :--- | :--- | :--- |
| **Track A** | **核心主赛道（Pure Raw ECG HL）** | 仅原始 `12 × 5000` 心电电压信号（`mV`） | **完全不读取** `ptbxl_keypoints.h5` 内的 `QRS_on / QRS_off / T_off`；任何心拍检测与波段切分均由 HL 策略自身用纯代码完成 | `CardiacCRT (0.9156)`<br>`CRT (0.9281)`<br>`TimesNetOpt 12-Lead (0.9283)` |
| **Track B** | **协同探索赛道（Interval Mask & Multimodal HL）** | (B1) 24 通道 `{0,1}` 节拍对齐掩码<br>(B2) 36 通道（12 ECG + 24 Masks）<br>(B3) `HL + TimesNetOpt` 晚概率融合 | 复用 `MyCAD` 已修复 `66.62%` 原始错位 Bug 的 `beat_aligned` 掩码（异常 QRS/ST-T 宽与重叠率 `0.00%`，保留 `99.24%` 原始 `T_off`） | `Opt 24-Lead (0.8662)`<br>`TimesNetOpt 36-Lead (0.9287)`<br>`36+12+24 Hybrid (0.9308)` |

Track B 的核心科学问题有两个：(1) 在仅保留 `{0, 1}` 间期几何的极简掩码模态上，显式时序几何规则能否追平或超过 `TimesNetOpt`？(2) HL 产出的可解释概率与神经网络概率是否具备真正的误差互补性（使用与 `MyCAD` 相同的 `boot_seed=2026`、1,000 次配对 Bootstrap 检验）？

---

## 5. HL 核心方法学与五大异构候选策略族

### 5.1 面向 ECG 定制的 `explore-policy` 迭代与四选一锦标赛机制

借鉴 `beating-neural-nets` 的 `explore-policy/SKILL.md` 与多轮锦标赛方法论，建立严格的证据驱动迭代流程：

1. **错例配对诊断**：从可回放的共同错例出发，同时抽取相似但预测正确的正例，固定追问——*“当前程序把哪两条本该区别对待的心电图当成了一样？是在信号预处理、局部表征、跨心拍聚合，还是多标签判别环节抹掉了差别？”*
2. **预先注册 `arena/ideas.md`**：在跑实验之前，书面写出至少 **5 种结构存在实质区别**的策略假设（仅调整特征维数、窗长、正则化 $\lambda$ 或核带宽**不计为**新结构）。每个假设必须明确：执行路径、与现有策略预测相反的具体心电图情形，以及触发淘汰或改写的证伪条件。
3. **两轮调参停滞强制破局（共同假设审计）**：若连续两轮只在同一套结构里调参，强制暂停并审查所有候选共享的隐含假设（例如：*“把整段 10 秒心电压缩为一个全局均值向量后一次线性打分”*必然淹没偶发早搏或短暂缺血波），必须设计并实际运行至少一条打破该假设的最小可判别对照实验。
4. **多轮“四选一”进化锦标赛（Tournament `K=4`）**：从种子策略 `seed_v0`（及 Phase 3 最优分支）出发，每轮开启 4 个独立分支（如 Round 1: `W, X, Y, Z` → 按 `dev` Fold 9 `Macro-AUROC` 选出唯一晋级者 → Round 2: `R, S, T, U`）。每次刷新最佳成绩后，必须尝试**删减/合并冗余规则**并在受影响样本上复测回退情况。
5. **防 `dev`（Fold 9）自适应过拟合纪律**：连续超参数（各特征块岭正则 $\lambda_g$、GMM 簇数、校准参数等）一律在 `fit`（Folds 1–8）内部通过闭式留一法（LOOCV）或患者分组 5 折交叉验证（GroupKFold）选优；`dev`（Fold 9）仅用于重大结构分支的晋级裁决与最终 F1 阈值标定，并全程记录 `arena/lineage.csv`。

### 5.2 针对 PTB-XL 的关键数学加速洞察（Primal vs. Dual Woodbury Ridge）

在 ImageNet 上样本量 $N = 1.28 \times 10^6 > D = 2.39 \times 10^5$，求解原空间 $D \times D$ 线性方程更经济。但 PTB-XL 的 `fit` 集规模为 **$N_{\text{fit}} = 17,072$**，而多尺度 Fisher Vector 或高阶交互特征维数 $D$ 极易达到 $50{,}000 \sim 250{,}000$（即 $D \gg N_{\text{fit}}$）。

利用 **Woodbury / 对偶岭回归恒等式**（带分块对角正则矩阵 $D_\lambda$）：

$$\left(X D_\lambda^{-1} X^\top + I_N\right)\alpha = Y \quad \Longrightarrow \quad W = D_\lambda^{-1} X^\top \alpha \in \mathbb{R}^{D \times 5}$$

- **训练期收益**：只需解一个 $17{,}072 \times 17{,}072$ 的对称正定方程（在本地 32 GB 内存 / RTX 5060 / 16 核 CPU 上仅需约 **1–3 秒**），并且可通过特征分解或帽子矩阵对角线在毫秒级完成精确 LOOCV 正则调参。
- **推理期收益**：显式回代出原空间权重 $W$ 后，推理期**无需保存任何训练样本或核矩阵**，新样本预测仅需一次轻量的 `scores = x @ W` 矩阵乘法。

### 5.3 五大实质异构的 ECG HL 候选策略族（初拟探索版图）

| 编号 | 策略族代号 | 结构本质与核心机制 | 主要攻克靶点 / 与其他策略的分歧场景 |
| :--- | :--- | :--- | :--- |
| **F1** | **`HL-FV-12Lead`**<br>多尺度导联空间 Fisher Vector | 借鉴 `6.3 Astra` ImageNet 思路迁移至 1D 多导联：构建多采样率金字塔（`500 Hz` 抓 QRS 切迹/顿挫、`125 Hz` 抓 QRS-ST 形态、`50 Hz` 抓 T 波与节律），提取 12 导联电压 + Kors 3D VCG 向量与一/二阶导数/曲率 + GFP 局部滑窗块，经 `fit` PCA 白化与对角 EM-GMM 拟合 $K$ 个波形基元，输出 Signed Square-Root + $L_2$ 归一化的 Fisher Vector，交由分块正则闭式岭回归打分 | 全局精细形态纹理与高频局部畸变（`MI`、`STTC`、`CD`、`NORM`） |
| **F2** | **`HL-BeatSync`**<br>心拍同步相位对齐 + 离群拍双流 | **打破“全局无差别滑窗统计”假设**：纯代码多导联能量包络检测 R 波序列，拆分为三条显式流：(1) **RR 节律动力学流**（心率、RMSSD、PNN50、RR 熵/变异度）；(2) **相位归一化中位心搏流**（Median Beat，精确对齐 `P / PR / QRS / J+20ms / J+60ms / T` 生理锚点提取高信噪比幅值矩阵）；(3) **异常离群拍残差流**（Max-Deviation Beat，专门捕捉偶发室早/房早与间歇性传导阻滞，防止被中位平均抹除） | 偶发心律失常、间歇性传导异常及低信噪比记录（与 F1 全局均值统计预测分歧显著） |
| **F3** | **`HL-CardioRules`**<br>电生理与 3D VCG 临床准则引擎 | 将心电学教科书诊断规则直接代码化为可审计连续量与组合判据：<br>• **`HYP`**：Sokolow-Lyon、Cornell 电压及电压-时限乘积、Peguero-Lo Presti 指标、额面电轴偏转、左室劳损继发 ST-T 反向不对称度；<br>• **`CD`**：多导联 QRS 总时限、`V1/V2` vs `I/aVL/V5/V6` 本位曲折时间（R-peak time）、rSR' 兔耳征/宽钝切迹 R 波、PR 间期延长、极度电轴偏转；<br>• **`MI`**：按冠脉解剖分区（前间壁 `V1-V2`、前壁 `V3-V4`、侧壁 `I, aVL, V5-V6`、下壁 `II, III, aVF`）统计连续导联病理性 Q 波（宽/深比）及镜像导联 ST-T 交互协同；<br>• **`STTC` / `NORM`**：相对于 TP/PR 等电位线的 J 点偏移、ST 斜率与曲率、T 波极性/对称性/平坦度、三维 VCG **空间 QRS-T 夹角**与心室梯度 | 强物理量纲敏感病种（尤其是毫伏级 **`HYP`** 电压准则与毫秒级 **`CD`** 间期边界），并支撑 `< 16 KB` Micro 极简可解释策略 |
| **F4** | **`HL-WaveletSPD`**<br>确定性解析小波散射 + SPD 流形 | **零随机卷积核**，采用解析 Morlet/Gabor 小波滤波器组提取一阶与二阶调制包络（刻画 QRS 高频振荡向低频包络的跨尺度调制），并在多频段上计算 `12 × 12`（或扩展至 `18 × 18` 含导数/VCG）正则化样本协方差矩阵，经对称正定（SPD）流形的 **Log-Euclidean 切空间映射**（$\log(\Sigma)$ 上三角向量化）编码跨导联空间相位耦合 | 跨导联传导延迟、微弱波群传播方向异常与相位耦合变化（互补于单导联形态特征） |
| **F5** | **`HL-DiffDx`**<br>多标签临床鉴别诊断复查器 | 借鉴 `6.3 Astra` 的“波斯猫 vs 安哥拉兔/博美”复查器并升级为多标签临床鉴别机制：针对典型**继发性改变混淆**——如完全性左束支阻滞（`CD`）天然伴随宽 QRS 继发 ST-T 反向偏移与高电压，易引发 `MI / STTC / HYP` 误报；左室肥厚伴劳损（`HYP`）易与原发缺血 `STTC` 混淆；`NORM` 与四大病变存在强排他约束。二阶段利用首阶段 5 类分数 + 关键生理门控量（QRS 时限、QRS-T 同/反向一致性）构建闭式条件残差修正与概率标定 | 系统性假阳性消除，重点提升 `MI / STTC / HYP` 在合并 `CD` 患者中的精确度与 AUPRC |

---

## 6. 仓库目录架构与评估隔离设计

严格区分**不可变评测底座（Immutable Harness）**与**可演进策略工作区（Agent Policy Workspace）**，杜绝评估口径漂移与测试集泄露：

```text
HL_ECG/
├── README.md                       # 项目概览、核心规则与快速导航
├── PLAN.md                         # 本项目完整研究与工程规划书
├── pyproject.toml                  # (P1 创建) 轻量依赖声明与 pytest 配置
├── harness/                        # [只读评测底座 - P1 创建，迭代期禁止策略修改]
│   ├── data_vault.py               # PTB-XL H5/CSV 加载、零患者重叠断言、Fold 10 访问锁
│   ├── metrics.py                  # 与 MyCAD 逐位对齐的 AUROC/AUPRC/F1/阈值标定与 1000x Bootstrap
│   ├── audit_rules.py              # AST/运行时合规检查（禁 autograd、禁 NN 模块、核算字节体积与延迟）
│   └── evaluate_policy.py          # 统一单样本/批量接口评测器与 SHA-256 封存校验
├── policies/                       # [HL 候选策略库 - P2~P4 演进]
│   ├── interface.py                # 统一策略契约: fit(X_fit, Y_fit) -> artifact; predict_proba(x_12x5000) -> (5,)
│   ├── seed_v0/                    # 起点基线策略
│   ├── candidates/                 # F1~F5 异构探索分支与锦标赛候选
│   └── selected/                   # 定稿封存策略 (choice/ + freeze.md + seal.sha256)
├── skills/
│   └── explore-ecg-policy/
│       └── SKILL.md                # 面向 ECG 多标签诊断定制的 HL 错例驱动探索 Skill
├── prompts/                        # 四选一锦标赛与独立会话标准任务提示词
├── arena/                          # 探索期实验工作区 (ideas.md, lineage.csv, OOF/dev 错例诊断账本)
├── results/
│   ├── benchmarks/                 # MyCAD 神经网络对照分数与配对 Bootstrap 结果
│   ├── figures/                    # 帕累托体积-性能曲线、五超类雷达图与心拍规则可解释图
│   └── reports/                    # 阶段实验报告
└── tests/                          # 数据零泄漏、指标一致性、HL 合规红线与确定性回归测试
```

### 评测与封存生命周期

```mermaid
flowchart LR
    Fit["fit 集: Folds 1-8\n(17,072 条 ECG)"] --> Inner["内部闭式调参\nLOOCV / GroupKFold\n(无监督统计/λ/概率标定)"]
    Inner --> Cand["HL 候选策略演进\nF1~F5 + 四选一锦标赛"]
    Cand --> Audit["audit_rules.py 合规门禁\n零 NN / 零梯度 / 零 Token\n统计字节体积与 P95 延迟"]
    Audit --> Dev["dev 集: Fold 9\n(2,146 条 ECG)\n错例诊断、选型与阈值标定"]
    Dev -- "探索迭代 / 规则剪枝" --> Cand
    Dev --> Seal["定稿封存\npolicies/selected/\nfreeze.md + seal.sha256"]
    Seal --> Unlock["解锁单次终测\ntest 集: Fold 10\n(2,155 条零重叠患者)"]
    Unlock --> Boot["1,000x 配对 Bootstrap\n(boot_seed=2026)\n对标 MyCAD 神经网络基线"]
```

---

## 7. 分阶段实施路线图与验收标准

| 阶段 | 阶段名称 | 核心任务 | 交付物与验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase 0** | **立项规划与仓库初始化（当前）** | 调研参考项目与本地资产，撰写完整规划书并初始化 Git 仓库 | `PLAN.md`、`README.md`、`.gitignore`、`.gitattributes`；`main` 分支干净初始提交；**不启动任何实验代码** |
| **Phase 1** | **零泄漏数据桥接与评测底座** | 对接 `ptbxl_keypoints.h5` 与官方 CSV；搭建 `harness/` 与 `pytest` 测试套件 | 单元测试确认样本数严格为 `17,072 / 2,146 / 2,155`、患者零重叠、指标与 `MyCAD/utils/metrics.py` 逐位一致；`audit_rules.py` 能拦截 `torch.nn` 与 `requires_grad=True`；无 `seal.sha256` 时 Fold 10 硬拒绝读取 |
| **Phase 2** | **种子策略 `seed_v0` 与错例谱系** | 实现极简秒级闭式策略（基础频谱/导联统计 + 岭回归 + OOF 标定）并开展首轮错例分析 | `policies/seed_v0/` 可端到端复现；输出 Fold 9 `dev` 基准分、混淆矩阵及 Top 漏报/误报可视化诊断卡（明确标注“观察量缺失” vs. “判别器混淆”） |
| **Phase 3** | **五大异构结构探索（F1–F5）** | 预先提交 `arena/ideas.md`，在相同 `fit → dev` 口径下逐一实现并配对评测 F1–F5 | 每对策略完成“改对 / 改错”样本账本与互补性分析；至少验证一次打破“全局均值线性打分”假设的结构实验；冲击 **Tier 1 (`> 0.890`) → Tier 2 (`> 0.916`)** |
| **Phase 4** | **四选一锦标赛与帕累托压缩** | 基于最优起点执行两轮 `4-way` 独立会话演化锦标赛，每轮晋级后执行冗余规则剪枝 | 输出完整 `arena/lineage.csv`；交付同一框架下的三个体积档位单策略：`Micro (< 16 KB)`、`Compact (< 2 MB)`、`Full (< 64 MB)`；力争在 `dev` 上逼近 **Tier 3 (`0.925–0.930+`)** |
| **Phase 5** | **定稿封存、Fold 10 终测与跨范式协同** | 生成 `freeze.md` 与 `seal.sha256`，解锁 Fold 10 执行单次终测与配对统计检验 | 输出 HL vs. `MyCAD` NN 完整对比表（1,000 次配对 Bootstrap 95% CI 与 p 值）；完成 Track B 扩展（24-Mask HL 及 `HL + TimesNetOpt` 晚融合显著性检验）及 23 诊断子类 / 100 Hz 泛化附录 |

---

## 8. 关键技术风险与工程避坑指南

1. **岭回归原始得分的概率校准问题**：
   - *风险*：`scores = x @ W` 输出无界实数而非 `[0, 1]` 概率；虽不影响 `AUROC / AUPRC`，但会严重破坏 `@0.5 Macro-F1`、BCE 损失以及与神经网络做概率晚融合的公平性。
   - *对策*：利用岭回归帽子矩阵的解析公式在 `fit` 集上**零额外训练成本**获得精确留一交叉验证（LOOCV）得分 $r_i = (y_i - \hat{y}_i) / (1 - H_{ii})$，再仅使用 `fit` LOOCV 得分拟合单调 Sigmoid 或分段线性保序映射，**绝不触碰 `dev` 标签拟合校准参数**。
2. **`dev`（Fold 9）多轮迭代自适应过拟合风险**：
   - *风险*：频繁观察 Fold 9 分数并筛选分支可能导致隐性选型过拟合，使 Fold 10 泛化大幅回落。
   - *对策*：一切连续超参和特征组权重均通过 `fit` 内部 LOOCV 或按患者分组的 5 折 GroupKFold（仅限训练分组时使用 `patient_id`）决定；Fold 9 严格限流用于重大结构变更裁决，每次晋级必须经过简化剪枝与回退样本核查。
3. **临床心电伪差与导联脱落鲁棒性**：
   - *风险*：PTB-XL 真实采集记录包含基线漂移、50/60 Hz 工频干扰、肌电高频噪波及饱和削顶导联，朴素特征统计或 R 波检测容易失真。
   - *对策*：在预处理层内置纯代码导联质量门控（幅度/方差异常与削顶检测），并利用肢体导联 Einthoven / Goldberger 线性恒等式（例如 `II = I + III`、`aVR + aVL + aVF = 0`）执行物理一致性校验与稳健插补/降权。
4. **跨平台数值确定性与字节复现**：
   - *风险*：不同 BLAS 后端或 GPU 半精度运算可能引入微小矩阵分解漂移（原博在 Atari/MuJoCo 复现附录中也明确报告过 AVX-512/OpenBLAS 导致的分支差异）。
   - *对策*：定稿特征汇总与闭式 Cholesky 求解统一采用确定性 `float64` 累加，参数文件按固定端序导出为 `float32 / int16` 量化数组，并编写确定性回归测试核验纯 CPU 路径下的预测最大误差上限。

---

## 参考资料

1. Jiayi Weng (`trinkle23897`). *Beating Neural Nets with Code*. 2026-12-24. <https://trinkle23897.github.io/beating-neural-nets/#zh>
2. 本地参考项目：`C:\Users\jguo121\Documents\MyCAD`（`ipynb_notebooks/analysis/training_test_mask/README.md`、`utils/ptbxl_data.py`、`utils/metrics.py`、`lab/experiments/track_a_ecg/checkpoints/`）
3. Wagner et al. *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data, 2020 (v1.0.3).
