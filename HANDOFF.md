# HL_ECG 跨对话接力状态单（`HANDOFF.md`）

## 1. 当前接力元数据

| 字段 | 当前值 |
| :--- | :--- |
| **当前活跃代数（Active Gen）** | `Gen-29` 继续纯 HL 冲击 Tier 3。**AL 保持分组 fit 胜者，五折 Macro-AUROC 0.93527971**。AR 为 0.93535120，较 AL +0.00007149，四折提高。42 项中 5 项未过，含无 STTC 的 HYP 保护。禁止改选 ARwithin、ARshift、ARq、ARr、AQflat、AQshift、AQr、APabs、APsort、APr、AOshift、AOsort、ANq、ANturn、AMabs 等任何对照。保留对 AC、AL 全部门槛。P、V 和 AA 至 AR 禁入 dev，K 的 Fold 9 已结束，唯一终测已消耗，封存不变。 |
| **最新实验复核提交** | `4f9e63972e9a30e684096ee1491630e00e4f4cf2`，已推送并核实远端 main。独立交接提交只更新本文件。 |
| **主工作区路径** | `C:\Users\jguo121\Documents\NKW\HL_ECG` |
| **GitHub 同步（所有接棒代强制执行）** | `origin` = [ryanguo13/HL_ECG](https://github.com/ryanguo13/HL_ECG)，首次推送至 `c1fe6b7`。每次阶段性本地提交后及交接启动前必须立即执行 `git push origin main`，包括独立的 `HANDOFF.md` 提交。核对远端 SHA 与本地 HEAD 一致。严格遵守 `.gitignore`，严禁推送大缓存、原始数据与未封存的 Fold 10 数据。 |
| **Orca 工作区选择器** | `identity:wt2:local:f09379bf-6c79-4114-8161-73647a596904` |
| **模型与推理档位契约** | `codex` / `gpt-6.3-astra` / `xhigh`（主对话、原生 subagent 与 Orca worker 一致） |
| **上下文窗口交接区间** | `70.0% – 80.0%`（由 `scripts/check_context_window.py` 实时判定） |
| **Fold 10 测试集封存状态** | **`CLAIMED`，2,155 条已完成唯一终测。禁止重新领取、删除凭据、改动封存或重读测试记录。** |
| **Python 解释器** | `C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe` |

## 2. 已完成基线与最新提交

- **Gen-28 执行记录。** 起于 `8b90100`。只用分组 fit。AQ [阈值、控制与历史队列](arena/next/aq_threshold.md) `7959761`、[奇偶半拍残差复算](arena/next/aq_residual.md) `db060c9`。[同对](arena/next/aq_pairs.md)、[分差与重解](arena/next/aq_margins.md)和[波形](arena/next/aq_wave.md)的关键实测反馈也已取得。先单独提交推送并核实 [AR 注册](arena/next/replicate_preregister.md) `f99f567`，才开始提取和训练。后三项 AQ 报告与测试 `3a4ad22`，判据和登记 `3016300`、求解 `598eb3f`、提取与单条推理 `f2cc60b`、[独立复算](arena/next/replicate_verify.json) `955460a`、[得分](arena/next/grouped_replicate.json)、[配对](arena/next/replicate_pairs.json)、[联合位图](arena/next/replicate_cases.json)与[两端支持](arena/next/replicate_history.json) `482bb53`、[重放](arena/next/replicate_replay.json)、[部署](arena/next/deploy_replicate.json)和[登记](arena/next/replicate_lineage.csv) `8dd3660`、[裁决与十二表](arena/next/replicate_research.md) `4f9e639`。各次提交立即推送核对。
- **Gen-28 验收。** 70 分片、17,054 条有拍、17,033 条至少五拍，195,667 拍参与，无整段退化。独立复算 225 条含缺拍、短拍、AC 缺窗，最大误差 <1.96×10⁻¹³。15 个训练分区、七臂六格、35 个外折头。全格训练及留出 ARbase 对 AL、ARoff 对 AC 原分最大误差 <4.62×10⁻¹⁴、<6.08×10⁻¹⁴，正规方程残差 <1.09×10⁻¹¹。AR 最大 220,890 B，单线程 CPU P95 折均 18.14 ms，正反序逐位一致。AQ 阈值复核初次误用了控制的反向索引，已按原表方向核对反向计数并通过回归。指定解释器 `python -B -W error -m pytest -q --tb=short` 加文件名匹配 `^test_next_(aq_|replicate(?!_report)|ap_|passage|ao_|allocation|innovation|transport|warp|scatter|transfer|cross|masked_ridge|metrics)` 1,742 项通过，另 replicate_report 六项通过。交接复验五项 aq_、replicate_release、history、report、verify 共 185 项通过。两批六位 gpt-6.3-astra xhigh 原生子代理都已结束。运行时无独立 close_agent，已核实零在途。未启动 Orca worker。主监控首次报 71.05% 后只做交接。未访问 dev、终测记录或归档、关键点、外部预测。底座、原 T 和封存未改。

- **Gen-27 执行记录。** 起于 `5a25415`，只用分组 fit。完成 AP [端点、切点与 43/11 队列](arena/next/ap_threshold.md) `a087b42`、[波形及近分匹配](arena/next/ap_wave.md)和[原分、分母及重解](arena/next/ap_margins.md)实测 `1af07e7`、[同对及匹配](arena/next/ap_pairs.md) `7c904dc`。先单独提交推送并核实 [AQ 注册](arena/next/passage_preregister.md) `e6a80f7`，才开始提取训练。AP 同对测试和波形报告 `05c9a66`，AP 分差报告与 AQ 提取、单条推理、分区求解 `9170be5`，逐格角度复核、判据、配对、历史和登记代码 `a08ed51`，[独立复算](arena/next/passage_verify.json) `6b8bd18`，[分数](arena/next/grouped_passage.json)、[配对](arena/next/passage_pairs.json)、[联合位图](arena/next/passage_cases.json)和[两端支持](arena/next/passage_history.json) `ea64151`，[重放](arena/next/passage_replay.json)、[部署](arena/next/deploy_passage.json)和[登记](arena/next/passage_lineage.csv) `b6f76ef`，[裁决及十二表核查](arena/next/passage_research.md) `d8797b1`。各阶段立即推送并核对远端。
- **Gen-27 验收。** 70 片，17,054 条有拍，17,033 条至少五拍，195,667 拍参与预测，无退化。显式删拍、逐带分配独立复算 160 条至少五拍、18 条缺拍、21 条短拍、26 条 AC 缺窗，共 225 条，最大误差 <1.96×10⁻¹³。净行程误差 <1.78×10⁻¹⁵，逐格能量差 <2.09×10⁻¹⁷。首次求解因复用 AP 的排序断言中止，更正为 AQ 逐格能量、末行及角度核查后重跑，未改公式、判据或已提取的分片。15 训练分区、七臂六格、35 外折头。全格训练和留出 AQbase 对 AL、AQoff 对 AC 原分最大误差 <4.62×10⁻¹⁴、<6.08×10⁻¹⁴，正规方程残差 <1.09×10⁻¹¹。AQ 最大 221,251 B，单线程 CPU 的 P95 折均 16.24 ms，正反序逐位一致。交接前使用指定解释器 `python -B -W error -m pytest -q --tb=short` 加文件名匹配 `^test_next_(ap_|passage|ao_|allocation|innovation|transport|warp|scatter|transfer|cross|masked_ridge|metrics)` 的测试，1,424 项全部通过。五位 gpt-6.3-astra xhigh 原生子代理全部结束，当前工具没有独立 close_agent，已核实零在途任务。未启动 Orca worker。主监控首次报 70.04% 后仅验证与交接。未接触 dev 记录、终测记录或归档、关键点与外部预测，底座、原 T 和封存未改。

- **Gen-26 执行记录。** 起于 `e34aa6e`。仅用分组 fit，完成 AO [预测和残差的能量、幅度和时间偏差](arena/next/ao_wave.md) `dde2c87`、[幅度匹配与近邻](arena/next/ao_near.md) `8dd7ccc`、[阈值与端点](arena/next/ao_threshold.md) `d24d08f`、[同对及匹配](arena/next/ao_pairs.md) `a031029`、[原分与重解](arena/next/ao_margins.md) `7952791` 和九表核查 `745f915`。先单独提交推送并核实 [AP 注册](arena/next/allocation_preregister.md) `91076a1`，再开始提取和训练。单条推理与提取 `9a52e0f`、分区求解与方程 `92850e0`、判据与配对 `f39bfde`、[显式删拍和能量边际复算](arena/next/allocation_verify.json)及历史和登记代码 `c091136`、[分数](arena/next/grouped_allocation.json)、[配对](arena/next/allocation_pairs.json)与[联合位图](arena/next/allocation_cases.json) `0d8dc2a`、[历史和两端支持](arena/next/allocation_history.json)、[重放](arena/next/allocation_replay.json)、[部署](arena/next/deploy_allocation.json)和[登记](arena/next/allocation_lineage.csv) `419756d`、[裁决与十二表核对](arena/next/allocation_research.md) `f1b7dec`。每次阶段提交立即推送并核对远端。
- **Gen-26 验收。** 70 分片，17,054 条有拍，17,033 条至少五拍，195,667 拍参与预测，无退化。显式删拍复算 160 条至少五拍，另 18 条缺拍、21 条短拍、26 条 AC 缺窗，合计 225 条，最大绝对误差 <1.96×10⁻¹³。全量边际误差 <6.22×10⁻¹⁵。15 个训练分区、七臂六格、35 外折头。全格训练和留出 APbase 对 AL、APoff 对 AC 最大原分差 <4.62×10⁻¹⁴、<6.08×10⁻¹⁴，正规方程残差 <1.09×10⁻¹¹。AP 最大 220,416 字节，CPU 单线程 P95 折均 16.22 ms，正反序逐位一致。指定解释器 `python -B -W error -m pytest -q --tb=short` 加文件名匹配 `^test_next_(allocation(?!_report)|ao_|an_|innovation|transport|warp|scatter|transfer|cross|masked_ridge|metrics)` 共 1,196 项通过，allocation_report 另 6 项通过。交接复验五项 ao_ 及 allocation_verify、allocation_release、allocation_history、allocation_report 共 148 项通过。七位 gpt-6.3-astra xhigh 原生子代理都已结束，当前无独立 close_agent，列表确认零在途。未启动 Orca worker。主监控首次报 70.08% 后只收尾交接。未读 dev 或终测记录、终测归档、外部预测或关键点，原 T、底座和封存不变。

- **Gen-25 执行记录。** 起于 `64290fb`。仅用分组 fit，完成 AN [阈值与两端](arena/next/an_threshold.md) `639e95a`、[近分错对与胸导局部变化](arena/next/an_local.md) `83b8f54`、[同对与匹配](arena/next/an_pairs.md)和[分差与实际删减](arena/next/an_margins.md) `fcede23`、[逐拍导联图与支持](arena/next/an_graph.md) `eaedd43`。先独立提交、推送并核对 [AO 注册](arena/next/innovation_preregister.md) `9175726`，再提取和训练。提取和单条推理 `004a850`、分区求解和方程 `dc5ae7b`、判据和分层 `5e3e3ef`、[显式删拍复算](arena/next/innovation_verify.json) `83079e3`、[得分](arena/next/grouped_innovation.json)、[配对](arena/next/innovation_pairs.json)与[联合位图](arena/next/innovation_cases.json) `308e5e1`、[历史和两端支持](arena/next/innovation_history.json)、[重放](arena/next/innovation_replay.json)、[部署](arena/next/deploy_innovation.json)和[登记](arena/next/innovation_lineage.csv) `d6da7e4`、[裁决和九表核对](arena/next/innovation_research.md) `80fdae8`。每次提交立即推送并核对远端。
- **Gen-25 验收。** 70 分片，17,054 条有拍，17,033 条至少五拍，195,667 拍参与预测，无退化。独立复算 160 条至少五拍、18 条缺拍、21 条短拍、26 条 AC 缺窗，共 225 条，最大误差 <2.71×10⁻¹³。15 个训练分区、七臂六格、35 外折头。全格训练和留出 AObase 对 AL、AOoff 对 AC 最大原分差 <4.62×10⁻¹⁴、<6.08×10⁻¹⁴，正规方程残差 <1.09×10⁻¹¹。AO 最大 219,824 字节，CPU 单线程 P95 折均 15.67 ms，正反序逐位一致。错拍浮点相等和守卫内替换的合成测试已修正，策略未改。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(an_|innovation(?!_report)|am_|transport|al_|warp|scatter|transfer|cross|masked_ridge|metrics)` 共 1,034 项通过，另 innovation_report 四项通过。交接复验五个 an_ 和 innovation_report、innovation_release、innovation_history、innovation_verify 共 131 项通过。两批六位指定配置原生子代理均结束，当前无独立 close_agent，已核实零在途。未启动 Orca worker。主监控首次报告 70.33% 触发 HANDOFF_NOW 后只收尾交接。未访问 dev 记录、终测记录或归档、外部预测或关键点。原 T、底座和封存不变。

- **Gen-24 执行记录。** 起于 `e214450`。只用分组 fit，完成 AM [早晚、能量与分布复算](arena/next/am_beats.md) `8f9050b`、[极低分池和切点](arena/next/am_threshold.md)、[固定两头与实测重解](arena/next/am_margins.md) `20e48f4`、[同对和匹配](arena/next/am_pairs.md)与分差表核查 `0904286`。只在独立提交推送并核对 [AN 注册](arena/next/transport_preregister.md) `5645a73` 后才提取和训练。单条推理和提取 `241c432`、求解与判据 `ee02f0e`、[独立复算](arena/next/transport_verify.json) `73d49d7`、[得分](arena/next/grouped_transport.json)、[配对](arena/next/transport_pairs.json)、[联合位图](arena/next/transport_cases.json)、[历史翻转](arena/next/transport_history.json)、[重放](arena/next/transport_replay.json)、[部署](arena/next/deploy_transport.json)与[登记](arena/next/transport_lineage.csv) `3c281df`、[裁决和十表核对](arena/next/transport_research.md) `ab84ccc`。每次提交均立即推送并核对远端。
- **Gen-24 验收。** 70 片，17,054 条有拍，17,033 条至少五拍，195,667 拍参与构图，无退化。独立复算 160 条至少五拍、18 条缺拍、21 条短拍、26 条 AC 缺窗，共 225 条，最大误差 <3.11×10⁻¹⁴。15 个训练分区、七臂六格、35 个外折头。全格训练和留出 ANbase 对 AL、ANoff 对 AC 最大原分差分别 <4.62×10⁻¹⁴、<6.08×10⁻¹⁴，正规方程残差 <1.09×10⁻¹¹。AN 最大 219,701 字节，CPU 单线程 P95 折均 15.22 ms，正反序逐位一致。预跑时历史测试缺尚未生成的公开表，产齐后通过。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(am_|clock|transport(?!_report)|al_|warp|ak_|scatter|transfer|cross|masked_ridge|metrics)` 共 1,014 项通过，transport_report 另 5 项通过。交接复验四个 am_ 和 transport_history、transport_report、transport_release、transport_verify 共 116 项通过。两批六位指定配置原生子代理均结束，当前无独立 close_agent，列表核实零在途。未启动 Orca worker。首次 71.03% 触发 HANDOFF_NOW 后只做交接。未访问 dev 记录、终测记录或归档、外部预测、关键点，原底座、T 与封存不变。

- **Gen-23 执行记录。** 起于 `2de30d2`。只用分组 fit 做 AL [晋级余量](arena/next/al_sensitivity.md) `aa3ff3f`、[极低分及切点](arena/next/al_threshold.md) `b6df4f2`、[同对](arena/next/al_pairs.md) `deff0a5`、[分差删减](arena/next/al_margins.md) `97525e7`、[逐拍与配准方向](arena/next/al_beats.md) 实测 `eebc95d`、补报告 `2e003c2`。依据已核实的五项结果独立提交、推送并核对 [AM 注册](arena/next/clock_preregister.md) `603d4f1` 后才提取和训练。提取、推理及求解 `93ebc5c`、[独立核验](arena/next/clock_verify.json)和判据 `bcf254d`、[得分](arena/next/grouped_clock.json)、[配对](arena/next/clock_pairs.json)、[联合位图](arena/next/clock_cases.json)、[历史翻转](arena/next/clock_history.json)、[重放](arena/next/clock_replay.json)、[部署](arena/next/deploy_clock.json)与[登记](arena/next/clock_lineage.csv) `80a4962`、[裁决](arena/next/clock_research.md) `4f0ff52`。各阶段立即推送并核对远端。
- **Gen-23 验收。** 用户中断后要求继续所有进度。中断时 AM 仅有 65 片、无清单，进程已结束。重建并核验全部 70 片，17,054 条有拍。独立复算 225 条误差 <3.11×10⁻¹⁴。15 个训练分区、七臂六格、35 个外折头。AMbase 对 AL 与 AMoff 对 AC 全格最大原分差分别 <4.62×10⁻¹⁴、<6.08×10⁻¹⁴，正规方程残差 <1.09×10⁻¹¹。AM 最大 219,390 字节，CPU 单线程 P95 折均 16.39 ms，正反序逐位一致。报告未齐、测试路径通配符及三项合成用例已处理，未改判据。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(al_|clock|ak_|warp|scatter|transfer|cross|masked_ridge|metrics)`，排除 clock_report 后 775 项通过，另 clock_report 四项通过。交接复验五项 al_ 及 clock_report、clock_release、clock_history、clock_verify 共 114 项通过。中断前后均派发指定配置原生子代理，当前无独立 close_agent，列表确认零在途任务。未启动 Orca worker。首次监控报告 70.01% 后只收尾交接。未访问 dev 记录、终测记录或归档、外部预测及关键点，原 T、底座、封存未改。

- **Gen-22 执行记录。** 起于 `bc6bd81`。仅用分组 fit 做 [AK 极低分与切点](arena/next/ak_threshold.md) `060ce8e`、[同对与分层](arena/next/ak_pairs.md) `707dba7`、[原分与删减](arena/next/ak_margins.md) `3a1329f`、[整拍与边界](arena/next/ak_beats.md)和[近分匹配](arena/next/ak_timing.md) `e85abab`。先独立提交、推送并核实 [AL 注册](arena/next/warp_preregister.md) `fc9d268` 才提取和训练。判据和同对 `63764ee`、求解与独立核对 `916a0b1`、提取与登记代码 `fe1ecc8`、[独立复算](arena/next/warp_verify.json) `714ac98`、[分数](arena/next/grouped_warp.json)、[配对](arena/next/warp_pairs.json)和[联合位图](arena/next/warp_cases.json) `2b2724c`、[重放](arena/next/warp_replay.json)、[部署](arena/next/deploy_warp.json)、[登记](arena/next/warp_lineage.csv)和[裁决](arena/next/warp_research.md) `df0faeb`。各次提交均立即推送并核对远端。
- **Gen-22 验收。** 70 分片，17,054 条有拍，195,714 拍中 195,667 拍参与配准。原 Irel 和 ALsame 对 AG 逐位一致。独立复算 160 条至少五拍、18 条 I 缺拍、21 条短拍、26 条 AC 缺窗，共 225 条，误差约 1.013×10⁻¹³ 以下，至少五拍无块退化。15 个训练分区、七臂六格、35 个外折头。训练和留出控制原分误差 <6.00×10⁻¹⁴，等效重复原分和惩罚误差 <3.56×10⁻¹⁵，正规方程残差 <1.10×10⁻¹¹。AL 最大 209,827 字节，CPU 单线程 P95 折均 36.68 ms，正反序逐位一致。早期测试缺尚未生成的模块或公开工件，齐备后均通过。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(ak_|warp|aj_|scatter|ai_|steady|ah_|bend|ag_|lag|transfer|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，不含 warp_report 的 1,477 项通过，warp_report 另 2 项通过。交接时复验五项 ak_ 及 warp_report、warp_release、warp_verify 共 96 项通过。两批六位指定配置原生子代理全部结束，运行时无独立 close_agent，已核实无在途代理。未启动 Orca worker。首次报告 70.06% 后仅收尾和交接。未读 dev 记录、终测记录或归档、外部预测和关键点，原 T、底座及封存未改。

- **Gen-21 执行记录。** 起于 `7705bb6`。[AJ 逐拍与共同变化](arena/next/aj_beats.md) `e987081`、[切点及极低分](arena/next/aj_threshold.md) `f67b5cb`、[同组与跨组](arena/next/aj_pairs.md) `3631534`、[原分、删减与旧列共享](arena/next/aj_margins.md) `5b02b3f`。独立提交推送并核对 [AK 注册](arena/next/scatter_preregister.md) `7d26290` 后才提取和训练。提取、单条推理和判据 `45a9393`、分区求解及等效重复 `31577da`、[波形复算](arena/next/scatter_verify.json) `146b105`、[分数](arena/next/grouped_scatter.json)与[联合位图](arena/next/scatter_cases.json) `177d46f`、[重放](arena/next/scatter_replay.json)、[部署](arena/next/deploy_scatter.json)、[登记](arena/next/scatter_lineage.csv)及[裁决](arena/next/scatter_research.md) `3774e31`。每次阶段提交立即推送核实远端。
- **Gen-21 验收。** 70 个分片，17,054 条有支持，共 195,714 拍。独立复算 160 条至少五拍、18 条 I 缺拍、21 条短拍、26 条 AC 缺窗，共 225 条，误差 <5.67×10⁻¹⁵。15 分区、七臂六格五输出、35 个外折头。全格训练和留出控制原分差 <6.00×10⁻¹⁴，AKsame 对 AG 为零，等效重复原分和惩罚误差均 <3.56×10⁻¹⁵，正规方程残差 <1.10×10⁻¹¹。AK 最大 208,998 字节，CPU 单线程 P95 折均 32.58 ms，正反序逐位一致。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(aj_|scatter|ai_|steady|ah_|bend|ag_|lag|transfer|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，先排除 scatter_release、scatter_report 共 1,261 项通过，两文件另 16 项通过。交接复验四项 aj_ 及 scatter_verify、scatter_release、scatter_report 共 80 项通过。两批六位指定配置原生子代理全部结束，当前无独立 close_agent，列表确认零在途。未启动 Orca worker。首次监控报 70.16% 后只做收尾交接。未访问 dev 记录、终测记录或归档、外部预测或关键点，原底座、原 T 和封存未改。

- **Gen-20 执行记录。** 起于 `4f69469`。[AI 同对匹配](arena/next/ai_pairs.md)和[极低分及切点](arena/next/ai_threshold.md) `7a110bc`、[持续份额和近分匹配](arena/next/ai_level.md) `d0e4a99`、[逐拍分差与实际删减](arena/next/ai_margins.md) `2f99bba`。独立提交并核对远端 [AJ 注册](arena/next/steady_preregister.md) `6715b4a` 后才提取与训练。提取和单条推理 `8009f53`、分区求解及等效重复 `e8bd0df`、判据和登记代码 `768ef0f`、[独立复算](arena/next/steady_verify.json) `9101033`、[分数和判据](arena/next/grouped_steady.json)及[同对与分层](arena/next/steady_cases.json) `c19585f`、[重放](arena/next/steady_replay.json)、[部署](arena/next/deploy_steady.json)、[登记](arena/next/steady_lineage.csv)和[研究裁决](arena/next/steady_research.md) `879c939`。每次阶段提交均立即推送并核对远端。
- **Gen-20 验收。** 70 个分片，17,054 条有支持，195,714 拍。独立复算 160 条有支持、18 条 I 缺拍、26 条 AC 缺窗、另 9 条触顶，共 213 条，误差 <3.74×10⁻¹⁴。AJturn 触顶导致逐拍持续项能量损失 Q 11.556%、R 8.367%，不能单独识别导联错向作用。AJflat 未触顶。15 分区、七臂六格五输出、35 外折头。训练和留出全格控制原分差 <6.00×10⁻¹⁴，AJsame 对 AG 为零，等效重复的原分和惩罚误差均 <3.56×10⁻¹⁵。正规方程残差 <1.10×10⁻¹¹。AJ 最大包体 208,985 字节，单线程 CPU P95 折均 31.80 ms，正反序逐位一致。独立核验的极小量合成测试改为直接验差向量和保护后能量，避免总范数舍入打平。首次推送后监控命令路径转义错误，已立即用正确路径补查并修复调用。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(ai_|steady|ah_|bend|ag_|lag|transfer|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)` 的 1,108 项通过。补录重放部署后发布复验 23 项通过，交接时复验 steady_release、steady_report、steady_verify 和四个 ai_ 审计共 76 项通过。三位指定配置原生子代理均已结束，当前无独立 close_agent，列表核实零在途。未启动 Orca worker。监控首次报告 70.00% 且 HANDOFF_NOW 后只做收尾。未访问 dev 记录、终测记录或归档、外部预测或关键点，底座、原 T 和封存未改。

- **Gen-19 执行记录。** 起于 `22c03bf`。[AH 阈值与端点](arena/next/ah_threshold.md) `e99b2f3`、[分差和删减](arena/next/ah_margins.md) `81b46a0`、[同对和匹配](arena/next/ah_pairs.md) `4498383`、[步差和转向](arena/next/ah_geometry.md) `1872c8c`。独立提交推送并核对 [AI 注册](arena/next/bend_preregister.md) `aa3285b` 后才提取和训练。提取及单条推理 `50b6193`、分区求解及判据 `b67e2d0`、[独立复算](arena/next/bend_verify.json) `cd94a06`、[分数](arena/next/grouped_bend.json)和[同对分层](arena/next/bend_cases.json) `0f02d6f`、[重放](arena/next/bend_replay.json)、[部署](arena/next/deploy_bend.json)、[登记](arena/next/bend_lineage.csv)及[裁决](arena/next/bend_research.md) `068752e`。阶段提交立即推送，分差审计首次推送遇 TLS 握手失败，普通重试后成功。各次均已核对远端。
- **Gen-19 验收。** 全部 70 个分片，17,054 条有有效拍，195,714 拍均未触发缩放保护。独立复算 160 条有支持、18 条 I 缺拍、26 条 AC 缺窗，后两组无交集，最大误差 <3.78×10⁻¹⁵。15 分区、七臂六格五输出、35 个外折头，训练及留出全格控制原分差 <6.00×10⁻¹⁴，AIsame 对 AG 为零，正规方程残差 <1.10×10⁻¹¹。AI 最大包体 208,646 字节，单线程 CPU P95 折均 33.18 ms，正反序逐位一致。首次同对复算的全体掩码已改为显式布尔值，合成分区测试的空标签占位已纠正。指定解释器 `python -B -W error -m pytest -q` 加文件名匹配 `^test_next_(ah_|bend|ag_|lag|transfer|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，952 项通过。交接复验 bend_release、bend_verify、bend_report 和四个 ah_ 审计共 72 项通过。三位指定配置原生子代理均已完成，当前环境没有独立 close_agent，已通过列表核实零在途。未启动 Orca worker。首次监控 70.15% 触发 HANDOFF_NOW 后只做收尾。无 dev 记录、终测记录或归档、外部预测、关键点访问，原底座、T 和封存未改。

- **Gen-18 执行记录。** 起于 `96402da`。[AG 阈值与共享端点](arena/next/ag_threshold.md) `308659f`、[同对和匹配](arena/next/ag_pairs.md) `f705fc5`、[二阶矩及重复性](arena/next/ag_moments.md) `12a9450`、[分差及删减](arena/next/ag_margins.md) `be61762`。独立提交并推送核实 [AH 注册](arena/next/lag_preregister.md) `b387468` 后才提取和训练。求解与独立方程 `5942caf`、判据和同对 `6131e81`、提取与单条推理 `4b52707`、[独立波形核验](arena/next/lag_verify.json) `95432da`、[分数](arena/next/grouped_lag.json)及[配对与分层](arena/next/lag_cases.json) `7a6f0df`、[重放](arena/next/lag_replay.json)、[部署](arena/next/deploy_lag.json)、[登记](arena/next/lag_lineage.csv)与[裁决](arena/next/lag_research.md) `6e113f2`。每次提交均立即推送和核对。
- **Gen-18 验收。** 70 个分片，原 Irel 639 列及 AHsame 对 AG 逐位一致。独立复算 160 条有支持、18 条 I 缺拍、26 条 AC 缺窗及另 3 条缩放触顶记录，合计 207 条，最大误差 <3.78×10⁻¹⁵。195,714 拍中仅 AHjump Q 的 5 拍触发 12 倍上限，占该块目标能量 0.005853%。15 分区、七臂六格五输出、35 个外折头，训练和留出全格控制原分差 <6.00×10⁻¹⁴，AHsame 对 AG 为零，正规方程残差 <1.10×10⁻¹¹。AH 最大 208,362 字节，单线程 CPU P95 折均 33.03 ms，正反序逐位一致。首次复盘测试时 ag_margins.md 尚在撰写，补齐后 12 项通过。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(ag_|lag|transfer|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，805 项通过。交接复验 lag_release、lag_report、lag_verify 和四项 ag_ 审计共 64 项通过。三位指定配置原生子代理均已完成，当前环境无独立 close_agent，已核对列表零在途。未启动 Orca worker。主上下文首次报告 70.67% 后只做交接。没有访问 dev 记录、终测记录或归档、外部预测与关键点，底座、原 T 和封存未改。

- **Gen-17 执行记录。** 起于 `96252cd`。[AF 阈值与低分配对](arena/next/af_threshold.md) `18c0780`、[同对匹配](arena/next/af_pairs.md)和[原分分账](arena/next/af_margins.md) `82eda03`、[轨迹退化](arena/next/af_trajectory.md) `93d2cd0`。独立提交并推送核实 [AG 注册](arena/next/transfer_preregister.md) `ff403ac` 后才提取和训练。判据与配对 `61e1a0b`、分区求解及独立方程 `092af7a`、提取与单条推理 `d354e36`、[独立波形核对](arena/next/transfer_verify.json)和登记复核代码 `54946b1`、[得分](arena/next/grouped_transfer.json)和[同对回退](arena/next/transfer_cases.json) `369aa8a`、[重放](arena/next/transfer_replay.json)、[部署](arena/next/deploy_transfer.json)、[登记](arena/next/transfer_lineage.csv)与[裁决](arena/next/transfer_research.md) `445581e`。逐次立即推送核对。
- **Gen-17 验收。** 70 个分片，旧 Irel 639 列逐条一致。160 条有支持、18 条缺 I 有效拍及 26 条 AC 缺窗，后两组无交集。独立复算最大误差 <3.78×10⁻¹⁵。15 个训练分区、七臂六格五输出、35 个外折头。训练及留出控制原分差 <6.00×10⁻¹⁴，正规方程残差 <1.10×10⁻¹¹。AG 最大包体 207,657 字节，单线程 CPU P95 折均 30.27 ms，正反序逐位一致。AF 合成例中的相邻双非零步计数由 2 修正为 1。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(af_|transfer|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，711 项通过。发布与报告 12 项通过。交接复验 transfer_release、transfer_report、transfer_verify、四个 af_ 复盘共 59 项通过。三位指定配置原生子代理均完成，当前运行时无独立 close_agent，列表核实零在途子任务。未启动 Orca worker。主上下文首次报告 70.35% 后只做收尾。未访问 dev 数据、终测记录或归档、外部预测与关键点，原封存和底座未改。

- **Gen-16 执行记录。** 起于 `ced1f9d`。[AE 固定阳性与相位分账](arena/next/ae_matched.md) `3d21c5e`、[同对分层](arena/next/ae_pairs.md)与[原分分解](arena/next/ae_margins.md) `d183d6f`、[主峰时间和相位能量](arena/next/ae_phase.md) `960fb2c`。独立提交推送核实 [AF 注册](arena/next/alignment_preregister.md) `d1ed52b` 后才提取和训练。判据和配对 `fb1525c`、提取与推理 `6fa8d05`、求解与独立方程 `e5449b3`、复算代码 `195392c`、[波形核验](arena/next/alignment_verify.json) `e48cdb6`、[分数](arena/next/grouped_alignment.json)和[同对回退](arena/next/alignment_cases.json) `a8491d9`、[重放](arena/next/alignment_replay.json)、[部署](arena/next/deploy_alignment.json)、[登记](arena/next/alignment_lineage.csv)、[交集](arena/next/alignment_overlap.json)与[裁决](arena/next/alignment_research.md) `cec4d02`，AF 独有翻转和三张表复核 `4607c17`。各次提交均立即推送核对。
- **Gen-16 验收。** 70 个分片，旧 Irel 639 列逐条一致。160 条有支持及 18 条缺 I 有效拍、26 条 AC 缺窗，后两组无交集，独立复算误差 <3.78×10⁻¹⁵。15 训练分区，七臂六格五输出，35 个外折头，全格训练和留出控制原分差 <6.00×10⁻¹⁴，正规方程残差 <1.10×10⁻¹¹。AF 最大包体 223,124 字节、CPU 单线程 P95 折均 42.24 ms，正反序逐位一致。第一次重放因得分文件尚未生成被拒，完整计分后重放成功，无重训。发布测试沿用了 AE 维数，已更正为注册宽度。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(ae_|alignment|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，622 项通过。增加报告两项回归后，交接复验 alignment_release、alignment_overlap、alignment_verify 和四项 ae_ 复盘共 72 项通过。三位指定配置原生子代理两阶段均已完成，运行时无独立 close_agent，已通过列表确认零在途任务。未启动 Orca worker。首次 70.19% 触发 HANDOFF_NOW 后仅做收尾及交接。未访问 dev 数据、终测记录或归档、关键点与外部预测，原封存和底座未改。

- **Gen-15 执行记录。** 起于 `61522b9`。[同惩罚主峰符号](arena/next/ad_polarity.md) `d93e880`、[AD 同对与匹配](arena/next/ad_pairs.md) `471387e`、[伴 MI 的 STTC](arena/next/ad_sttc.md) `a8fa656`。据此和已核实的第 1、3 折留出分差独立提交推送并核实 [AE 注册](arena/next/orientation_preregister.md) `1c18bf6`。[AD 完整波形分差复核](arena/next/ad_margins.md) `4529698`。注册后才开始 AE 观测与训练。提取与单条推理 `9d5d357`，首次提取在策略守卫内打开波形被拒，改由评测层先读取并加回归测试 `862e041`，完整重建全部 70 个分片。[独立复算](arena/next/orientation_verify.json)、判据及同对 `d75a2c3`，求解与检查 `4aacb4c`，[分数](arena/next/grouped_orientation.json)与[同对](arena/next/orientation_cases.json) `92b885a`，[重放](arena/next/orientation_replay.json)、[部署](arena/next/deploy_orientation.json)和[登记](arena/next/orientation_lineage.csv) `ad1618c`，[交集](arena/next/orientation_overlap.json)和[裁决](arena/next/orientation_research.md) `8b62427`。每次提交均立即推送并核对远端。
- **Gen-15 验收。** 15 个分区、七臂六格五输出、35 个外折头。全格训练和留出最大控制差 <6.01×10⁻¹⁴，正规方程残差 <1.10×10⁻¹¹。160 条有支持波形另加 18 条缺 I 有效拍和 26 条 AC 缺窗，后两者无交集，复算误差 <3.78×10⁻¹⁵。AE 最大包体 227,942 字节、CPU 单线程 P95 折均 23.68 ms，正反序逐位一致。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(ad_|orientation|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，523 项通过。随后新增报告两表核对，修正 AEsym 末位舍入，交接复验 orientation_release、orientation_overlap、orientation_verify 和四个 ad_ 审计共 56 项通过。三位指定配置原生子代理两阶段任务全部完成，运行时无独立 close_agent，已核对零在途任务。未启动 Orca worker。首次报告 70.03% 后只做交接。未访问 dev 数据、终测记录或归档、外部预测、关键点，原封存与底座未改。

- **Gen-14 执行记录。** 起于 `dab4145`。[AC 四格同对](arena/next/ac_pairs.md)和[交叉矩来源](arena/next/ac_origin.md) `70fd28e`、[固定阳性](arena/next/ac_matched.md)和[旧列及四组轴分差](arena/next/ac_margins.md) `8c64bfc`。单独提交推送并核实 [AD 注册](arena/next/conditional_preregister.md) `7cff939` 后才提取和训练。判据 `0911f3f`、提取与单条推理 `7770a04`、同对 `0ae246a`、求解与独立核验 `d596347`、[波形复算](arena/next/conditional_verify.json) `85ce14f`、[分数](arena/next/grouped_conditional.json)和[同对回退](arena/next/conditional_cases.json) `481db4a`、[重放](arena/next/conditional_replay.json)和[交集](arena/next/conditional_overlap.json) `a28243a`、[登记](arena/next/conditional_lineage.csv)及[裁决](arena/next/conditional_research.md) `2134b3b`。发布验证器最初把 K 的整张类别表与单类比较，补上类别索引后逐类一致。每次均立即推送并核实远端。
- **Gen-14 验收。** 70 分片、15 个训练分区、七臂六格五输出、35 个外折头。全格训练和留出控制原分差 <8.60×10⁻¹⁴，正规方程残差 <1.12×10⁻¹¹。独立复算 160 条有支持与全部 26 条缺窗，最大码差 <7.81×10⁻¹⁶。AD 最大包体 204,047 字节，CPU 单线程 P95 折均 32.17 ms，正反序逐位一致。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(ac_|conditional|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，446 项通过。交接时复验 conditional_release、conditional_verify、conditional_overlap、ac_origin 共 27 项通过。三位指定配置原生子代理两阶段均已完成，无独立 close_agent，列表确认零在途子任务。未启动 Orca worker。首次 70.02% 触发 HANDOFF_NOW 后只做交接。无 dev 数据、终测记录或归档、外部预测与关键点访问，原底座和封存未改。

- **Gen-13 执行记录。** 起于 `d9d6c58`。先做 [AB 轴间差异](arena/next/ab_axes.md) `baa7b69`、[同对](arena/next/ab_pairs.md)和[同折近邻](arena/next/ab_neighbors.md) `36364f1`、[四格交互和旧列抵消](arena/next/ab_margins.md) `974aeac`。单独提交推送并核对 [AC 注册](arena/next/cross_preregister.md) `babc353` 后才提取和训练。用户中断后要求继续所有进度，前次提取无完整清单，重新生成 AC 全部 70 个分片。判据和配对代码 `c452220`、提取和独立复算 `865a723`、[波形核验](arena/next/cross_verify.json) `bade6c6`、求解及核验代码 `5f6dc14`、[得分](arena/next/grouped_cross.json)和[同对回退](arena/next/cross_cases.json) `c52e773`、[敏感性](arena/next/cross_sensitivity.md)、[登记](arena/next/cross_lineage.csv)及[裁决](arena/next/cross_research.md) `98d01bc`。各次提交均已立即推送并核对远端。
- **Gen-13 验收。** 15 个训练分区、八臂六格五输出、40 个外折头，内外留出与训练全格控制原分差 <3.71×10⁻¹⁴，正规方程残差 <1.22×10⁻¹¹。独立复算 160 条有支持及全部 26 条缺窗，最大码差 <3.06×10⁻¹⁶。AC 最大包体 198,751 字节，单线程 CPU P95 折均 45.26 ms，正反序逐位一致。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(ab_|cross|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，372 项通过。交接前再验 cross_release、cross_verify、cross_sensitivity 共 38 项通过。中断前 3 位和续跑 2 位指定配置原生子代理均已结束，运行时无独立 close_agent，列表已确认无在途子任务。未启动 Orca worker。首次 70.09% 触发 HANDOFF_NOW 后只做收尾及交接。没有访问 dev 数据、终测记录或归档、外部预测与关键点，原底座和封存不变。

- **Gen-12 执行记录。** 起于 `fcc92a0`。仅用 fit 做[固定阳性与起始分差](arena/next/aa_matched.md) `804e0d2`、[有效自由度](arena/next/aa_geometry.md)和[实际扰动](arena/next/aa_impact.md) `5a87ada`、[同对及删一](arena/next/aa_endpoints.md) `f83b32c`。单独提交推送并核实 [AB 注册](arena/next/direction_preregister.md) `fe0c222` 后才提取和训练。判据 `20fe9f6`、提取与独立复算代码 `190a2b2`、求解和配对 `33a72a4`、[波形核查](arena/next/direction_verify.json) `9c96084`、[分数](arena/next/grouped_direction.json)和[同对回退](arena/next/direction_cases.json) `de37d3e`、[部署和登记](arena/next/direction_lineage.csv)及[裁决](arena/next/direction_research.md) `4b17f9f`。各次提交均立即推送并核对远端。
- **Gen-12 验收。** 70 分片、15 个训练分区、八臂六格五输出、40 个外折头。全格训练和留出控制原分差 <7.28×10⁻¹³，正规方程残差 <1.27×10⁻¹¹。独立复算 160 条有支持与全部 26 条缺窗，最大码差 <1.67×10⁻¹⁶。AB 最大包体 193,344 字节，单线程 CPU P95 折均 27.97 ms，正反序逐位一致。K 配对表未直接存 shared，登记核查改用 K 的损失减修复复原。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(aa_|direction|subspace|enrichment|occupancy|masked_ridge|metrics)`，280 项通过。交接时增加两表与波形汇总核验，复验 direction_release、direction_verify 共 19 项通过。3 位指定配置原生子代理均已完成，当前运行时没有独立 close_agent，已核对列表零在途子任务。未启动 Orca worker。70.02% 首次触发 HANDOFF_NOW 后只做发布核验与交接。无 dev 数据、终测记录、终测归档、外部预测或关键点访问。原封存及底座未改。

- **Gen-11 执行记录。** 起于 `5ae6305`。仅用分组 fit 做 [V 阴性七格及同对交集](arena/next/v_cells.md) `c2b19f2`、[训练分区岭投影](arena/next/v_projection.md) `603f0bc`、[两端分量支持](arena/next/v_support.md) `ce67665`、[分差和顺序](arena/next/v_margins.md) `7bcf795`。单独推送并核实 [AA 注册](arena/next/subspace_preregister.md) `c234934` 后才计算新子空间和训练。V 报告舍入校验 `7f07a2e`、AA 求解与独立正规方程 `4108236`、判据和配对 `d964516`、[得分](arena/next/grouped_subspace.json)及[同对变化](arena/next/subspace_cases.json) `671b0c7`、[错配差距复算](arena/next/subspace_tie.md) `5ae4af4`、[部署与登记](arena/next/subspace_lineage.csv)及[裁决](arena/next/subspace_research.md) `3eeeb8f`。每次提交均已立即推送并核对远端。
- **Gen-11 验收。** 八臂、15 个训练分区、每分区六格、五输出，40 个外折头。训练和内外留出全格均已核查，控制原分最大绝对误差 <2.80×10⁻¹³，正规方程 <1.24×10⁻¹¹。AA 最大包体 189,568 字节，单线程 CPU 的 P95 折均 32.51 ms，正反序逐位一致。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(p_|v_|occupancy|energy|coherence|fisher|masked_ridge|metrics|enrichment|subspace)` 的测试，365 项通过。交接复验 AA 登记、同对、错配及 V 四项复盘共 61 项通过。3 位指定配置原生子代理均已完成，当前运行时没有独立 close_agent，列表确认零在途子任务，未启动 Orca worker。70.41% 首次触发 HANDOFF_NOW。无 dev 记录、终测记录、归档、外部预测或关键点访问。底座和原封存未改动。

- **Gen-10 执行记录。** 起于 `d492b43`。先做 P 的[分差](arena/next/p_margins.md) `df5c373`、分片核查 `c409b53`、[MI 四格](arena/next/p_cells.md)及[STTC 和 HYP 同对复盘](arena/next/p_secondary.md) `bbb2664`。再查[归一化](arena/next/p_scale.md) `12ab8c8`、[局部相对全段](arena/next/p_contrast.md) `a5a8b2c`、[背景直接复算](arena/next/p_background.md) `1b09609` 和[近邻](arena/next/p_neighbors.md) `5ec02df`。单独推送核对 [V 注册](arena/next/enrichment_preregister.md) `0ecb217` 后才生成新码和训练。判据 `8611d09`、观测、求解及[波形复算](arena/next/enrichment_verify.json) `f668e5d`、配对 `cc0986c`、[登记](arena/next/enrichment_lineage.csv)及[裁决](arena/next/enrichment_research.md) `9c3ab63`、[两块交叉分解](arena/next/enrichment_effects.md) `ca7b4c0`、报告和逐折核验 `3650d76`。每次提交均立即推送，配对提交遇短暂 TLS 失败后正常重试成功，全部已核对远端。
- **Gen-10 验收。** 15 个训练分区、八臂、40 个外折头，Vfull 与 Pwhole 全格最大原分差 <2.45×10⁻¹³，独立复算 160 条有支持及 26 条无支持波形，最大码差 <8.64×10⁻¹³。校准、禁列、训练均分、外折正规方程、正反序、部署和公开表均通过。指定解释器 `python -B -m pytest -q -W error` 加文件名匹配 `^test_next_(p_|occupancy|energy|coherence|fisher|masked_ridge|metrics|enrichment)` 的测试，交接前 **271 项通过**。3 名指定配置原生子代理全部完成，当前运行时无独立 close_agent，已通过列表确认零在途任务。未启动 Orca worker。首次 70.23% 触发 HANDOFF_NOW。未访问 dev 数据、终测记录、归档、外部预测或关键点，原底座和封存不变。

- **Gen-9 执行记录。** 起于 `03cfe18`。先复盘[轴间差异和旧列](arena/next/energy_paths.md) `a966976`、[同对修复](arena/next/energy_overlap.md)和[近分分差](arena/next/energy_margins.md) `5292a08`。再做[分量占用恒等式](arena/next/energy_mass.md) `837f1ec`及[等池近邻](arena/next/energy_neighbors.md) `3c3c770`。单独推送并核实 [P 注册](arena/next/occupancy_preregister.md) `48238d1` 后才提取新码和训练。判据、独立复算、求解、回退、提取及单条推理 `7ff56ae`、`7954084`、`2200afd`。[观测核验](arena/next/occupancy_verify.json) `492fdb4`，配对和裁决 `87a6d40`，[登记](arena/next/occupancy_lineage.csv)、[删一敏感性](arena/next/occupancy_sensitivity.md)和部署 `7c2eab9`，[完整报告](arena/next/occupancy_research.md) `9824231`。每次阶段提交都已立即推送并核对远端。
- **Gen-9 验收。** 15 个训练分区、10 臂、50 个外折头。Pzero 与 K、Pmix 与 Oenergy、Pwide 与 P 的全格原分最大差均 <2.32×10⁻¹³，展开系数折回误差 <4.31×10⁻¹³。训练均分、选参、正规方程、标定、禁列、概率及 CPU 正反序已核查。指定解释器 `python -B -m pytest -q -W error` 运行文件名匹配 `^test_next_(energy|occupancy|coherence|fisher|masked_ridge|metrics)` 的 183 项测试均通过。交接时复验 P 公开登记、敏感性与 energy_paths、energy_mass、energy_neighbors 共 34 项通过。3 名 gpt-6.3-astra xhigh 原生子代理全部完成，运行时无独立 close_agent，已用列表确认零在途任务。未启动 Orca worker。首次 70.04% 触发 HANDOFF_NOW。仅用分组 fit，未访问 dev 数据、终测记录、终测归档、外部预测或关键点，底座与封存无改动。

- **Gen-8 执行记录。** 起于 `916a9d3`。先用 fit 做[奇偶拍重复性](arena/next/fisher_repeat.md) `81e265f`、[一二阶分差](arena/next/fisher_pairs.md)和[等池近邻](arena/next/fisher_neighbors.md) `bc69ddc`。单独推送并核实 [O 注册](arena/next/coherence_preregister.md) `619cb1a` 后才提取新码、训练。七臂提取和求解 `e4817b2`，裁决和删减回退 `ba0d73b`，[独立复算](arena/next/coherence_moments.json) `a1d5313`，[七臂结果](arena/next/coherence_research.md)及[分组登记](arena/next/coherence_lineage.csv) `ff1e4e2`。各阶段均立即推送并核实远端。
- **Gen-8 验收。** 同一套五外层、十内层训练分区，7 臂、35 个外折头。全格 Ozero 与 K 原分最大差 <3.56×10⁻¹⁵，复核选参、正规方程、训练均分、标定、禁列、概率、部署及正反序。所有 `tests/test_next_*.py` 以指定解释器 `python -B -m pytest -q -W error` 运行，544 项通过。交接时复验 `test_next_fisher*.py` 与 `test_next_coherence*.py` 共 70 项通过。3 名 gpt-6.3-astra xhigh 原生子代理均已完成，运行时无独立 close_agent，已用代理列表核实零在途任务。未启动 Orca worker。首次报告 71.16% 触发 HANDOFF_NOW。未访问 dev 数据、终测记录、终测归档、外部预测或关键点，未改底座或封存。

- **Gen-7 执行记录。** 起于 `2148d8c`，先做 [J → K 逐块分差、切点和近邻复盘](arena/next/k_review.md) `c1b1359`。[M 注册](arena/next/morphology_preregister.md) `7f8a1b7`，约束求解 `a78ec53`，裁决与回退代码 `2a5d446`，[结果](arena/next/morphology_research.md) `41fa9cb`。另从 K 做[两侧近分电压对照](arena/next/k_voltage.json) `b8ed3cc`，[N 注册](arena/next/voltage_preregister.md) `d2c18d7`，求解 `8d6a241`，登记复核 `385d047`，[裁决](arena/next/voltage_research.md) `dad2bc3`。各阶段提交立即推送并核对远端，每轮均在自己的注册推送后才训练。
- **Gen-7 验收。** 12 个新方案，60 个外折头。两轮均对五外层、十内层训练集分别求解，复核解、同格原分、零系数、选参、校准与单条 CPU 正反序。使用指定解释器执行 `python -B -m pytest -q -W error` 加全部 `tests/test_next_*.py`，474 项通过，交接时两轮公开结果及近分电压另复验 10 项通过。3 名 gpt-6.3-astra xhigh 原生子代理均已完成，当前运行时无独立 close_agent，已核实无在途任务。未启动 Orca worker。首次监控报告 70.33% 后只做收尾和交接。无 dev 记录、终测记录、终测归档或外部预测访问。仅核对过已公开的 K 验收汇总，未改只读底座和封存。

- **Gen-6 执行记录。** 用户要求继续纯 HL，复盘 MI 与 STTC 取舍，实际验证输出特异的观测约束，先注册推送再训练。起于 `636e22e`。J/K [预注册](arena/next/constraint_preregister.md) `982b6ad`，折外归因与受约束岭头 `a60bc97`，两支过线及 90 个头的复核 `566c21d`，删减和验收代码 `2541c33`，全 fit 重拟合及锁定摘要 `5049ca0`，[唯一一轮限定 dev 验收](arena/next/constraint_research.md) `5581230`。随后仅在 fit 做 L [预注册](arena/next/spatial_preregister.md) `1c71e1b`、实现 `fa2b300`、[配对与裁决](arena/next/spatial_research.md) `95bc85f`。全部逐次推送核对。无终测记录、终测归档或外部预测访问，底座及原封存未改。
- **Gen-6 验收。** 24 个分组方案共 120 个外折头通过选参、概率、原分、正规方程、硬零约束、单条 CPU 正反序和部署核查。完整 K 与 Kpruned 在 dev 前已锁定全 fit 工件，两者均仅验收一次。两套共享配对重抽样各 1,000 次均有效。开发汇总与两支登记独立核对。交接时复验 `python -B -m pytest -q -W error` 加全部 `tests/test_next_*.py`，359 项通过。3 位原生子代理均为指定模型与档位且已完成。运行时无独立 close_agent，已核实无在途任务。未启动 Orca worker。主对话监控首次报告 70.42% 后只做收尾与交接。

- **Gen-5 最新指令与执行。** 用户要求依据第四节继续纯 HL 研究，先注册推送再训练，重点实测 C 之后跨拍邻导传播次序，持续冲击 Tier 3。起于 `8e5b2ed`。三轮依次为 [G](arena/next/order_research.md) 注册 `48c6308`、实现 `cf7f891`、裁决 `c6cdae0`，[H](arena/next/trajectory_research.md) 注册 `e19ccb0`、实现 `4d5ea32`、裁决 `debe7ae`，[I](arena/next/repolarization_research.md) 注册 `3dc9b6a`、实现 `648803f`、裁决 `c1e7e10`。均已逐次推送并核对远端。三轮共 22 个新增版本，110 个外折模型。五个正式候选均未过线。未进入 dev，未触碰终测记录、归档、外部预测、只读底座或封存策略。
- **Gen-5 验收。** 三份公开 CSV 已从汇总独立重建并逐字复核，原分、概率、内层选参、标定和外层正规方程复核通过。交接时再次运行 `python -B -m pytest -q -W error` 加全部 `tests/test_next_*.py`，233 项通过。三位指定模型和档位的原生子代理均完成。本运行时无独立 `close_agent`，已用代理列表核实零在途任务。未启动 Orca worker。主对话监控首次报告 70.30% 时停止新实验，进入 HANDOFF_NOW。

- **Gen-4 最新指令和结果。** 用户要求“继续推进，优先拆解 C 的早期除极时序与空间信息贡献，持续冲击 Tier 3。”在 `5a7c828` 之后，已先推送[八格预注册](arena/next/c_preregister.md) `fb16f41`，再完成[八格拆解、同对保留及部署审计](arena/next/c_research.md) `9021caf`。新增六支和六个等惩罚对照。原 T 的历史 fit 条件留一 / dev 为 **0.93520018 / 0.92706029**，患者分组五折 T 为 **0.93255886**，C 为 **0.93290331**。新增组合无一晋级。未访问 dev、终测记录、终测归档或外部输出。全部 `tests/test_next_*.py` 125 项通过，交接时复验 C 新测试 12 项通过。原生子代理全部完成，当前运行时无独立 close_agent，已核实零在途任务。没有 Orca worker。上下文 70.04% 触发交接。

- **Gen-4 验收。** 本轮 `tests/test_next_*.py` 共 113 项通过（`-W error`）。[离线对照页](arena/next/view.html)在本机 Edge 的五种视口中均可切换 22 个方案。词典与分片重建核对 70/70 逐字节相同。三位原生子代理均已完成，当前运行时未提供独立 `close_agent`，已通过列表确认零在途子任务。未启动 Orca worker，未触发跨代交接。

- **Gen-4 五折裁决。** 起于 `df4ea34`。先提交并推送分组与[预注册](arena/next/preregister.md) `c8d5024`，实现 `bd5dc1d`，第二批条件补充 `50a331e`，嵌套求解与独立历史复核 `92babcd`，首批裁决 `5fbc0a3`，第二批与部署审计 `343e4d0`，外折复核与配对近邻 `4093a30`。17,072 条 fit 波形、14,817 名患者，5 个外层与 10 个内层训练集分别重拟合词典。T 五折 Macro-AUROC 为 **0.93255886**，A / B / E 分别为 0.93271011 / 0.93266496 / 0.92825227，C / D 为 0.93290331 / 0.93260289。22 个方案、110 个外折模型的原分、标定和概率已复核。五个正式候选均未过线，保留 T。无新 dev 结果，未使用测试记录、归档或神经网络输出。见[研究裁决](arena/next/research.md)、[分组验证登记](arena/next/lineage.csv)与[复现说明](arena/next/reproduce.md)。

- **Gen-3 后续研究。** 用户先要求基于 fit/dev 错例制定纯 HL 冲击 Tier 3 的方案，随后要求“继续所有进度”。现需实际开展[下一阶段研究](arena/next/plan.md)。`c75a2f2` 已提交并推送四项错例分析、脚本、19 项测试和五个拟议假设，四份 JSON 已重算复核。交接前复验四个审计模块及公开封存检查共 21 项通过。原生子代理均已结束，当前运行时无独立 `close_agent`，列表仅余主对话。未启动 Orca worker。新方向尚未进入训练。完整 T 的 fit 条件留一 / dev Macro-AUROC 为 **0.93520018 / 0.92706029**，五折重拟合对照尚未测量。

- **Gen-3 验收**。正式结果见[报告](results/reports/phase5.md)、[交互图](results/figures/phase5.html)和[汇总](results/benchmarks/phase5.json)。阶段提交依次为 `60edfa0` 预注册、`c3c744b` 演练、`72c79f8` 封存、`4d40b1d` 领取凭据、`d33a83b` 配对、`dee2b05` 附录和 `34af831` 报告。完整 `python -B -m pytest -q -W error` 为 401 passed。只读统计重算与公开 JSON 完全相同。原生代理均已完成，本运行时未提供独立 `close_agent`，已通过代理列表确认零在途子任务。没有启动 Orca worker。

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
| `seed_v0` | Phase 2 基准 | 0.90042771 | 0.89553763 | 未终测 | 18,200 B | CPU P95 1.167 ms，调阈值 F1 0.70682 |
| `seed_univariate` | 已剪枝对照 | 0.89763052 | 0.89433454 | 未终测 | 15,690 B | CPU P95 1.094 ms，调阈值 F1 0.70679 |
| `F2` | 含离群拍残差 | 0.92067076 | 0.91228596 | 未终测 | 51,865 B | 调阈值 F1 0.74000 |
| `F2_pruned` | F2 内优胜 | 0.92147687 | 0.91292600 | 未终测 | 48,494 B | 调阈值 F1 0.73860 |
| `F3` | 形态规则 | 0.92588772 | 0.91901322 | 未终测 | 41,676 B | 调阈值 F1 0.74991 |
| `F3_pruned` | 删五项电压量 | 0.92582022 | 0.91837623 | 未终测 | 41,488 B | 调阈值 F1 0.75024 |
| `F4` | 分带小波与 SPD | 0.91633559 | 0.90892235 | 未终测 | 52,864 B | 调阈值 F1 0.73168 |
| `F1` | 条件留一，固定 fit 词典 | 0.92668758 | 0.91556895 | 未终测 | 70,300 B | 调阈值 F1 0.74573 |
| `F5` | 嵌套留一 | 0.90319928 | 0.89868675 | 未终测 | 23,062 B | 调阈值 F1 0.71192 |
| `W` | HYP 单项交互 | 0.92588993 | 0.91901979 | 未终测 | 41,905 B | 调阈值 F1 0.74903 |
| `X` | 心拍同步与节律 | 0.93208874 | 0.92463261 | 未终测 | 70,211 B | 调阈值 F1 0.75613 |
| `Y` | 第一轮晋级 | 0.93347191 | 0.92578452 | 未终测 | 93,843 B | 调阈值 F1 0.76058 |
| `Z` | 小波与协方差 | 0.92883588 | 0.91990999 | 未终测 | 76,359 B | 调阈值 F1 0.75232 |
| `Y_pruned` | 去掉二阶 Fisher | 0.93134958 | 0.92485599 | 未终测 | 79,147 B | 调阈值 F1 0.76035 |
| `R` | Y 加 X 同步块 | 0.93523948 | 0.92616149 | 未终测 | 122,387 B | 调阈值 F1 0.75829 |
| `S` | Y 加分带对数协方差 | 0.93295704 | 0.92528300 | 未终测 | 113,952 B | 调阈值 F1 0.76313 |
| `T` | 唯一终测，Full | 0.93520018 | 0.92706029 | **0.92177233** | 115,082 B | 使用 dev 阈值，dev / test F1 为 0.76243 / 0.74779 |
| `U` | 分时相 Fisher | 0.93440943 | 0.92505521 | 未终测 | 124,862 B | 调阈值 F1 0.76048 |
| `T_pruned` | 去偶对称项，Compact | 0.93447728 | 0.92642197 | 未终测 | 104,555 B | 调阈值 F1 0.76182 |
| `S_block` | 归因，新增块惩罚 ×10 | 0.93340729 | 0.92603147 | 未终测 | 113,987 B | 调阈值 F1 0.76066 |
| `U_block` | 归因，与 U 逐位相同 | 0.93440943 | 0.92505521 | 未终测 | 124,862 B | 调阈值 F1 0.76048 |

Y、Y_pruned 和所有第二轮策略的留一均以固定 fit 词典为条件。完整 T 的 dev Macro-AUPRC 0.82297900，Macro-F1 在 0.5 / 各自调阈值为 0.73893991 / 0.76242829。原登记单线程 CPU P95 5.023375 ms。Micro 为 seed_univariate，Compact 为 T_pruned，Full 为 T。三档独立推理，Track A 唯一终测对象为完整 T。

### 3.1 Gen-5 新增 fit 患者分组验证

保持原 T 的历史条件留一 **0.93520018** 和 dev **0.92706029**。下表为外层分组均值，不与历史条件留一或独立终测混记。分组验证只用 17,072 条 fit 记录，14,817 名患者，五外层和十内层各用自己训练子集的词典。无新增 dev 或终测数据。

| 方案 | 五折 Macro-AUROC | 对 T 均差 | 判定 |
| --- | ---: | ---: | --- |
| T | 0.93255886 | 0 | 基准保留 |
| C | 0.93290331 | +0.00034446 | Gen-4 参照 |
| G | 0.93299649 | +0.00043763 | MI 不及移拍，宏增益不足 |
| Hphase | 0.93316600 | +0.00060714 | 机制通过，宏增益不足 |
| Hloop | 0.93329840 | +0.00073954 | 机制通过，宏增益不足 |
| Iwave | 0.93320308 | +0.00064423 | 宏平均低于 Hloop 与 Isort |
| Irel | 0.93341541 | +0.00085656 | MI 两项均退步，宏增益不足 |
| Isort | 0.93353981 | +0.00098095 | 仅为对照，不得事后晋级 |

### 3.2 Gen-6 新增分组研究与限定验收

T 历史条件留一 / dev 为 **0.93520018 / 0.92706029**。下表仅列本轮关键方案。K 等新臂没有另做历史口径的条件留一。表内为五折原分等权均值与同序开发验收，均不能替代独立终测。

| 方案 | fit 分组 Macro-AUROC | 对 T 均差 | Fold 9 Macro-AUROC | 状态 |
| --- | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0 | 0.92706029 | 原基准保留 |
| J | 0.93361503 | +0.00105617 | 未进入 | 通过，五折平均低于 K |
| K | 0.93431347 | +0.00175461 | **0.92775715** | fit 胜者，未达强开发证据 |
| Kpruned | 0.93419612 | +0.00163726 | 0.92770745 | 删除 qr 的预定对照 |
| Kall | 0.93457703 | +0.00201817 | 未进入 | 全开归因对照，不得改选 |
| Lwave / Lprod | 0.93430164 / 0.93430822 | +0.00174278 / +0.00174936 | 未进入 | 仅在 fit 归因 |
| Lboth / Lfar | 0.93427896 / 0.93419610 | +0.00172011 / +0.00163724 | 未进入 | 两项机制条件通过，仍低于 K |

K 相对 T 的 dev 增益 **+0.00069686**，记录配对 95% 区间 [−0.00108561, +0.00241109]，患者整组配对 [−0.00114875, +0.00250675]。K 的 dev Macro-AUPRC 为 0.82115232，0.5 / 调阈 Macro-F1 为 0.74198210 / 0.76377003。开发登记见 [CSV](arena/next/constraint_dev_lineage.csv)及[汇总](arena/next/constraint_dev.json)。T 与 K 的 fit 和 dev 差值必须按各自口径配对。

### 3.3 Gen-7 新增 fit 分组研究

T 历史条件留一和 dev 保持 **0.93520018 / 0.92706029**，K 历史单次 dev **0.92775715**。M、N 均无新增条件留一或 dev。下列分数来自 17,072 条 fit、14,817 名患者的同一套分组外折。各外折原分 AUROC 等权平均，不能作为独立 Tier 3 证明。

| 策略 | 五折 Macro-AUROC | 较 K | 判决 |
| --- | ---: | ---: | --- |
| T | 0.93255886 | −0.00175461 | 原策略保留 |
| K | 0.93431347 | 0 | 既有 fit 胜者 |
| M | 0.93429442 | −0.00001905 | 五折均低于 K，未过 |
| Mdrop / Mpruned | 0.93432740 / 0.93406924 | +0.00001393 / −0.00024423 | 直接删列仅两折上升，全部共享受损。均不得改选 |
| N | 0.93431522 | +0.00000175 | 三折上升，未胜过等宽机制对照 |
| Nsort / Nshift | 0.93431593 / 0.93432287 | +0.00000246 / +0.00000940 | 仅归因，不得改选 |

### 3.4 Gen-8 新增 fit 分组研究

原 T 的历史条件留一 / dev 保持 **0.93520018 / 0.92706029**，K 的历史限定 dev 为 **0.92775715**。O 各臂无新增条件留一、开发验证或终测。下表只计 17,072 条 fit、14,817 名患者的五个外折内原分 AUROC 等权均值，和独立 Tier 3 证据分开记账。

| 方案 | Macro-AUROC | MI AUROC | 仅 MI 逆序率 | 结论 |
| --- | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0.93928928 | 10.49549% | 原基准保留 |
| K / Ozero | 0.93431347 | 0.94119232 | 10.20462% | 既有 fit 胜者 |
| O | 0.93468705 | 0.94147003 | 10.15486% | 较 K +0.00037358，五折均提高，未胜 Oshift 和 Oenergy 的两项 MI 排序 |
| Oskip / Oshift | 0.93459499 / 0.93460068 | 0.94144282 / 0.94151073 | 10.15941% / 10.13795% | 隔拍、错相位，仅作归因 |
| Ocommon / Odiff | 0.93465870 / 0.93438209 | 0.94148414 / 0.94115279 | 10.14900% / 10.19498% | 仅重复、仅偏离，删减不改选 |
| Oenergy | 0.93458123 | 0.94148640 | 10.14084% | 仅边际能量，不得改选 |

### 3.5 Gen-9 仅用 fit 的 P 分组研究

历史口径保持不变。T 条件留一 / dev 为 **0.93520018 / 0.92706029**，K 限定 dev **0.92775715**。P 系列无新增条件留一或 dev。下表只计五个外折内原分 AUROC 的等权均值，无法确认独立 Tier 3。

| 方案 | Macro-AUROC | 仅 MI 逆序率 | 伴 MI 的 STTC 逆序率 | 判定 |
| --- | ---: | ---: | ---: | --- |
| T | 0.93255886 | 10.49549% | 14.83751% | 既有封存不变 |
| K、Pzero | 0.93431347 | 10.20462% | 14.50369% | 前一 fit 胜者 |
| P | **0.93463056** | 10.16858% | 14.46784% | 全部判据通过，较 T +0.00207170，较 K +0.00031709，AUPRC 0.84138391 |
| Pwhole / Pshift | 0.93462781 / 0.93457160 | 10.16126% / 10.14982% | 14.45905% / 14.45079% | 全段与错位对照，两组均略优于 P，不得改选 |
| Pmix / Pwide | 0.93458123 / 0.93463056 | 10.14084% / 10.16858% | 14.47110% / 14.46784% | 分别复现 Oenergy 和 P |
| Pmass / Pscatter | 0.93450276 / 0.93450521 | 10.20765% / 10.14657% | 14.47523% / 14.49812% | 只留 Q 或 S，已做删减回退 |
| PfullS / Pecho | 0.93445701 / 0.93445487 | 10.16909% / 10.17017% | 14.47703% / 14.47943% | 仅全段 S 或重复旧 Fisher 二阶 |

### 3.6 Gen-10 仅用 fit 的 V 分组研究

历史口径不变，原 T 条件留一 / dev 为 **0.93520018 / 0.92706029**，K 历史限定 dev 为 **0.92775715**。P、V 没有另做条件留一或开发验收。下列为同一 17,072 条 fit 记录、14,817 名患者的外折内原分 AUROC 等权均值，不能作为独立 Tier 3 证据。

| 方案 | Macro-AUROC | MI AUROC | 仅 MI 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0.93928928 | 10.49549% | 原有封存不变 |
| K | 0.93431347 | 0.94119232 | 10.20462% | 既有参照 |
| P | 0.93463056 | 0.94115512 | 10.16858% | 仍为 fit 胜者 |
| V | 0.93476674 | 0.94104012 | 10.29338% | 较 P +0.00013619，3 折上升，MI 和机制未过 |
| Vraw / Vcat | 0.93492908 / 0.93490347 | 0.94119529 / 0.94115674 | 10.17299% / 10.17615% | 仅归因，禁止改选 |
| Vfull | 0.93462781 | 0.94133765 | 10.16126% | 删两块，复现 Pwhole |
| VnoR / VnoD | 0.93475023 / 0.93467882 | 0.94120161 / 0.94123882 | 10.22882% / 10.22650% | 删富集、删条件差，均不得改选 |

### 3.7 Gen-11 仅用 fit 的 AA 分组研究

T 历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 历史限定 dev **0.92775715**。P、V、AA 均无新增条件留一或开发验收。表内是 17,072 条记录、14,817 名患者，五个外折内原分 AUROC 等权均值，不能当作独立 Tier 3 成绩。

| 方案 | Macro-AUROC | MI AUROC | 仅 MI 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0.93928928 | 10.49549% | 原封存不变 |
| K | 0.93431347 | 0.94119232 | 10.20462% | 历史参照 |
| P | 0.93463056 | 0.94115512 | 10.16858% | 仍为 fit 胜者 |
| AA | **0.93497999** | 0.94144984 | 10.15189% | 对 P 五折均提高，未胜 AAperm |
| AAlow / AAperm | 0.93494358 / 0.93498005 | 0.94126779 / 0.94145015 | 10.17212% / 10.15152% | 等宽低共享、错配，不得改选 |
| AAmi0 / AAhalf | 0.93495755 / 0.93497753 | 0.94133765 / 0.94143755 | 10.16126% / 10.15293% | 只关 MI、减半，不得改选 |
| AAopen / AAoff | 0.93492908 / 0.93462781 | 0.94119529 / 0.94133765 | 10.17299% / 10.16126% | 全开复现 Vraw、全关复现 Vfull |
| AAall | 0.93472216 | 0.94144984 | 10.15189% | 统一限制五输出，低于 AA |

### 3.8 Gen-12 仅用 fit 的 AB 分组研究

历史条件留一和 dev 口径保持不变。T 为 **0.93520018 / 0.92706029**，K 历史单次限定 dev 为 **0.92775715**。P、V、AA、AB 没有新增条件留一或开发验收。以下均为 17,072 条 fit 记录、14,817 名患者的外折内原分 AUROC 五折等权均值，不构成独立 Tier 3 证据。

| 方案 | Macro-AUROC | MI AUROC | 仅 MI 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0.93928928 | 10.49549% | 封存不变 |
| K | 0.93431347 | 0.94119232 | 10.20462% | 历史参照 |
| P | 0.93463056 | 0.94115512 | 10.16858% | 保持 fit 胜者 |
| AB | **0.93496110** | 0.94135538 | 10.09348% | 高于 P 五折，未过单标 NORM、绝对差和均值对照 |
| ABalt / ABabs | 0.93486762 / 0.93497323 | 0.94088798 / 0.94141603 | 10.16123% / 10.14071% | 打乱方向、取绝对差，不改选 |
| ABmean / ABpool | 0.93495209 / 0.93498389 | 0.94131037 / 0.94146936 | 10.09920% / 10.06688% | 删一致性、同格均值，不改选 |
| ABq / ABs | 0.93494333 / 0.93498058 | 0.94126656 / 0.94145280 | 10.16172% / 10.07926% | 只留占用、只留散布，不改选 |
| ABoff | 0.93495755 | 0.94133765 | 10.16126% | 整块删除，复现 AAmi0 |

### 3.9 Gen-13 仅用 fit 的 AC 分组研究

T 的历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 的历史单次限定 dev **0.92775715**。AC 无新增条件留一、dev 或独立终测。下表为同一 17,072 条 fit 记录、14,817 名患者的折内原分等权五折均值。仅 MI 阴性不带 NORM，单标 NORM 一列使用所有 MI 阳性。

| 方案 | Macro-AUROC | MI AUROC | 仅 MI 逆序率 | 单标 NORM 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0.93928928 | 10.49549% | 3.43787% | 原封存不变 |
| K | 0.93431347 | 0.94119232 | 10.20462% | 3.32501% | 历史参照 |
| P | 0.93463056 | 0.94115512 | 10.16858% | 3.35742% | 上一 fit 胜者 |
| **AC** | **0.93517527** | **0.94242628** | **9.85824%** | **3.31676%** | 新 fit 胜者，Macro-AUPRC 0.84274640 |
| ACshift | 0.93492211 | 0.94116048 | 10.08045% | 3.38556% | 错位，仅归因 |
| ACabs / ACrms | 0.93498815 / 0.93499434 | 0.94149064 / 0.94152160 | 10.06492% / 10.06016% | 3.35494% / 3.35196% | 去符号、仅能量 |
| ACraw | 0.93516137 | 0.94235676 | 9.86268% | 3.32211% | 恢复轴均值，不改选 |
| ACdiag / ACcross | 0.93500157 / 0.93514649 | 0.94155776 / 0.94228234 | 10.06594% / 9.91272% | 3.34258% / 3.31324% | 只留对角、只留交叉 |
| ACoff | 0.93495755 | 0.94133765 | 10.16126% | 3.33523% | 全删复现 ABoff |

### 3.10 Gen-14 仅用 fit 的 AD 分组研究

原 T 的历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 的历史限定 dev 为 **0.92775715**。AC、AD 没有新增条件留一或 dev。以下为 17,072 条分组 fit 记录、14,817 名患者的折内原分五折等权均值。单标 NORM 用所有 MI 阳性。只作 fit 探索，不能据此确认独立 Tier 3。

| 方案 | Macro-AUROC | MI AUROC | 仅 MI 逆序率 | 单标 NORM 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| T | 0.93255886 | 0.93928928 | 10.49549% | 3.43787% | 原封存不变 |
| K | 0.93431347 | 0.94119232 | 10.20462% | 3.32501% | 历史参照 |
| P | 0.93463056 | 0.94115512 | 10.16858% | 3.35742% | 历史参照 |
| **AC、ADdup** | **0.93517527** | **0.94242628** | **9.85824%** | **3.31676%** | AC 保持 fit 胜者，重复列等惩罚复现 |
| AD | 0.93520296 | 0.94256469 | 9.85927% | 3.29333% | 宏增益不足，仅 MI 回退，AUPRC 0.84269304 |
| ADshift | 0.93513470 | 0.94222338 | 9.89452% | 3.32974% | 破坏中心残差同格对应 |
| ADmean / ADcov | 0.93510764 / 0.93511488 | 0.94208812 / 0.94212429 | 9.93811% / 9.96770% | 3.32020% / 3.31228% | 删 W / 删 L |
| ADnoD / ADoff | 0.93517820 / 0.93495755 | 0.94244091 / 0.94133765 | 9.92614% / 10.16126% | 3.28670% / 3.33523% | 删对角 / 全删。对照禁止改选 |

### 3.11 Gen-15 仅用 fit 的 AE 分组研究

T 的历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 的历史限定 dev **0.92775715**。AC、AD、AE 没有新增条件留一或 dev。表为 17,072 条 fit 记录、14,817 名患者的五个外折内原分等权均值，不能当作独立 Tier 3 成绩。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| **AC、AEoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | 保留 AC 为 fit 胜者 |
| AE | 0.93520728 | 0.93106406 | 0.91752490 | 14.38993% | 宏增益不足，未胜排序，AUPRC 0.84292827 |
| AEamp | 0.93517294 | 0.93093954 | 0.91747771 | 14.44099% | 主峰去符号 |
| AEsort | 0.93521240 | 0.93108973 | 0.91752481 | 14.38942% | 逐导联排序，禁止改选 |
| AEpool | 0.93519883 | 0.93103703 | 0.91750966 | 14.39034% | 先汇总 |
| AEsym / AEskew | 0.93519703 / 0.93519098 | 0.93106131 / 0.93094091 | 0.91747639 / 0.91756654 | 14.40684% / 14.43402% | 只留和、只留差 |

### 3.12 Gen-16 仅用 fit 的 AF 分组研究

原 T 的历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 的历史限定 dev **0.92775715**。AC、AD、AE、AF 无新增条件留一或 dev。表中为 17,072 条 fit 波形、14,817 名患者的五个外折内原分等权均值。分组 fit 已反复用于探索，无法确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| **AC、AFoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | AC 仍为 fit 胜者 |
| AF | 0.93520473 | 0.93114664 | 0.91742956 | 14.36567% | 增益不足，HYP 与 QRS 排序对照未过，AUPRC 0.84288723 |
| AFturn | 0.93517640 | 0.93093535 | 0.91749920 | 14.43564% | 复极导联错向 |
| AFqrank | 0.93522161 | 0.93114254 | 0.91751804 | 14.39296% | 整个 QRS 向量按长度排序，禁止改选 |
| AFrrank | 0.93516746 | 0.93107513 | 0.91731475 | 14.38891% | 整个复极向量按长度排序 |
| AFdot / AFwedge | 0.93521564 / 0.93517460 | 0.93113469 / 0.93094131 | 0.91749606 / 0.91748423 | 14.38461% / 14.43610% | 仅内积、仅面积，不得改选 |

### 3.13 Gen-17 仅用 fit 的 AG 分组研究

T 历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 历史限定 dev **0.92775715**。AC 至 AG 没有新增条件留一或 dev。下表按 17,072 条 fit 记录、14,817 名患者的五个外折内原分等权平均。反复用于探索的分组 fit 不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| **AC、AGoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | 保留 AC 为 fit 胜者 |
| AG | 0.93527213 | 0.93101355 | 0.91789967 | 14.41617% | 宏增益差约 0.00000314，AUPRC 0.84295748 |
| AGturn | 0.93512411 | 0.93088379 | 0.91728932 | 14.50294% | 参照段导联错向 |
| AGiso | 0.93518308 | 0.93094231 | 0.91752562 | 14.43412% | 保留逐拍每块能量，去掉方向选择 |
| AGrank | 0.93519285 | 0.93095353 | 0.91756327 | 14.41003% | 按被测段向量长度排序，不改选 |
| AGq / AGr | 0.93521506 / 0.93524896 | 0.93096472 / 0.93100264 | 0.91766312 / 0.91779471 | 14.44341% / 14.42500% | 只留 Q / R，禁止改选 |

### 3.14 Gen-18 仅用 fit 的 AH 分组研究

原 T 历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 历史限定 dev **0.92775715**。AC 至 AH 无新增条件留一或 dev。下列是同一 17,072 条 fit、14,817 名患者的五个外折内原分等权均值，不能据此确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| **AC、AHoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | 保持 AC 为 fit 胜者 |
| AH | 0.93528074 | 0.93103542 | 0.91792085 | 14.40770% | AUPRC 0.84297954，较 AC +0.00010547，未胜反向 |
| AHrev | 0.93528337 | 0.93101619 | 0.91795321 | 14.42375% | 仅转置参照段滞后矩，不得改选 |
| AHjump | 0.93521434 | 0.93101317 | 0.91761109 | 14.41515% | 固定首末破坏邻接 |
| AHsame | 0.93527213 | 0.93101355 | 0.91789967 | 14.41617% | 同相重解复现 AG |
| AHq / AHr | 0.93520849 / 0.93525258 | 0.93099210 / 0.93098146 | 0.91760292 / 0.91783400 | 14.42970% / 14.43662% | 各留一块，禁止改选 |

### 3.15 Gen-19 仅用 fit 的 AI 分组研究

T 的历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 的历史限定 dev 为 **0.92775715**。AC 至 AI 均无新增条件留一或 dev。下表仅为同一 17,072 条 fit、14,817 名患者的五个外折内原分等权均值，不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| **AC、AIoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | 保留 AC 为 fit 胜者 |
| AI | 0.93527914 | 0.93101398 | 0.91793426 | 14.41880% | AUPRC 0.84296343，未胜删横向及同相困难组 |
| AIshift | 0.93527908 | 0.93101492 | 0.91793303 | 14.41767% | 只移动内部相位的参照轴 |
| AIsym | 0.93528026 | 0.93101573 | 0.91793814 | 14.41808% | 去掉横向两步乘积，禁止改选 |
| AIsame | 0.93527213 | 0.93101355 | 0.91789967 | 14.41617% | 同相重解复现 AG |
| AIq / AIr | 0.93521666 / 0.93524955 | 0.93097299 / 0.93099830 | 0.91766285 / 0.91780199 | 14.43977% / 14.42600% | 各留一块，不得改选 |

### 3.16 Gen-20 仅用 fit 的 AJ 分组研究

原 T 历史条件留一 / dev 保持 **0.93520018 / 0.92706029**，K 的历史限定 dev 为 **0.92775715**。AC 至 AJ 没有新增条件留一或 dev。下表只计 17,072 条 fit 记录、14,817 名患者的五个外折内原分 AUROC 等权均值，反复用于探索，不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| **AC、AJoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | 保留 AC 为 fit 胜者 |
| AJ | 0.93523141 | 0.93092512 | 0.91778448 | 14.42151% | AUPRC 0.84294301，宏增益、整体 STTC 及对照未过 |
| AJturn | 0.93524972 | 0.93094417 | 0.91785696 | 14.42068% | 错向且有能量损失，禁止改选 |
| AJflat | 0.93523115 | 0.93090895 | 0.91779939 | 14.42243% | 删按轴起伏权重，仍匹配真实持续向量长度 |
| AJsame | 0.93527213 | 0.93101355 | 0.91789967 | 14.41617% | 同相重解复现 AG，禁止改选 |
| AJq / AJr | 0.93519838 / 0.93522708 | 0.93094192 / 0.93094572 | 0.91760256 / 0.91774225 | 14.43716% / 14.43076% | 各留一块，不得改选 |

### 3.17 Gen-21 仅用 fit 的 AK 分组研究

T 的历史条件留一 / dev 为 **0.93520018 / 0.92706029**，K 历史限定 dev 为 **0.92775715**。AC 至 AK 均无新增条件留一或 dev。以下是同一 17,072 条分组 fit 记录、14,817 名患者的五个外折内原分 AUROC 等权均值。反复用于探索，不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **AC、AKoff** | **0.93517527** | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | AC 保持 fit 胜者 |
| AK | 0.93527071 | 0.93099779 | 0.91790830 | 14.42333% | 11.85355% | AUPRC 0.84296108，新增保护通过，宏增益和机制未过 |
| AKshift | 0.93527220 | 0.93101269 | 0.91790086 | 14.41690% | 11.85836% | 限整拍长度后错拍，禁止改选 |
| AKdiag | 0.93527194 | 0.93101008 | 0.91790216 | 14.41807% | 11.85864% | 仅散布对角 |
| AKsame | 0.93527213 | 0.93101355 | 0.91789967 | 14.41617% | 11.85896% | 原同相，重解复现 AG |
| AKq / AKr | 0.93520703 / 0.93525344 | 0.93095303 / 0.93100079 | 0.91763470 / 0.91781895 | 14.45354% / 14.42122% | 11.86771% / 11.86675% | 各留一块，不得改选 |

### 3.18 Gen-22 仅用 fit 的 AL 分组研究

原 T 的历史条件留一 / dev 为 **0.93520018 / 0.92706029**，K 历史限定 dev 为 **0.92775715**。AC 至 AL 均无新增条件留一或 dev。以下数据只来自同一 17,072 条分组 fit 记录、14,817 名患者。先算折内原分 AUROC，再将五折等权平均。探索已多轮使用这些记录，不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、ALoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 前任 fit 胜者，全删复现 |
| **AL** | **0.93527971** | **0.93103904** | **0.91791207** | **14.41555%** | **11.86212%** | 新 fit 胜者，AUPRC 0.84299184 |
| ALshift | 0.93526532 | 0.93097535 | 0.91790381 | 14.42355% | 11.85924% | 保留位移分布，错拍给出改变方向 |
| ALflip | 0.93526269 | 0.93098292 | 0.91788309 | 14.42900% | 11.85556% | 反向等幅，禁止改选 |
| ALsame | 0.93527213 | 0.93101355 | 0.91789967 | 14.41617% | 11.85896% | 同相重解复现 AG |
| ALq / ALr | 0.93521480 / 0.93525336 | 0.93098670 / 0.93100580 | 0.91763988 / 0.91781358 | 14.44136% / 14.42369% | 11.87069% / 11.87512% | 各留一块，不得改选 |

### 3.19 Gen-23 仅用 fit 的 AM 分组研究

原 T 历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 历史限定 dev 为 **0.92775715**。AC 至 AM 无新增条件留一或 dev。以下只用同一 17,072 条分组 fit 记录、14,817 名患者的折内原分 AUROC 五折等权均值。反复用于探索，不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、AMoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 全删复现 |
| **AL、AMbase** | **0.93527971** | 0.93103904 | 0.91791207 | 14.41555% | 11.86212% | 保留 AL，删两块复现 |
| AM | 0.93521088 | 0.93097178 | 0.91763519 | 14.46662% | 11.90886% | AUPRC 0.84288865，宏增益、困难组和机制未过 |
| AMturn | 0.93524768 | 0.93098170 | 0.91780926 | 14.46613% | 11.88517% | 时间权重错开六导联 |
| AMabs | 0.93534534 | 0.93113330 | 0.91814597 | 14.39744% | 11.79429% | 去时间符号，禁止改选 |
| AMq / AMr | 0.93518693 / 0.93529715 | 0.93096236 / 0.93105588 | 0.91752483 / 0.91798245 | 14.43818% / 14.44603% | 11.91457% / 11.86725% | AL 各加一块，禁止改选 |

### 3.20 Gen-24 仅用 fit 的 AN 分组研究

原 T 的历史条件留一 / dev 保持 **0.93520018 / 0.92706029**，K 历史限定 dev **0.92775715**。AC 至 AN 没有新增条件留一或 dev。均为 17,072 条分组 fit 记录、14,817 名患者的折内原分 AUROC 五折等权平均。这些记录已反复用于探索，不能确认独立 Tier 3。

| 方案 | Macro-AUROC | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、ANoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 全删复现 |
| **AL、ANbase** | **0.93527971** | 0.93103904 | 0.91791207 | 14.41555% | 11.86212% | 保留 AL，删两块复现 |
| AN | 0.93525895 | 0.93106871 | 0.91777858 | 14.41030% | 11.89018% | AUPRC 0.84300150，宏增益、HYP 保护、错导对照未过 |
| ANturn | 0.93526867 | 0.93105632 | 0.91783957 | 14.42571% | 11.86945% | 图的两轴同时错开六导联 |
| ANflat | 0.93523986 | 0.93105799 | 0.91769388 | 14.41440% | 11.90159% | 能量与重心不变，质量移至首末间隔 |
| ANq / ANr | 0.93528735 / 0.93525570 | 0.93105289 / 0.93105658 | 0.91793641 / 0.91777450 | 14.41717% / 14.40783% | 11.85753% / 11.89364% | AL 各加一块，全部禁止改选 |

### 3.21 Gen-25 仅用 fit 的 AO 分组研究

原 T 历史条件留一 / dev 保持 **0.93520018 / 0.92706029**，K 历史单次限定 dev **0.92775715**。AC 至 AO 没有新增条件留一或 dev。下表只计 17,072 条分组 fit 记录、14,817 名患者的原分折内 AUROC 五折等权平均。同一批记录已反复用于探索，不能确认独立 Tier 3。

| 方案 | 宏平均 | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、AOoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 全删复现 |
| **AL、AObase** | **0.93527971** | **0.93103904** | **0.91791207** | **14.41555%** | **11.86212%** | 保留 AL，删两块复现 |
| AO | 0.93533363 | 0.93126586 | 0.91795487 | 14.33379% | 11.86022% | AUPRC 0.84309163，较 AL 宏增益和两项机制未过 |
| AOshift | 0.93535732 | 0.93125281 | 0.91808636 | 14.32984% | 11.85249% | 下一拍作为预测输入，禁止改选 |
| AOsort | 0.93533971 | 0.93126640 | 0.91798470 | 14.34504% | 11.84902% | 各胸导中位残差按值排序，禁止改选 |
| AOq / AOr | 0.93530030 / 0.93531955 | 0.93101001 / 0.93129540 | 0.91804406 / 0.91785489 | 14.42456% / 14.32493% | 11.83650% / 11.88032% | 在 AL 上只加 Q 或只加 R，禁止改选 |

### 3.22 Gen-26 仅用 fit 的 AP 分组研究

原 T 历史条件留一 / dev 保持 **0.93520018 / 0.92706029**，K 的历史单次限定 dev 为 **0.92775715**。AC 至 AP 均无新增条件留一或 dev。只用 17,072 条分组 fit 记录、14,817 名患者，各外折原分 AUROC 五折等权平均。同一批数据反复用于探索，不能证明独立 Tier 3。

| 方案 | 宏平均 | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、APoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 全删复现 |
| **AL、APbase** | **0.93527971** | **0.93103904** | **0.91791207** | **14.41555%** | **11.86212%** | 保留 AL，删两段重解复现 |
| AP | 0.93536509 | 0.93136227 | 0.91801572 | 14.32913% | 11.84913% | AUPRC 0.84315695，对 AL 宏增益、两项机制未过 |
| APabs | 0.93536841 | 0.93137301 | 0.91802159 | 14.33654% | 11.84741% | 只用幅度，保留 D 的长度，禁止改选 |
| APsort | 0.93537523 | 0.93140891 | 0.91801978 | 14.33159% | 11.84273% | D 的时间行逐胸导排序，禁止改选 |
| APq / APr | 0.93528185 / 0.93536675 | 0.93102376 / 0.93138557 | 0.91793804 / 0.91800075 | 14.42543% / 14.32043% | 11.85346% / 11.85672% | 在 AL 上只加 Q 或 R，不得改选 |

### 3.23 Gen-27 仅用 fit 的 AQ 分组研究

原 T 历史条件留一 / dev 保持 **0.93520018 / 0.92706029**，K 历史限定单次 dev 为 **0.92775715**。AC 至 AQ 均没有新增条件留一或 dev。仅用同一 17,072 条分组 fit 记录、14,817 名患者，折内原分 AUROC 五折等权平均。反复使用的 fit 数据不能确认独立 Tier 3。

| 方案 | 宏平均 | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、AQoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 全删复现 |
| **AL、AQbase** | **0.93527971** | **0.93103904** | **0.91791207** | **14.41555%** | **11.86212%** | 保留 AL，去掉两段重解复现 |
| AQ | 0.93533528 | 0.93126388 | 0.91796510 | 14.36219% | 11.85185% | AUPRC 0.84302704，对 AL 宏增益和整段对照未过 |
| AQflat | 0.93533709 | 0.93127795 | 0.91796005 | 14.35524% | 11.85434% | 用整段净比例代替每步比例，禁止改选 |
| AQshift | 0.93530232 | 0.93123766 | 0.91782650 | 14.35195% | 11.87424% | 同步错移半段，禁止改选 |
| AQq / AQr | 0.93527858 / 0.93533224 | 0.93101742 / 0.93127371 | 0.91792804 / 0.91794007 | 14.41800% / 14.35763% | 11.85391% / 11.86030% | 只加 Q 或 R，禁止改选 |

### 3.24 Gen-28 仅用 fit 的 AR 分组研究

原 T 的历史条件留一 / dev 仍为 **0.93520018 / 0.92706029**，K 的历史单次限定 dev 为 **0.92775715**。AC 至 AR 均无新增条件留一或 dev。仅用 17,072 条分组 fit、14,817 名患者，各外折原分 AUROC 等权五折平均。已反复探索，不能确认独立 Tier 3。

| 方案 | 宏平均 | STTC AUROC | HYP AUROC | 伴 MI 的 STTC 逆序率 | 无 STTC 的 HYP 逆序率 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AC、ARoff | 0.93517527 | 0.93093088 | 0.91749806 | 14.45723% | 11.88085% | 全删复现 |
| **AL、ARbase** | **0.93527971** | **0.93103904** | **0.91791207** | **14.41555%** | **11.86212%** | 保留 AL，删两段复现 |
| AR | 0.93535120 | 0.93130953 | 0.91799905 | 14.34706% | 11.86629% | AUPRC 0.84312098，对 AL 宏增益、HYP 子组和同半对照未过 |
| ARwithin | 0.93535648 | 0.93130238 | 0.91803260 | 14.33918% | 11.85600% | 同一半其余五胸导，禁止改选 |
| ARshift | 0.93534546 | 0.93135406 | 0.91792580 | 14.33329% | 11.87585% | 另一半错相，禁止改选 |
| ARq / ARr | 0.93529180 / 0.93533776 | 0.93102382 / 0.93133011 | 0.91798774 / 0.91791128 | 14.42572% / 14.33540% | 11.85226% / 11.88275% | 各只加一段，禁止改选 |

## 4. Gen-29 立即执行队列

1. 依次完整分段读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实独立交接父提交、Git 远端、监控脚本、封存清单 SHA 与领取凭据。继续用户要求的纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V 和 AA 至 AR 禁入 dev。K 的 Fold 9 已结束，不重跑、不恢复、不动检查点、不依其结果调参。禁止重开重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测和关键点。核对[分组](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AL](arena/next/warp_preregister.md)、[AQ 裁决](arena/next/passage_research.md)、上列五项 AQ 审计和 [AR 注册](arena/next/replicate_preregister.md)及[裁决](arena/next/replicate_research.md)。按模块查 K、V、I 约束。预留实验上下文。
2. **复盘无 STTC 的 HYP 在伴 CD 时的损失。** 对 AL，不伴 CD 两组净 +307，伴 CD 两组 −409。无 MI 伴 CD 的 235 条为 −156，兼有 MI 和 CD 的 100 条为 −253。分别按两端至少五拍和至少十拍复核，和另两组比较。前者双支持 −231、删 R 后 +93，其余三组合计 +19、删 R 后 +315。分第 0、3、4 折及 100 条第 1 折。按 AL、AO、AP、AQ、AR、同半、错移、实测删减联合追踪，查 AR 对 AQ 和 AP 共同丢掉的 643 对 AO 修复究竟挽回多少，多少新错是这几轮都未翻的。交叉 AC、同相、单标 NORM 和 AJ 固定极低池。固定同折同阳性同标签阴性和起始分差匹配共同对错，保留折内分母、同分半错与两端极值，不把配对视为独立样本。核对严格 0.5 的原分与切点，43 和 11 队列 AR 与 AQ 命中数相同，查是否同一批及排序代价。
3. **分开原预测、去掉的增益和时间、跨半重建与旧列重解。** 对 AL，伴 MI 的 STTC 净 +479，两对照都同翻 +454，仅 AR 翻 +4。无 STTC 的 HYP 净 −102，仅 AR 翻 −70，只有错移同翻 −93。删 Q 两组 +84、−379，删 R −551、+344。分 Q/R、时间行与末行，查固定两头换输入、只换分母、扣列与实际重解，拆 T、F、Z、AL、H、r、qr 抵消。不跨词典对齐分量号。AR 三臂共用原 P，W 造成的分母变化也会改 U。错移 W 能量不到主臂一半，不能视为纯位置。核查跨半对同半的 Gram、收缩、预测方向和噪声，分 5–8 拍两半都不配准、9 拍仅一半配准、至少 10 拍两半都配准。检查奇偶与前后半、极端拍和触界。多项差异可并存，勿将固定头扣列当作实际删减。
4. **下一结构未注册。** AO 至 AR 都对每段取差分，且共用压缩的预测中位 P。若同对差异主要由 U、分母或旧列重解驱动，先回到近分共同错误，检查差分丢失的整段电压与原 Irel、AL、F3 已有的基线和水平信息。可优先核对同拍相邻段交界处的连续电压、等电参考是否稳定、分段之外的变化与传导宽度，分开基线漂移、截止点裁剪和真实重复结构。若证据更支持跨半丢失的其他变化，按实测另选方向。查 F3、F4、S、G、H、I、AF 至 AR 的边界。不能只换窗口、分半方式、尺度、列数、正则、删块或开放输出。禁止改选 ARwithin、ARshift、ARq、ARr、AQflat、AQshift、AQr、APabs、APsort、APr、AOshift、AOsort、ANq、ANturn、AMabs 等任何对照。禁止拼旧预测或按真实标签门控。
5. **独立注册提交、推送并核实远端后才提取和训练。** 五外层十内层按各自训练子集词典和统计重解。T、K、P、AC、AL 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，整体 MI、STTC 和两个困难组均改善。对 AC、AL 分别宏均差 ≥+0.00010、至少三折提高，整体 MI 不低于各参照且高于 K、P，仅 MI 和单标 NORM 逆序率不升，整体和伴 MI 的 STTC 严格改善，整体 HYP 不降、无 STTC 的 HYP 逆序率不升。另锁定可证伪机制判据。单条原始波形、一个五输出矩阵。成败均查同对、删减重解、回退、两端支持、数值和部署。仅记 fit 探索，不得宣称独立 Tier 3。阶段提交立即推送核实远端，按 70%–80% 协议交接。
6. 旧工件只读 `results/cache/next_hl/` 分组 fit。入口 `replicate.locked()`、`replicate_fit._inputs()`，仿 `replicate_fit._partition` 构造 stamp 再调 `_load`，无须重训。参考 scripts/next_hl/aq_pairs.py、aq_threshold.py、aq_margins.py、aq_wave.py、aq_residual.py。列序 T 1895、F 408、Z 408、AC 960、AR 各臂 672/336/528/480/0、Irel 639。完整 AR 先 AL 336，再 Q 192、R 144。每行前六 U 后六 D，末行为各自压缩前的列均方根再压缩。Z 禁 MI、AC 仅 MI、AL、AR 及 Irel 后 288 仅 STTC、HYP。少于五拍新增量全零，原 AL 回退不变，AC 缺窗独立。旧源码和工件摘要绑定，勿改。公开复核用 tests/test_next_replicate_release.py、replicate_history、replicate_report、replicate_verify。

### Gen-28 已执行的历史队列

1. 依次完整分段读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实独立交接父提交、Git 远端、上下文脚本、封存清单 SHA 和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3。积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V 和 AA 至 AQ 禁入 dev，K 的 Fold 9 已结束，不重跑、不恢复、不动检查点、不依结果调参。禁止读取 Fold 10 记录或归档、重开重测、利用终测反馈、外部预测或关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AL](arena/next/warp_preregister.md)、[AP 裁决](arena/next/allocation_research.md)、上列 AP 四项复盘、[AQ 注册](arena/next/passage_preregister.md)及[裁决](arena/next/passage_research.md)。按模块查 K、V、I 约束，预留实验上下文。
2. **是否丢失了 AO 的同一批修复。** 固定两端至少五拍，235 条阳性中有 227 条参与排序。AO、AP、AQ 对 AL 分别 +536、−56、−180，AQ 各折 +216、−68、+54、−171、−211。按 AL、AO、AP、AQ 联合位图查第 3 和 4 折共有的损失与各自独有翻转，再对照第 0 折、其余三组、AC、同相及各次实测删减。AQ 删 Q 令 235 全池从 −164 变到 +49，核查双支持与少拍，分单标 NORM、其他阴性和 AJ 固定极低池，核对分母、两端极值、严格 0.5 与原分。J 换 K 的 43 条新增漏报中 AQ 找回 15 条，含 AL 全部 14 条，另 11 条两者同保留 10 条。查与 AO、AP 的交集及排序代价。匹配同折同阳性同标签阴性与起始分差的共同对错，同分半错，勿将配对当独立样本。
3. **分开总量、角度与时间。** AQ 比 AQflat 低 1.802 个百万分点。对 AQshift 高 32.965，但仅两折胜，第 0 折高 232.77。无 STTC 的 HYP 对 AL 两对照都同翻净 −25，只有 AQflat 同翻 +261。伴 MI 的 STTC 只胜 AL，不及两对照。查第 0 折优势来自哪些端点。每步两通道平方和等于 U²，角度改变的幅度却不同。分 Q/R、往返与净移动、时间行与末行，核查整段净比例、同带多次经过、边界裁剪、低幅噪声和配准抖动，查奇偶分半重复性。固定两头换输入与实际删减重解分开，拆旧 T、F、Z、AL、H、r、qr 的抵消。不要跨词典对齐分量号。
4. **下一结构尚未注册。** 三轮都从预测胸导的中位差分 P 和压缩 U 出发。若 235 组相对其余三组的反转确属 AO 残差被丢失，先用旧波形核对 AO 残差分解。固定同段预测强度、总起落、噪声与拍数，比较各导联稳定的增益偏差、相对时间误差与扣除二者后仍可跨拍重现的局部电压偏离。核查中位前后差异及多导联是否共同偏离，区分真实可重复形态与独立拍噪声。若没有这种证据，可从同折近分共同错误另选全新结构。先查 F3、F4、S、G、H、I、AF 至 AQ 的边界。禁止只删列、换窗口、位移、尺度、宽度、正则或开放输出，不改选 AQflat、AQshift、AQr、APabs、APsort、APr、AOshift、AOsort、ANq、ANturn、AMabs 等任何对照，不拼旧预测或按真实标签门控。
5. **独立提交注册、推送核实远端后才提取和训练。** 五外层、十内层按各训练子集词典及统计量重解。T、K、P、AC、AL 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，整体 MI、STTC 和两困难组均改善。对 AC、AL 分别宏均差 ≥+0.00010、至少三折提高，整体 MI 不低于各参照且高于 K、P，仅 MI、单标 NORM 逆序率不升，整体及伴 MI 的 STTC 严格改善，整体 HYP 不降、无 STTC 的 HYP 逆序率不升。另锁定可证伪的机制判据。单条波形、一个五输出矩阵。成败均复核同对、删减重解、回退、两端支持、数值和部署。仅记 fit 探索，不能宣称独立 Tier 3。阶段提交立即推送核实远端，按 70%–80% 协议接力。
6. 既有工件只读 `results/cache/next_hl/` 的分组 fit。用 `passage.locked()`、`passage_fit._inputs()`，仿 `passage_fit._partition` 构造 stamp 后调 `_load`，无须重训。参考 scripts/next_hl/ap_pairs.py、ap_threshold.py、ap_margins.py、ap_wave.py、ap_wave_pairs.py。列序 T 1895、F 408、Z 408、AC 960、AQ 各臂 672/336/528/480/0、Irel 639。完整 AQ 先 AL 336，再加 Q 192、R 144，每行前六往返后六净移动。末行是压缩的预测均方根与整段净比例的组合。Z 禁 MI、AC 仅 MI、AL、AQ 和 Irel 后 288 列仅 STTC、HYP。少于五拍新增量为零，AL 原回退不变，AC 缺窗独立。旧脚本和工件绑定摘要，勿改。公开复核用 tests/test_next_passage_release.py、passage_history、passage_report、passage_verify。

### Gen-27 已执行的历史队列

1. 依次完整分段读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核对独立交接父提交、远端、监控脚本、封存清单 SHA 和领取凭据。继续用户要求的纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V 和 AA 至 AP 禁入 dev，K 的 Fold 9 已验收，不重跑、不恢复、不动检查点、不依结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AL](arena/next/warp_preregister.md)、[AO 裁决](arena/next/innovation_research.md)、第 2 节五项 AO 复盘和 [AP 注册](arena/next/allocation_preregister.md)与[裁决](arena/next/allocation_research.md)。按模块查 K、V、I 约束。给正式实验预留上下文。
2. **复盘双端有支持时 235 条的反转。** AP 对 AL 在无 STTC 的 HYP 净 +311，其中无 MI、伴 CD 的 235 条净 +85。8 条少拍正端贡献 +161，正端有支持、负端少拍 −20，双端至少五拍 −56。后者第 0–4 折 +144、+85、−5、−137、−143，AO 同口径合计 +536。重点在第 3、4 折查 AO 修复而 AP 失去、AO 引入而 AP 挽回及真正新翻的同对。分单标 NORM、其他阴性、AJ 固定极低池、原第 2 折短拍阳性，核查双支持逐折分母与两端最有利、最不利端点。其余三组双支持对 AL +198，删 R 后 +104，235 删 R 后 −149。按阳性 MI、CD 分解，交叉 AN、AC、同相、AO 及两轮删减和机制对照。固定同折同阳性同标签阴性、按起始分差匹配共同对错，计半同分，勿当作独立样本。分开原分和严格 0.5 切点。J 换 K 的 43 与 11 队列 AP 与 AL 命中完全相同，核对与 AO 的差异和排序代价。
3. **分清 U、D、块长与旧列重解。** AP 相对 AL 在伴 MI 的 STTC 和无 STTC 的 HYP 两对照同翻部分 +502、+374，均未翻部分 +34、−52。APabs 与 APsort 都没动 U，前者仍保留 D 的范数。AO、AP 有相同的预测中位 P 和归一化前 U，却用不同的后六列及归一化因子。分 Q/R、时间行和末行、固定起终两头换输入、只换分母和方向、扣列与实际删块重解。分 T、F、Z、AL 两块、H、r、qr 查抵消，严禁跨词典对齐编号。旧列不变时哪一端改变排序，重新拟合后是否反转。查伴 CD 的 HYP 对 AL −135 而删 Q +139，及伴 MI 的 STTC 删 Q +60、删 R −674。别把 APr 或任何对照改选。
4. **下一结构尚未注册。** 先复核同段预测的幅度、饱和、基线漂移、噪声和拍支持。AP 的 D 由跨拍逐坐标中位后才计算的幅度得到，去掉了方向和顺序之外的拍间信息。若 U 贡献为主，优先核查这种饱和前的正负变化和整段电压的关系。例如同样的总起落量与峰值下，一根导联持续单向移动，另一根在相邻间隔反复折返，以及各导联是否共同折返。对照相同分段下原始差分、可预测差分、已保留的 Hloop 面积、Irel 和 AL，区别一致变化、边界抖动和高频噪声。若主要由归一化与旧列重合驱动，则根据匹配错例寻找新的独立结构。先核对 F3、F4、S、G、H、I、AF 至 AP 的边界。不能只删列、换窗口、移位、改尺度、列数、惩罚或开放输出，禁止改选 APabs、APsort、APr、AOshift、AOsort、ANq、ANturn、AMabs 等任何对照，不拼旧预测或用真实标签门控。
5. **独立提交注册、推送并核实远端后才提取和训练。** 五外层、十内层各按本训练子集词典与统计重解。T、K、P、AC、AL 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，整体 MI、STTC 和两困难组均改善。对 AC、AL 分别要求宏均差 ≥+0.00010、至少三折提高，整体 MI 不低于各参照且高于 K、P，仅 MI、单标 NORM 逆序率不升，整体及伴 MI 的 STTC 严格改善，整体 HYP 不降、无 STTC 的 HYP 逆序率不升。另锁定可证伪的机制条件。单条原始波形、一个五输出矩阵。成败均复核同对、删减重解、回退、数值、两端支持与部署。只记 fit 探索，不能宣称独立 Tier 3。阶段提交立即推送核实，按 70%–80% 协议接力。
6. 只读 `results/cache/next_hl/` 的分组 fit 旧工件。入口 `allocation.locked()`、`allocation_fit._inputs()`，仿 `allocation_fit._partition` 构造 stamp 并调 `_load`，不重训。参考 scripts/next_hl/ao_pairs.py、ao_threshold.py、ao_margins.py、ao_wave.py、ao_near.py。列序 T 1895、F 408、Z 408、AC 960、AP 各臂 672/336/528/480/0、Irel 639。完整 AP 先 AL 336 后新增 Q 192、R 144，每行前六列 U 后六列 D。末行 U 是先对中位预测作均方根再压缩，D 是对分配偏差直接取均方根。Z 禁 MI、AC 仅 MI、AL、AP 与 Irel 后 288 列仅 STTC 和 HYP。少于五拍新增量为零，AL 保留，AC 缺窗独立。旧文件和工件绑定摘要，勿改。公开复核见 tests/test_next_allocation_release.py、allocation_history、allocation_report、allocation_verify。

### Gen-26 已执行的历史队列

1. 依次完整分段读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核对交接父提交、远端、监控脚本、封存清单 SHA 和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit。** P、V 和 AA 至 AO 禁入 dev。K 的 Fold 9 已验收，不重跑、不恢复、不动检查点、不依结果调参。禁止重开、重测、接触 Fold 10 记录或归档、使用终测反馈、外部预测和关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AL](arena/next/warp_preregister.md)、[AN 裁决](arena/next/transport_research.md)、前述五项 AN 复盘及 [AO 注册](arena/next/innovation_preregister.md)与[裁决](arena/next/innovation_research.md)。按模块查 K、V、I 约束，节约主上下文。
2. **复盘 235 条与另外三组相反的删 R 代价。** 从 AL 即 AObase 出发，伴 MI 的 STTC 净 +572，无 STTC 的 HYP 只净 +43。后者阳性按 MI、CD 分 00、01、10、11 四组，依次 −140、+645、−242、−220，10 五折均退。删 R 重解回到 AOq，全组净 +554，但 235 条净 −540，其余三组合计 +1094。235 中两端都至少五拍，对 AL 和删 R 分别 +536、−518。查第 4 折对 AN 同对反转、第 2 折原无图阳性、另三组分层、AJ 固定极低分和单标 NORM。对照 AOshift、AOsort、AOr、AN、ANq、AC 和同相，查回到旧排序与真正新翻，按同折同阳性同标签阴性和起始分差匹配共同对错。保留折内分母、半同分、两端支持、最利和最不利端点，勿把配对当独立样本。区分 0.5 切点与原分。J 换 K 的 43 条新增漏报中 AO 找回 15、与 AL 共 13，另 11 条只保留 9 条，核查与 AN 的交集及排序代价。
3. **拆预测、残差与旧列重解。** 伴 MI 的 STTC 中两对照都未翻的部分 +27、都同翻 +342，无 STTC 的 HYP 分别 −214、+141。AOshift 用下一拍 X 乘留当前拍系数，下一拍本身参与了系数估计，不能把胜负归为纯同拍效应。AOsort 只排残差，未破坏预测的相位。分 Q/R、预测/残差、时序行/末行均方根，对照中位前后的实际能量、压缩饱和、逐拍相似度、延迟和幅度误差、弱导和噪声。查两头固定换输入、扣列与实际删减重解，按 T、F、Z、AL 两块、H、r、qr 分账，检查哪种提升依赖旧列抵消。分别核查无支持正端、负端和双支持，注意同样长度不代表相同扰动。不可跨词典对齐分量编号。
4. **下一结构尚未注册。** AO 仅看同一时刻的其他导联。形态相似但相位稍移时，残差可以只是相邻波形的斜率。若有证据，先在既有波形上核对局部时间错位与真正无法由其他导联线性重建的成分，区分共同配准、跨导联延迟和相位边界。若预测而非残差承担主要收益，可反查重复出现的共同轨迹如何在相近胸导幅度下改变导联间幅度比例、怎样与旧 Irel 或 AL 重复。对照 F3、F4、S、G、H、I、AF 至 AO 边界。按实测错对另选可证伪的新结构，不得只拆块、调窗口、位移、尺度、惩罚、列数或开放输出，不改选 AOshift、AOsort、ANq、ANturn、AMabs 等任何对照，不拼预测或按真实标签门控。
5. **独立提交注册、推送并核实远端后才提取和训练。** 五外层、十内层各用自己训练子集词典和统计量重解。T、K、P、AC、AL 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，整体 MI、STTC 和两困难组均改善。对 AC、AL 分别要求宏均差 ≥+0.00010、至少三折提高，整体 MI 不低于各参照且高于 K、P，仅 MI、单标 NORM 逆序率不升，整体及伴 MI 的 STTC 严格改善，整体 HYP 不降、无 STTC 的 HYP 逆序率不升。另锁定可证伪机制。单条原始波形、一个五输出矩阵。成败均复核同对、删减重解、回退、数值和部署。只记 fit 探索，不能宣称独立 Tier 3。阶段提交立即推送核对，按 70%–80% 协议接力。
6. 只读 `results/cache/next_hl/` 既有分组 fit 工件。入口 `innovation.locked()`、`innovation_fit._inputs()`，仿 `innovation_fit._partition` 构造 stamp 并调 `_load`，不用重训。参考 scripts/next_hl/an_threshold.py、an_pairs.py、an_margins.py、an_graph.py、an_local.py。列序 T 1895、F 408、Z 408、AC 960、AO 各臂 672/336/528/480/0、Irel 639。完整 AO 先 AL 336 后新增 Q 192、R 144，每行前六列预测、后六列残差，末行是中位差分的均方根再压缩。Z 禁 MI、AC 仅 MI、AL、AO 与 Irel 后 288 列仅 STTC 和 HYP。少于五拍新增量为零，AL 原样保留，AC 缺窗独立。旧文件和工件绑定摘要，勿改。公开复核见 tests/test_next_innovation_release.py、innovation_history、innovation_report、innovation_verify。

### Gen-25 已执行的历史队列

1. 依次完整分段读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实独立交接父提交、Git 远端、监控脚本、封存清单 SHA 和领取凭据。继续用户要求的纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit。** P、V 和 AA 至 AN 全部禁入 dev。K 的 Fold 9 已验收完毕，不重跑、不恢复、不动检查点、不得依其结果调参。禁止重开、重测、接触 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AL](arena/next/warp_preregister.md)、[AM](arena/next/clock_preregister.md)、上述四项 AM 复盘及 [AN 注册](arena/next/transport_preregister.md)和[裁决](arena/next/transport_research.md)。按模块核实 K、V、I 约束。为正式实验预留上下文。
2. **复盘第 4 折的集中损失。** 从 ANbase 即 AL 出发，伴 MI 的 STTC 净 +40，其中 ANturn 和 ANflat 均未翻的部分 +32。无 STTC 的 HYP 共 −584，第 4 折 −552，四组阳性均退。只有 ANflat 同翻、两个都同翻分别 −338、−224。按两端标签、同折同阳性同标签阴性和起始分差匹配共同对错，查 AM、AMabs、AC 和同相是否也改变这些对。查两组共享端点、逐折最不利阳性与阴性、单标 NORM 和 AJ 固定极低分池，保留折内分母、同分半错，勿把配对视为独立样本。区分 0.5 切点和原分，HYP 排序下降却净少错 7 条。核查 J 换 K 的 43 条新增漏报中 AN 找回 15、与 AL 共 13、另 11 条 AN 全保留的排序代价。
3. **查删 R 后为何两组方向相反。** 从 AN 删 R 回到 ANq，无 STTC 的 HYP 净少错 695 对，伴 MI 的 STTC 净多错 48 对。235 条无 STTC 无 MI 伴 CD 的 HYP 阳性对 AL 净 −293，删 R 后变 +224，其中净修复的 517 对有 516 对在 AL 历史新翻之外。固定两套头换输入、扣列与删减实测重解分开，查 T、F、Z、AL 两块、H、r、qr 抵消。按 Q/R 检查图拉普拉斯各导联的度乘本导电压与邻导加权电压、相减后的能量和方向。图错导和保重心的改变量平方和之比为 12.2 和 28.1，不能将其当作等扰动。分开重心、去均值累积差及弱导联，关注被测电压与参照图的跨拍重复、幅度和时轴、分段裁剪。两块行和为零，可能抹去跨导联共同电压。
4. **下一结构尚未注册。** 连续多轮将 QRS 和复极压缩后相互调制，两个困难组收益相反。先检查现有形态信息和匹配近分错例，区分图在跨导联相减时删除了有用的共同分量、低能量收缩造成取舍，还是同一段被另一段的汇总量调制本身有问题。若证据支持，可审计同一段电压的局部变化、其余导联可解释部分和预测不了的波形残差，检验能否在不使用另一段作为参照时保留稳定的局部时间结构。注意肢体导联的线性依赖、同一拍与错拍、低幅和噪声，先查 F3、F4、S、I、AF 至 AN 的边界。若证据另有所指，按实测错对选其他结构。不得只拆 AN 或换窗口、图权、尺度、维数、正则或开放输出，不改选 ANq、ANturn、AMabs 等对照，不拼旧预测、不按真实标签门控。
5. **先独立提交注册、推送并核实远端才提取或训练。** 五个外层、十个内层按各训练子集词典和统计量重解。T、K、P、AC、AL 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，整体 MI、STTC 和两困难组均改善。对 AC、AL 分别要求宏均差 ≥+0.00010、至少三折提高，整体 MI 不低于各参照且高于 K、P，仅 MI、单标 NORM 逆序率不升，整体和伴 MI 的 STTC 严格改善，整体 HYP 不降、无 STTC 的 HYP 逆序率不升。事前另锁定可证伪机制判据。单条波形、单一五输出矩阵。无论成败均复核同对、删减重解、回退、数值和部署。只记 fit 探索，不得宣称独立 Tier 3。阶段提交立即推送核对，按 70%–80% 协议交接。
6. 旧工件只读 `results/cache/next_hl/` 分组 fit。入口 `transport.locked()`、`transport_fit._inputs()`，仿 `transport_fit._partition` 构造 stamp 并调 `_load`，无需重训。参见 scripts/next_hl/am_pairs.py、am_threshold.py、am_margins.py、am_beats.py。列序 T 1895、F 408、Z 408、AC 960、AN 各臂 672/336/528/480/0、Irel 639。完整 AN 先 AL 336 再新增 Q 192、R 144。Z 禁 MI、AC 仅 MI、AL、AN 与 Irel 后 288 列仅 STTC 和 HYP。少于五拍新增量为零，AL 原样保留，AC 缺窗独立。旧源码和工件摘要绑定，勿改。公开核查用 tests/test_next_transport_release.py、transport_history、transport_report、transport_verify。

### Gen-24 已执行的历史队列

1. 依次完整分段读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实交接父提交、Git 远端、上下文、封存清单 SHA 和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**，P、V、AA、AB、AC、AD、AE、AF、AG、AH、AI、AJ、AK、AL、AM 禁入 dev。K 的 Fold 9 已验收结束，不重跑、不恢复、不改检查点、不依其结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AL](arena/next/warp_preregister.md)、上列五项 AL 复盘、[AM 注册](arena/next/clock_preregister.md)及[裁决](arena/next/clock_research.md)。按模块查 K、V 和 I。为实验预留上下文。
2. **拆解 AM 的得失，不改选 AMabs 或 AMr。** 从 AMbase 即 AL 出发，交叉 AM、AMturn、AMabs 及删 Q、删 R。同对中两对照都未翻的 AM 翻转在伴 MI 的 STTC、无 STTC 的 HYP 净 −257、−907，仅去时间符号对照也翻的部分 +89、+260。反查 AMabs 独有收益有多少回到 AC 或同相，多少是真正新翻。按两端标签、同折同阳性同标签阴性及起始分差匹配共同对错，保留折内分母、同分半错和共享端点。核对 235 条中 AL 新翻部分 +23 和其余 −965，分单标 NORM、既有 AJ 极低分池与共享端点。分开 0.5 原分和切点。J 换 K 新漏的 43 条 AM 找回 17、与 AL 共 12，另 11 条 AM 全保留，查排序代价。
3. **区分符号、幅度和旧列重拟合。** 删 Q 每折宏平均改善，伴 MI 的 STTC 和无 STTC 的 HYP 净少错 147、1,006 对。删 R 则 +208、−132。分开固定两头换输入与实际重解，核对 T、F、Z、AL 两块、Irel 的 H、r、qr 抵消。AMabs 保留电压符号，去掉的是时间重心相对早晚的符号，绝对值仍可能反映低能量收缩或少数强转折。查真实变化方向、长度、差分能量、端点裁剪和偏移的分半重复性，匹配幅度、基线、心率与拍数。不要把跨窗位置当生理时延。
4. **下一结构未注册。** 若相似重心下的分布形状仍有区别，考虑用导联差分能量的累积分布检验集中、双峰和长尾。可用同段其他导联为记录内参照，比较局部分布，保留总能量和重心但破坏局部形状作对照，明确弱导联与裁剪回退。先查 A、G、H、I、AF、AG 至 AM 边界。若证据另有所指，按实测错对另选实质新结构。禁止只改绝对值、置换、窗长、尺度、惩罚、维数、开放输出，禁止拼预测或按真实标签门控。
5. **独立提交注册、推送并核实远端后才提取和训练。** 五外层十内层各按自己的训练词典和统计量重解。T、K、P、AC、AL 同折参照。沿用 AM 原基准门槛，对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，MI、STTC 整体和两困难组均改善。对 AC、AL 分别宏均差 ≥+0.00010、至少三折提高，整体 MI 不低于各参照且高于 K、P，仅 MI、单标 NORM 逆序率不升，整体和伴 MI 的 STTC 严格改善，整体 HYP 不降、无 STTC 的 HYP 逆序率不升。另锁定可证伪机制。单条波形、单个五输出矩阵。通过与否均核对同对、删减重解、回退、数值和部署。只记 fit 探索，不得宣称独立 Tier 3。各阶段提交立即推送核对，按 70%–80% 接力。
6. 只读 `results/cache/next_hl/` 的分组 fit 工件。入口 `clock.locked()`、`clock_fit._inputs()`，仿 `clock_fit._partition` 构建 stamp 调 `_load`。列序 T 1895、F 408、Z 408、AC 960、AM 各臂 672/336/528/480/0、Irel 639。完整 AM 先 AL 336 再新增 Q 192、R 144。Z 禁 MI，AC 仅 MI，AL、AM 新块及 Irel 后 288 仅 STTC、HYP。少于五拍新增两块为零，原 AL 保留，AC 缺窗独立。旧源码和工件绑定摘要，勿改。公开核验用 tests/test_next_clock_release.py、clock_history、clock_report、clock_verify。

### Gen-23 已执行的历史队列

1. 依次完整阅读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。长文件按行分段，避免截断。核实交接父提交、远端、监控、封存清单摘要和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit。AL 晋级不授权 dev。** P、V、AA、AB、AC、AD、AE、AF、AG、AH、AI、AJ、AK、AL 禁入 dev。K 的 Fold 9 验收已结束，不重跑、不恢复、不改检查点、不依其结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AG](arena/next/transfer_preregister.md)、[AK 裁决](arena/next/scatter_research.md)、本代五项 AK 审计及 [AL 注册](arena/next/warp_preregister.md)和[裁决](arena/next/warp_research.md)。按模块核实 K、V、I 约束。给新实验留足上下文。
2. **优先查晋级余量与同对稳定性。** 直接用已保存原分核对 AL 对 AC 的 +0.000104435386、对同相的 +0.000007578 左右、对错拍和反向的优势。伴 MI 的 STTC 对同相只净修复 2 对，折均逆序率略降。区分合计与五折等权。以固定头删一折、删一端点或按既有分组允许的方式做敏感性描述，核对哪些条件会反转，不据此改选。对同相，两对照均不翻的部分在伴 MI 的 STTC 净 +18，在无 STTC 的 HYP 净 −88。查这两格回到 AC、AK 已翻和真正新翻各有多少。按同折同阳性同标签阴性和起始分差匹配共同对错，分两端标签，保留折内分母、同分半错和端点集中度，不将配对当作独立样本。
3. **优先定位无 STTC 的 HYP 取舍。** AL 对 AC 净 +353，但无 MI 两格合计 −714，带 MI 两格 +1,067。无 MI 伴 CD 的 235 条对 AC −603，对同相 −65，逐折 −4、+25、+4、−74、−16。此前 AK 对同相 +216，对 AC −322。固定无 STTC 阴性、单标 NORM 和 [AJ 极低分池](arena/next/ak_threshold.md)查相同端点。核实严格 0.5 的原分与切点、J 换 K 的 43 与 11 条历史队列，14 与 1 条是否和 AK 同一批。AL 对 AC 整体 STTC、HYP 排序提高，严格 0.5 分别净多错 12、14 次。核对第 3 折和两个输出共用的端点。
4. **复盘配准解决了什么。** 分 Q、R 核对 AL、错拍、反向、同相的实际分差与 T、F、Z、H、r、qr 重拟合抵消。固定两头换输入和实际删减重解分开。伴 CD 的 HYP 删 Q 后反而净修复 36 对。ALshift 沿同相和垂直于同相的长度都来自真实配准，仅方向来自错拍，不能视作完全删除配准。检查两个方向实际夹角、位移触界、内插端点裁剪、低幅、少数拍、心率和基线，区分平移与伸缩，比较配准前后分半拍重复性。对照 I 的 QRS 起止、检测中心与复极时轴，勿将边界推算当真实生理时延。只用本分区训练统计，词典编号不可跨折对齐。
5. **尚未注册下一候选。** 若对齐后仍有稳定的拍间形态差，可查同一拍在去除共同时间变动后，各导联是否仍有一致的相对提前或滞后，尤其是 QRS 尾部与复极初段的对应。与 [G](arena/next/order_research.md)、[H](arena/next/trajectory_research.md)、[I](arena/next/repolarization_preregister.md)、[AF](arena/next/alignment_preregister.md)、[AK](arena/next/scatter_preregister.md) 和 AL 的边界对照，不要只改配准尺度、分段、窗长、惩罚、维数或开放输出。若证据指向另一共同错例，则按分组 fit 实测另选有可证伪对照的实质结构。不拼预测、不用真实标签门控、不改选任何旧臂。
6. **先独立提交注册、推送并核对远端，才提取新码和训练。** 五个外层、十个内层按各自训练词典和统计量分别重解，T、K、P、AC、AL 同折参照。保持对 T 宏均差至少 +0.0010、至少四折提高、各类均差 ≥−0.0020、MI 与 STTC 整体及两困难组改善。不得降低原对 AC 宏均差至少 +0.00010、至少三折提高及 MI、仅 MI、单标 NORM、STTC、伴 MI 的 STTC、HYP 与无 STTC 的 HYP 保护。事前另锁定相对新胜者 AL 的进步门槛与可证伪机制。单条波形、单一五输出矩阵，过线与否都核查同对、重解删减、回退、数值和部署。只记 fit 探索，不能宣称独立 Tier 3。每次阶段提交立即推送核对，按 70%–80% 协议接力。
7. 仅用 `results/cache/next_hl/` 分组 fit 工件。用 `warp.locked()`、`warp_fit._inputs()`，仿 `warp_fit._partition` 构造 stamp 调 `_load`，无需重训。参考 scripts/next_hl/ak_pairs.py、ak_threshold.py、ak_margins.py、ak_beats.py、ak_timing.py。列序 T 1895、F 408、Z 408、AC 960、AL 336/192/144/0、Irel 639。AL 先 Q 192 后 R 144，Z 禁 MI，AC 仅 MI，AL 与 Irel 后 288 列只给 STTC、HYP。1–4 拍共 21 条回退同相，18 条 I 缺拍，26 条 AC 缺窗。旧源码与工件摘要绑定，勿改。公开复核用 tests/test_next_warp_release.py、test_next_warp_report.py、test_next_warp_verify.py。

### Gen-22 已执行的历史队列

1. 按顺序完整读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。长文件按行分段，避免截断。核实交接父提交、Git 远端、上下文监控、封存清单 SHA 和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V、AA、AB、AC、AD、AE、AF、AG、AH、AI、AJ、AK 禁入 dev。K 的 Fold 9 验收已结束，不重跑、不恢复、不动检查点、不依结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AG](arena/next/transfer_preregister.md)、[AJ 裁决](arena/next/steady_research.md)、本代四项 AJ 审计、[AK 注册](arena/next/scatter_preregister.md)和[裁决](arena/next/scatter_research.md)。按模块核查 [K](arena/next/constraint_preregister.md)、[V](arena/next/enrichment_preregister.md) 约束。给实测预留上下文。
2. **定位 AK 在哪些同对上与 AJ 相反。** 从 AKsame 即 AJsame 出发，使用[联合位图](arena/next/scatter_cases.json)及留出原分核对 AK 独有翻转、两对照同翻、回到 AC 和真正新翻。无 STTC 的 HYP 净 +106，其中无 MI 伴 CD 的 235 条阳性净 +216，其余三格合计 −110。该 235 条对 AC 仍净 −322。查有多少是挽回 AJ 相对同相的 −389，多少是额外损失。固定同折阴性池，重点单标 NORM、相同极低分池、同一端点，复核严格 0.5 原分与切点、43 与 11 队列。伴 MI 的 STTC 净 −48，其中 AK 独有 −37，三者都翻 0 修复 11 新错。按同阳性同折同标签阴性和起始分差匹配共同对错，分开 STTC 两端是否伴 MI。保留半同分、折内分母和端点集中度。不要把重复配对当独立样本。
3. **查整拍偏离有多少可以重复。** AK、AKshift、AKdiag 与同相的扰动平方和为 37.544、4.204、0.192，逐条最终能量相同不等于改变幅度相同。按 Q/R 分开原中位 h、限幅后散布作用与恢复长度，拆沿 h 及正交方向，比较固定两头换输入和实际重解删减。核对旧 T、F、Z、H、r、qr 的抵消。只用本训练分区统计，不跨词典对应分量号。查少数偏离拍、基线和分段边界是否主导。对足够多拍的记录，可用奇偶和前后半拍分别核查原中位与散布方向的重复性，对照错拍和固定幅度层。相互错开的坐标来自已限整拍长度的残差，不等于原波形各列独立随机。
4. **下一候选尚未注册。** AG 至 AK 一直沿用 I 的同一组逐拍边界与相位插值。若共同偏离和锚点抖动有关，优先审计既有逐拍 QRS 起止、复极时轴与锚点实际变动，检查多导联轨迹的共同位移能否由局部时间平移、伸缩解释。对照幅度、心率、有效拍数和基线，检查稳定近分错例。可据此检验以记录内共同形态为参照的整拍配准，用保持位移分布但破坏拍归属的对照，先查 [A、B](arena/next/preregister.md)、[G](arena/next/order_research.md)、[H](arena/next/trajectory_research.md)、[I](arena/next/repolarization_preregister.md) 及 [AF](arena/next/alignment_preregister.md) 边界。若证据不支持，转向其他有实测错对支持的共同假设。禁止只改散布收缩、窗口、缩放、维数、惩罚或开放输出，不改选旧臂，不拼预测或以真实标签门控。
5. **新结构必须先独立提交注册、推送并核对远端才提取和训练。** 原五外层、十内层各按自己的训练词典及统计量重解，同折 T、K、P、AC 参照。对 T 宏均差至少 +0.0010、至少四折提高、各类均差 ≥−0.0020，MI 与 STTC 整体及两困难组均改善。对 AC 宏均差至少 +0.00010、至少三折提高，锁定整体 MI 及仅 MI、单标 NORM、整体及伴 MI 的 STTC、整体和无 STTC 的 HYP 保护与可证伪机制条件。维持 AK 新增无 STTC 的 HYP 逆序率不高于 AC。单条原始波形，一个五输出矩阵，折内原分五折等权。过线与否均核对同对、删减、回退、数值和部署。仅记 fit 探索，不得宣称独立 Tier 3。阶段提交立即推送核对，按 70%–80% 协议交接。
6. 已有工件只读 `results/cache/next_hl/` 的分组 fit。用 `scatter.locked()`、`scatter_fit._inputs()`，仿 `scatter_fit._partition` 构造 stamp 并调 `_load`，无需重训。参考 scripts/next_hl/aj_margins.py、aj_margins_projection.py、aj_beats.py。列序 T 1895、F 408、Z 408、AC 960、AK 336/192/144/0、Irel 639。AK 先 Q 192 后 R 144，Z 禁 MI，AC 仅 MI，AK 与 Irel 后 288 列只给 STTC、HYP。1–4 拍共 21 条回退同相，18 条 I 缺拍、26 条 AC 缺窗。旧源码与工件摘要绑定，勿改。公开复核用 tests/test_next_scatter_release.py、test_next_scatter_report.py、test_next_scatter_verify.py。

### Gen-21 已执行的历史队列

1. 依次完整读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md，长文件按行分段，避免截断和重复。核实交接父提交、远端、监控脚本、封存清单 SHA 和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V、AA、AB、AC、AD、AE、AF、AG、AH、AI、AJ 禁入 dev。K 的 Fold 9 验收已结束，不运行、不恢复、不改检查点、不依结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。先核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AG](arena/next/transfer_preregister.md)、[AI 裁决](arena/next/bend_research.md)、上述四项 AI 审计及 [AJ 注册](arena/next/steady_preregister.md)和[裁决](arena/next/steady_research.md)。按模块查 [K](arena/next/constraint_preregister.md) 和 [V](arena/next/enrichment_preregister.md) 原约束。给实测预留上下文。
2. **先厘清 AJ 在同组和跨组的相反得失。** 从[逐折联合位图](arena/next/steady_cases.json)和真实留出原分出发，对 AC 与 AJsame 两个起点各自拆解 STTC 两端的 MI 四格和 HYP 两端的 STTC 四格。AJ 相对 AC 在伴 MI 的 STTC 净 +248，整体却 −86。整体 HYP +1,831，无 STTC 的 HYP −271，该组漏报反而少 3。相对 AJsame，无 STTC 的 HYP 净 −679，其中无 MI 且带 CD 的 235 条阳性五折净 −51、−125、−194、−2、−17。对照 AJturn、AJflat、AJq、AJr，核查回到 AC 的量和新翻。按同一阳性、同折同标签阴性、起始分差匹配共同对错。保留固定阴性池、端点集中度、半同分和折内分母。对照[AI 阈值审计](arena/next/ai_threshold.md)，区分极低分、原分与切点。43 条历史漏报比 AJsame 多找回 4 条，查其排序代价及相近未找回者，不把共享端点当独立样本。
3. **查是否把稳定的偏置重复写入了旧头。** 每块用 AJsame 的 W 与 AJ−AJsame 的常量差直接分开。核验差按相位恒定、中位后 W 的时间均值、二者交叉项与逐折训练共享程度。比对旧 T、F、Z、H、r、qr 重解的抵消，分开固定头换输入和实际重解。对照 AJflat 的方向与 AJturn 触顶前后真实能量，勿把错向当成纯等能量。对照[高持续份额与低起伏](arena/next/ai_level.md)、基线偏移、稳定性和支持，检查固定 12 个复极相位中偏移是否只由少数相位或少数拍造成。各折仅用本训练分区统计，不跨词典对齐分量号。
4. **还没有下一候选注册。** 连续几轮都在同拍去基线和坐标中位后，用同一个五输出岭头比较方向。若持续项被已有形态覆盖而共同错例集中在拍间变化，优先审计同一记录中哪些拍在不同相位、不同导联共同偏离，坐标中位是否抹掉真实的整拍模式。比较同拍内的共同变化与保留每一坐标边际、破坏拍归属的对照，排除少数噪声拍、幅度、心率及基线漂移的解释。先查 [F2](arena/family_summary.md)、[G](arena/next/order_research.md)、[I](arena/next/repolarization_preregister.md)、[O](arena/next/coherence_research.md) 边界。若证据指向另一环节则改从实测错对选结构。不要只调持续项强弱、缩放上限、滞后矩、窗长、维数、惩罚或开放输出，不重用或改选旧对照，不拼预测或靠真标签门控。
5. **先独立提交注册、推送并核对远端，再提取新码与训练。** 原五外层、十内层各按自己训练子集词典和统计量重解，同折 T、K、P、AC 参照。对 T 宏均差至少 +0.0010、至少四折提高、各类均差 ≥−0.0020，MI 与 STTC 整体及两困难组均改善。对 AC 宏均差至少 +0.00010、至少三折提高，锁定 MI 及单标 NORM、伴 MI 的 STTC、HYP 保护和可证伪机制条件。单条原始波形、一个五输出矩阵，折内原分五折等权，不降低门槛。无论是否过线都核查同对、删减、回退、数值和部署。只记 fit 探索，不得宣称独立 Tier 3。阶段提交立即推送核对，按 70%–80% 协议接力。
6. 只读 `results/cache/next_hl/` 的既有分组 fit 工件。用 `steady.locked()`、`steady_fit._inputs()`，依 `steady_fit._partition` 构造 stamp 调 `_load`，不重训。参考 scripts/next_hl/ai_margins.py 和 ai_margins_wave.py。列序 T 1895、F 408、Z 408、AC 960、AJ 336/192/144/0、Irel 639。AJ 先 Q 192 后 R 144，Z 禁 MI，AC 仅 MI，AJ 与 Irel 后 288 列只给 STTC、HYP。I 缺拍与 AC 缺窗独立。旧源码与工件绑定摘要，勿改。公开复核用 tests/test_next_steady_release.py、test_next_steady_report.py、test_next_steady_verify.py。

### Gen-20 已执行的历史队列

1. 依次完整阅读 AGENTS.md、HANDOFF.md、PLAN.md 和 skills/explore-ecg-policy/SKILL.md，长文件按行分段读避免截断。核实交接父提交、远端、上下文监控、封存清单 SHA 和领取凭据。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V、AA、AB、AC、AD、AE、AF、AG、AH、AI 禁入 dev。K 的 Fold 9 验收已结束，不重跑、不恢复、不动检查点、不依其结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。先核对[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[AC](arena/next/cross_preregister.md)、[AG](arena/next/transfer_preregister.md)、[AH](arena/next/lag_preregister.md)、上述四项 AH 审计、[AI 注册](arena/next/bend_preregister.md)和[裁决](arena/next/bend_research.md)。按模块核实 [K](arena/next/constraint_preregister.md)、[V](arena/next/enrichment_preregister.md) 等原约束，注意留足实验上下文。
2. **复盘三种处理共同改变的同对。** 以 AIsame 即 AG 为起点，按[联合位图](arena/next/bend_cases.json)交叉 AI、AIshift、AIsym，再查 AH 与 AHrev、AC、AIq、AIr。在伴 MI 的 STTC 三者同翻修复 97、新错 116，无 STTC 的 HYP 为 322、227。区分回到 AC、两向 AH 共同变化、某一向独有与真正新翻。按同一阳性、同折同标签阴性及 AIsame 起始分差匹配共同对和错，保留端点集中度、同分半错、折内分母。无 STTC 且有 CD 的 HYP 阳性按有无 MI 对 AC 为 +569、−466，对 AIsame 为 +23、+72。核查极低分对、合并 STTC 后的差异、同一端点及切点。整体 HYP 排序净 +2,778，漏报却多 4、误报多 8。43 和 11 队列的交集已核实，避免只重复计数。
3. **检查几轮共用的几何假设。** 用既有分组 fit 外折头分 Q/R、旧 T、F、Z、H、r、qr 查重解抵消。AIsym 相对同相的变化只来自步差与缩放，可用逐拍原式、能量匹配、坐标中位及末端 B 各步复核对原分的影响。区分固定头换输入和实际删减，勿跨词典对应分量号。AG、AH、AI 都将被测段沿时间去均值后才投影。参照段也都只通过一张矩阵进入所有被测相位。检查在持续偏离而相位内起伏很小时，旧 r、qr、形态及全段统计能否区分共同错误与近分正确的记录，尤其是复极水平近似但与同拍 QRS 方向关系不同的情况。对照相近幅度、拍间一致度和基线偏移，用相同阴性池，避免将重复的主峰乘积误当新信息。
4. **尚无下一候选注册。** 前后读和删横向两步已实测，不继续只改这几种滞后矩、窗口、维数、惩罚或开放输出。若确有未覆盖的持续偏离，可检验同拍内参照方向与被测段持续分量和瞬时偏离的关系，设置保持边际和能量但打破对应、单独删除和等效重复检查。先核对 [I](arena/next/repolarization_preregister.md)、[AE](arena/next/orientation_preregister.md)、[AF](arena/next/alignment_preregister.md) 和 [AG 分解](arena/next/ag_moments.md)，防止直接复刻。若共同瓶颈另有其因，依分组 fit 证据另选实质结构。单纯整体反号、固定正交换基可以被岭头吸收，不算新结构。不得改选任何对照、拼预测或靠标签门控。
5. **先独立提交注册、推送并核对远端，才提取新码和训练。** 原五个外层、十个内层按各自训练子集的词典和统计量重新求解，同折 T、K、P、AC 参照。对 T 宏均差至少 +0.0010、至少四折提高、各类均差 ≥−0.0020，MI 与 STTC 整体和两困难组均改善。对 AC 宏均差至少 +0.00010、至少三折提高，锁定 MI 及单标 NORM、伴 MI 的 STTC、HYP 保护和可证伪机制条件。单条原始波形、一个五输出矩阵，五折等权，不降低门槛。无论通过与否均核查同对、删减、回退、数值与部署。只记 fit 探索，不得宣称独立 Tier 3。阶段提交立即推送核对，按 70%–80% 协议接力。
6. 既有工件只读 `results/cache/next_hl/` 分组 fit。用 `bend.locked()`、`bend_fit._inputs()`，依 `bend_fit._partition` 构造 stamp 调 `_load`，不重训。参考 scripts/next_hl/ah_margins.py。列序 T 1895、F 408、Z 408、AC 960、AI 336/192/144/0、Irel 639。AI 先 Q 192 后 R 144，Z 禁 MI，AC 只给 MI，AI 与 Irel 后 288 列只给 STTC、HYP。I 缺拍与 AC 缺窗独立。旧文件和源码绑定摘要，勿改。公开复核用 tests/test_next_bend_release.py、test_next_bend_report.py、test_next_bend_verify.py。

### Gen-19 已执行的历史队列

1. 立即依次完整读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实交接父提交、远端、上下文、封存清单 SHA 和领取凭据。长文件分段读，避免工具截断。阅读[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[K](arena/next/constraint_preregister.md)、[V](arena/next/enrichment_preregister.md)、[AC 注册](arena/next/cross_preregister.md)及[裁决](arena/next/cross_research.md)、[AG 注册](arena/next/transfer_preregister.md)与[裁决](arena/next/transfer_research.md)、上述四项 AG 审计、[AH 注册](arena/next/lag_preregister.md)和[裁决](arena/next/lag_research.md)。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V、AA、AB、AC、AD、AE、AF、AG、AH 禁入 dev。K 的 Fold 9 验收已结束，禁止重跑、恢复、动检查点或依其结果调参。终测权限已消耗，禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测和关键点。
2. **查前向与反向各自修复的同一批配对。** 从[联合位图](arena/next/lag_cases.json)以 AHsame 即 AG 为起点，交叉 AH、AHrev、AHjump、两支删减及 AC。AH 对 AHrev 整体 STTC、HYP 分别净 +214、−229，对伴 MI 的 STTC、无 STTC 的 HYP 分别 +114、−481。区分两方向共同变化、只在一向变化、回到 AC 和真正新翻的对。对照[AG 匹配](arena/next/ag_pairs.md)与[共享端点](arena/next/ag_threshold.md)，分两端标签及同折同阳性同标签阴性按 AC 或 AHsame 起始分差匹配，共同对错均保留。无 STTC、伴 CD 的 HYP 阳性按带 MI 与否分组，AH 对 AC 为 +431、−511，对 AHsame 为 −115、+27。看看反向的优势来自哪一组，是否由极低分和少数端点主导。检查阈值切点、43 与 11 条历史队列的真实交集、同分半错及折内分母。不把配对当作独立样本。
3. **区分相邻差分、转向和缩放。** 每拍参照矩写为 M 减相邻步差外积和除以 2n，再加有向反对称项。反向只改变最后一项的符号，但匹配投影能量的倍数、跨拍逐坐标中位和 B 缩放可能随之改变。检查前后向各项能量、跨拍一致性、近抵消和放大倍数、AHjump 的作用。分别按 Q/R 用既有外折头核对分差、旧 T、F、Z、H、r、qr 的抵消与实测删减。先做可加的逐拍恒等分解，再核对中位和缩放的实际差。固定头分解不能替代重解。不跨词典对应分量。仅整体反号、固定置换、正交换基可被岭头吸收，不能作为新结构。
4. **尚无下一候选注册。** 若两向共同收益来自步差而非转向，可复核同一条轨迹在近似方向上往返和单向经过的差别。考虑同拍内区分沿已有方向的幅度变化与横向移动，以和原段方向有关的局部几何关系检验转折，设置保幅度、保步长但打破对应的对照。若主要由跨拍不一致或归一化造成，先审计逐坐标中位拼出的轨迹是否失去同拍相容性，再设计保留整拍共同结构的稳健汇总和错拍对照。先核实 [H](arena/next/trajectory_research.md)、[O](arena/next/coherence_research.md)、[AF](arena/next/alignment_preregister.md) 与 AG、AH 的边界。若证据不支持，依其他分组 fit 错对另选实质结构。不得只做反向、删反对称项、调窗口、惩罚、列数或开放输出，不改选旧对照，不拼预测、不靠真实标签门控。
5. **先独立提交注册、推送并核对远端再提取新码和训练。** 原五外层、十内层按各训练子集的词典和统计量重新求解，同折 T、K、P、AC 参照。对 T 宏均差至少 +0.0010，至少四折提高，各类均差 ≥−0.0020，MI 与 STTC 整体和两困难组都改善。锁定对 AC 宏均差至少 +0.00010、MI 与单标 NORM、伴 MI 的 STTC、HYP 保护及可证伪机制条件。外折分母五折等权，单条原始波形、单个五输出矩阵。无论通过与否都核查同对、删减、回退、数值和部署。仅记 fit 探索，不得宣称独立 Tier 3。每次阶段提交立即推送核实，按 70%–80% 协议接力。
6. 既有工件只读 `results/cache/next_hl/` 的分组 fit。用 `lag.locked()`、`lag_fit._inputs()`，依 `lag_fit._partition` 构造 stamp 调 `_load`，不重新训练。参考 scripts/next_hl/ag_margins.py。列序 T 1895、F 408、Z 408、AC 960、AH 336/192/144/0、Irel 639。AH 先 Q 192 后 R 144，Z 禁 MI，AC 只给 MI，AH 与 Irel 后 288 列只给 STTC、HYP。I 缺拍与 AC 缺窗独立。旧文件和源码均绑定摘要，勿改。公开复核见 tests/test_next_lag_release.py、test_next_lag_report.py、test_next_lag_verify.py。

### Gen-18 已执行的历史队列

1. 完整依次读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md，核对交接父提交、Git 远端、上下文、封存清单 SHA 和领取凭据。读[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[V 注册](arena/next/enrichment_preregister.md)、[AC 注册](arena/next/cross_preregister.md)及[裁决](arena/next/cross_research.md)、[AF 裁决](arena/next/alignment_research.md)、[阈值](arena/next/af_threshold.md)、[同对](arena/next/af_pairs.md)、[分差](arena/next/af_margins.md)、[轨迹](arena/next/af_trajectory.md)、[AG 注册](arena/next/transfer_preregister.md)与[裁决](arena/next/transfer_research.md)。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V、AA、AB、AC、AD、AE、AF、AG 禁入 dev。K 的 Fold 9 验收已结束，禁止重跑、恢复、动检查点或用其结果调参。终测权限已消耗，禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。
2. **先确定 AG 修复了哪批配对。** 从[联合位图](arena/next/transfer_cases.json)以 AC 为起点交叉 AG、AGq、AGr、AGiso、AGturn、AGrank。再用同一批既有 AF 留出原分核查，尤其是 AC、AE 同判而 AF 独有的 HYP 新错、同一条 HYP 阳性兼作伴 MI 的 STTC 阴性时是否也有损失，以及兼有 MI 和 CD 的 HYP 阳性。无 STTC 的 HYP 对 AC 第 0、1 折净 −326、−46，其余三折 +127、+359、+294。伴 MI 的 STTC 五折为正，却输给 AGrank 53 对。按两端标签、同折同阳性及 AC 分差或形态匹配共同对错，核对端点集中度、不同分母和同分半错。勿把配对当独立样本。对照阈值切点，整体 HYP 逆序净少 2,557，严格 0.5 下却净多错 11 条。检查 43 与 11 条历史漏报队列的实际交集。
3. **核查二阶矩保留与丢失的量。** 分别对每拍参照段把 M 拆成时间均值外积与去均值后的散布，两者和还原 M，但逐坐标跨拍中位数不可直接相加。查 Q 与 R 的分差中哪一部分来自平均方向，哪一部分来自时变方向，核查低能量、迹、谱集中度和跨拍稳定性。AGiso 的缩放已用真实投影能量，不是无关对照。AGrank 保留每拍能量，不保证中位后不变。用旧头和已实测删块重解分开核查旧 T、F、Z、H、r、qr 的抵消，不跨词典对齐编号。不要只重复删折或调 AG 使其擦线。
4. **新结构尚未注册。** 若均值与散布携带不同信息，考虑检验同一条轨迹沿时间经过多种方向的先后关系。AG 的参照矩对任意时间排列与逐相位反号都不变。可先查同拍相邻方向的可重复性，若有依据再用有序的滞后矩和时间反向、破坏相邻但保持边际和能量的对照，先查 [H](arena/next/trajectory_research.md)、[O](arena/next/coherence_research.md)、[AF](arena/next/alignment_preregister.md) 边界。须注意仅将反对称量整体变号或整体置换列，重训后可能严格等价。若证据不支持时间机制，依错对另选实质结构。不得只改窗口、惩罚、列数、开放输出、重用或改选任一旧臂，不拼预测或以真实标签门控。
5. **先独立提交注册、推送并核对远端，才提取新码及训练。** 原五个外层、十个内层各用自己训练集的词典及统计量重新求解。T、K、P、AC 同折参照。对 T 宏均差至少 +0.0010、至少四折提高、各类均差 ≥−0.0020，MI 和 STTC 整体及两困难组均改善。事先锁定对 AC 的宏增益至少 +0.00010、MI 与单标 NORM、伴 MI 的 STTC、HYP 保护和可证伪机制条件。单条波形和一个五输出矩阵，过线与否均核查删减、回退、同对、数值和部署。只记 fit 探索，不能宣称独立 Tier 3。阶段提交立即推送核对，按 70%–80% 协议交接。
6. 仅用 `results/cache/next_hl/` 分组 fit 既有工件。入口 `transfer.locked()`、`transfer_fit._inputs()`，仿 `transfer_fit._partition` 构造 stamp 并 `_load`，不重训，参考 scripts/next_hl/af_margins.py。`transfer_design.load((i,),fold)` 返回全行无拟合新块，`transfer_design.support(fold)` 为 I 支持。列序 T 1895、F 408、Z 408、AC 960、AG 336/192/144/0、Irel 639。Z 禁 MI、AC 仅 MI、AG 和 Irel 后 288 列仅给 STTC、HYP。AG 先 Q 192 后 R 144。I 缺拍与 AC 缺窗独立。旧代码和工件绑定摘要，勿改。公开检查 tests/test_next_transfer_release.py、test_next_transfer_report.py、test_next_transfer_verify.py。

### Gen-17 已执行的历史队列

1. 依次完整读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实交接父提交、远端、上下文、封存清单 SHA 和领取凭据。读[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[V 注册](arena/next/enrichment_preregister.md)、[AC 注册](arena/next/cross_preregister.md)及[裁决](arena/next/cross_research.md)、[AE 裁决](arena/next/orientation_research.md)、[同对](arena/next/ae_pairs.md)、[分差](arena/next/ae_margins.md)、[相位](arena/next/ae_phase.md)、[匹配](arena/next/ae_matched.md)、[AF 注册](arena/next/alignment_preregister.md)及[裁决](arena/next/alignment_research.md)。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅分组 fit**。P、V、AA、AB、AC、AD、AE、AF 禁止进入 dev。K 的 Fold 9 验收结束，禁止重跑、恢复、动检查点或依其结果调参。终测已消耗，禁止重开、重测、读取 Fold 10 或归档、使用终测反馈、外部预测或关键点。
2. **先核对 AF 丢掉哪些 HYP 排序。** [联合位图](arena/next/alignment_overlap.json)按 AC、AE、AF、错向、两种排序、仅 D、仅 W 八个头共用两个半错层。无 STTC 的 HYP 里 AC 与 AE 同判、仅 AF 翻的净 −545 对中，AFqrank 同翻部分 +15，未同翻 −560。伴 MI 的 STTC 同口径 +382，仅 D 同翻的部分五折正。进一步交叉两种排序、删减与错向，查两侧的 MI、CD 和 STTC 标签、同一端点及第 0 折；按相同阳性、同折 AC 起始分差或形态匹配共同对错，控制同组阴性。解释无 STTC 的 HYP 阈值改对 13、改错 5 与排序逆向的来源，区分原分变化、校准切点和分母。不要把配对当独立样本，不重复简单删折。
3. **分解轨迹到底丢失什么。** AFqrank 保留每拍 D、W 的能量，跨拍中位和 B 缩放后未必保留。核查排序实际移动的早晚位置、相邻相位的向量转向、低幅或边界、拍间稳定性和中位后能量。AFrrank 的 W 逐位不变仍会因重拟合改分。将既有 AF 的 D 在 16×12 格中分为总均值、QRS 主效应、复极主效应与双中心交互，W 沿 QRS 分均值和剩余，分别查同对分差及 T、F、Z、H、r、qr 的重拟合抵消。固定头分账不能替代重解。勿跨训练词典对齐分量编号。
4. **以下未注册。** 若差异集中在 QRS 相位对不齐或低幅停留，考虑检验由同拍多导联轨迹累计行程定义的波形位置，区分沿路径经过的形态和在该处停留的时间。须有保持相同样点或轨迹能量、破坏行程和停留对应的对照，并处理静止段与噪声。若主要受旧列抵消、复极方向变化或另一输出瓶颈驱动，依证据选其他实质新结构。先查 [H](arena/next/trajectory_research.md)、[I](arena/next/repolarization_research.md)、[O](arena/next/coherence_research.md) 等边界。不得改选 AFqrank、AFdot、AEsort 或任何对照，不得只换窗口、列数、惩罚或开放输出，不拼旧臂预测或用真实标签门控。
5. **独立注册提交、推送并核对远端后才提取新码和训练。** 仅用原五外层十内层分区各自训练词典及统计重新求解，T、K、P、AC 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、各类均差 ≥−0.0020，MI 和 STTC 整体及两困难组均改善。锁定相对 AC 的进步、MI 及单标 NORM、伴 MI 的 STTC 保护和可证伪机制条件。单条原始波形和一个五输出矩阵。过线与否均复核删减、回退、配对、数值和部署。每阶段提交立即推送核对，按 70%–80% 协议接力。仅记 fit 研究进展，不能宣称独立 Tier 3。
6. 只用 `results/cache/next_hl/` 分组 fit 工件。`alignment.locked()`、`alignment_fit._inputs()`，仿 `alignment_fit._partition` 构造 stamp 并 `_load`，不重训，参考 scripts/next_hl/ae_matched.py。`alignment_design.load((i,),fold)` 返回全行无拟合新块，`alignment_design.support(fold)` 为 I 支持。列序 T 1895、F 408、Z 408、AC 960、AF 1248/192/1056/0、Irel 639。Z 禁 MI，AC 仅 MI，AF 与 Irel 后 288 只给 STTC 和 HYP。完整 AF 先 D 192 后 W 1056。I 缺拍和 AC 缺窗独立。不要改摘要绑定的源码和工件。公开检查 tests/test_next_alignment_release.py、test_next_alignment_overlap.py、test_next_alignment_verify.py。

### Gen-16 已执行的历史队列

1. 依次完整读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实交接父提交、Git 远端、监控、封存清单 SHA 和领取凭据。读[分组规程](arena/next/preregister.md)、[复现](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[V 注册](arena/next/enrichment_preregister.md)、[AC 注册](arena/next/cross_preregister.md)和[裁决](arena/next/cross_research.md)、[AD 裁决](arena/next/conditional_research.md)、[主峰符号](arena/next/ad_polarity.md)、[伴 MI 的 STTC](arena/next/ad_sttc.md)、[AE 注册](arena/next/orientation_preregister.md)及[裁决](arena/next/orientation_research.md)。用户要求继续全部进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅限分组 fit**。P、V、AA、AB、AC、AD、AE 禁止进入 dev，K 的 Fold 9 验收结束，不重跑、不恢复、不动检查点、不依其结果调参。禁止重开、重测、访问 Fold 10 记录或归档、使用终测反馈、外部预测与关键点。
2. **先复盘方向与时间是否有独立贡献。** [已有交集](arena/next/orientation_overlap.json)按相对 AC 的 AE、AEsort、AEpool 翻转标记。伴 MI 的 STTC 三者同翻净修复 375 对，AE 独有翻转净损失 13 对。对照 [11 臂位图](arena/next/orientation_cases.json)查这些配对在 AEamp、AEsym、AEskew 上的方向和共享端点。整体 STTC 对 AEsort 净少修复 271 对，伴 MI 只净少 4 对。分两端 MI、HYP、CD 状态及交叉配对，核实哪些阴性驱动，按同阳性、同折 AC 起始分差或形态匹配共同对错。无 STTC 的 HYP 相对 AC 净多错 153 对，三者同翻净多错 142 对，删 S 净找回 310 对，删 A 净多错 150 对。查两输出对 S 与 A 的取舍，区分折内分母、同分半错、配对净数和排序率。不要仅重复删折。
3. **核查相位与归一化。** 复算现有 S、A 在逐拍和差、跨拍中位、先跨拍池化及逐导联排序后的实际扰动。AEsort 在 h 之后排序，保持每导联边际及每拍总非对角平方和，但打乱了原同步对应，也可能改变每相位的跨导联范数和中位数后的能量。按各外层训练集的实际头分开新增 S、A，旧 T、F、Z、H、r、qr 重拟合的贡献。固定头分账与重拟合删减分开。检查不同折、尤其第 0 折宏均差仅 +0.34 个百万分点的稳定性。核查同折相近波形、不同拍支持和同组对照，不跨分区对齐词典编号。
4. **依证据选择实质结构，以下未注册。** 若同步相位不必要而排序保留收益，可核查同一拍的复极轨迹与主波方向的关系是否主要来自重复停留在某些方向，还是来自相位速度与幅度的共同变化。考虑把跨导联方向相对完整 QRS 轨迹的平行、正交分量分开，不能只换 AE 的主峰、窗口或轴对。若取舍随 QRS 复杂性而改变，可先复盘各导联绝对峰发生在不同时刻的程度，核查边界及低幅度波形，设计保能量、破坏时序或方向的对照。先读 [I](arena/next/repolarization_research.md)、[O](arena/next/coherence_research.md)、[H](arena/next/trajectory_research.md)、[U](arena/round2/tu.md) 的失败边界。若证据更支持另一机制可转向。禁止改选 AEsort、AEskew 或任何旧对照，不拼接旧臂预测，不用真实标签门控，不得仅调惩罚、维数、窗口或换开放输出。
5. **独立提交推送注册并核对远端后才提取新码和训练。** 五外层、十内层各按本分区训练词典及统计重新求解，同折 T、K、P、AC 参照。对 T 宏均差 ≥+0.0010、至少四折提高、最差类均差 ≥−0.0020，MI 和 STTC 整体与两困难组均改善。锁定相对 AC 的进步、MI 及单标 NORM、伴 MI 的 STTC 保护和可证伪的机制判据。仅原始单条波形和一份五输出矩阵。通过与否均复核删减、回退、配对、数值和部署。各阶段提交立即推送并核实，70%–80% 接力。仅记 fit 进展，不宣称独立 Tier 3。
6. 既有工件只用 `results/cache/next_hl/` 分组 fit。入口 `orientation.locked()`、`orientation_fit._inputs()`，仿 `orientation_fit._partition` 构造 stamp 并 `_load`，不重训。新码独立于词典，`orientation_design.load((i,),fold)` 返回全部行，`orientation_design.support(fold)` 为 I 支持。列序 T 1895、F 408、Z 408、AC 960、新块 1584/792/0、Irel 639。Z 禁 MI，AC 仅 MI，新块与 Irel 后 288 仅 STTC、HYP。S 在前 A 在后。I 缺拍与旧 AC 缺窗独立。摘要绑定源码，勿改旧脚本和工件。公开复核见 tests/test_next_orientation_release.py、test_next_orientation_verify.py、test_next_orientation_overlap.py。

### Gen-15 已执行的历史队列

1. 依次完整读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实独立交接父提交、远端、上下文监控、封存清单 SHA 和领取凭据。再读[分组规程](arena/next/preregister.md)、[复现手册](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[V 注册](arena/next/enrichment_preregister.md)、[AC 注册](arena/next/cross_preregister.md)、[裁决](arena/next/cross_research.md)、[敏感性](arena/next/cross_sensitivity.md)、[四格](arena/next/ac_pairs.md)、[固定阳性](arena/next/ac_matched.md)、[分差](arena/next/ac_margins.md)、[来源](arena/next/ac_origin.md)、[AD 注册](arena/next/conditional_preregister.md)和[裁决](arena/next/conditional_research.md)。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅限分组 fit**。禁止 P、V、AA、AB、AC、AD 进入 dev。K 的 Fold 9 验收已结束，不能重跑、恢复、改检查点或依其结果调参。禁止重开、重测、访问 Fold 10 记录或归档、使用终测反馈、外部预测与关键点。
2. **复盘 AD 只在部分阴性上获益。** 先用[同对](arena/next/conditional_cases.json)和[交集](arena/next/conditional_overlap.json)，以 AC 为起点。仅 MI 对无 NORM 异常中，ADmean 与 ADcov 都同翻的净 −372 对，其中带 HYP 净 −175。换到单标 NORM 两臂同翻净 +1,001。进一步查 ADshift、ADnoD 是否也在同对方向一致，按阴性是否有 STTC、CD 交叉分层，按相同阳性、同折 AC 起始分差匹配共同正确与共同错误。注意后者单标 NORM 组使用所有 MI 阳性。按半同分、折内分母、共享端点处理，不重复现有总账和简单删折。核查第 1、3 折的 HYP 逆序来源。
3. **核查共同改变和非 MI 瓶颈。** AD 两个单来源删减均保留半份交叉能量，无法直接推断均值或波动对上述交集负责。按训练分区固定头拆 AC 与 AD 各自交叉项、D、旧列重拟合和先开方再归一化的改变，核对同对上的实测分差、两项相消和支持。不跨词典对齐编号。另一支可独立查 AC 的非 MI 瓶颈，尤其是伴 MI 的 STTC，AC 与 AD 原分相同，对 P 折均仅改善 0.00010603 且第 3 折反退。先复查 Irel、K、Vraw 的原始观测、STTC 允许的 Irel 后 288 列与 F、Z 的贡献，寻找同折形态近似但原分排错的阳性和阴性。仅用 fit，不借用 K dev。
4. **根据证据选择真正新结构，以下未注册。** 若局部轴间关系主要缺少稳定的跨拍支持，可审计同一分量的共同波动有多少来自拍内、多少来自拍间均值变化，用保边际、破坏拍归属和等能量对照。若 MI 的增量空间很小，优先按非 MI 复盘检验复极时段同一分量内多个导联或主轴间的关系，特别是相对于同拍主波方向的变化，需先检查 [I](arena/next/repolarization_research.md)、[O](arena/next/coherence_research.md) 与历史 U 的失败边界。不能只换窗、轴对、分组、秩、惩罚、开放旧列或改选任何对照。不得拼接旧臂预测或以真实标签门控。也可按证据决定其他方向。
5. **先独立提交推送注册并核对远端，才可提取新码和训练。** 五外层、十内层按各自训练集词典及统计重新求解，T、K、P、AC 同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、最差类均差 ≥−0.0020，MI 和 STTC 整体与两困难组均改善。事前锁定相对 AC 的进步、MI 及单标 NORM、伴 MI 的 STTC 保护与可证伪的机制条件。仅原始单条波形和单一五输出矩阵。无论通过与否都要复核删减回退、配对、数值和部署。阶段提交立即推送并核实远端，70%–80% 接力。仅记 fit 研究进展，不宣称独立 Tier 3。
6. 既有工件只用 `results/cache/next_hl/` 的分组 fit。入口 `conditional.locked()`、`conditional_fit._inputs()`，仿 `conditional_fit._partition` 生成 ids、old、blocks、stamp 后调 `conditional_fit._load(held,stamp)`，不重训。外折用 `conditional_design.read((i,),fold,outer_only=True)`，全分区用 `conditional_design.load(held,fold)`。AC 同理，见 `scripts/next_hl/ac_margins.py`。列序 T 1895、F 408、Z 408、新块、Irel 639。MI 禁 Z，新块仅 MI。AD 新块为 D 384、U 576、V 576，ADmean 与 ADcov 只留 D 加 U 或 V，ADnoD 只留 U 和 V。26 条无支持。旧脚本和工件绑定摘要，勿改。公开检查 `tests/test_next_conditional_release.py`、`tests/test_next_conditional_verify.py` 和 `tests/test_next_conditional_overlap.py`。

### Gen-14 已执行的历史队列

1. 立即依次完整读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md，核对交接父提交、远端、监控脚本、封存清单 SHA 和领取凭据。再读[分组规程](arena/next/preregister.md)、[复现手册](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[P 裁决](arena/next/occupancy_research.md)、[V 注册](arena/next/enrichment_preregister.md)、[AB 注册](arena/next/direction_preregister.md)、[同对](arena/next/ab_pairs.md)、[分差](arena/next/ab_margins.md)、[轴间差异](arena/next/ab_axes.md)、[近邻](arena/next/ab_neighbors.md)、[AC 注册](arena/next/cross_preregister.md)、[裁决](arena/next/cross_research.md)及[敏感性](arena/next/cross_sensitivity.md)。用户要求继续所有进度，纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。**仅限分组 fit。AC 的晋级不授权 dev。** P、V、AA、AB、AC 禁入 dev。K 的 Fold 9 已验收结束，不重跑、恢复、改检查点或依其结果调参。禁止重开、重测、访问 Fold 10 记录或归档、使用终测反馈、外部预测或关键点。
2. **先区分 AC 两块的共同收益、取舍和回退。** 从 ACoff 出发按[公开位图](arena/next/cross_cases.json)核对 ACdiag、ACcross、AC 四格。对整体 MI、仅 MI、单标 NORM、带 HYP 阴性、伴异常 MI 对无 NORM 无 HYP 阴性，核查交叉项单独、合用才修复及二者共同损失的同对交集。对照 ACshift、ACabs 和 ACrms。删交叉项整体 MI 净损失 9,772 对，删对角净损失 1,598 对却在单标 NORM 净修复 224 对。定位这些损益是否为同阳性的取舍，按阴性类型和起始分差匹配共同正确与共同错误。区分折内分母、合计净数、半同分和共享端点。不要只重复已做的删一敏感性。
3. **检查交叉矩携带了什么。** 固定既有头，按训练分区复算对角项、四个主轴组交叉项与旧列重拟合的原分变化，尤其是 ACdiag 在第 2 折整体 MI 领先、去第 1 折 AC 对 ACoff 单标 NORM 反向。相对词典中心的交叉矩含本记录内条件均值乘积，也含扣除该均值后的共同波动。可先以原波形复核恒等式、支持与分差，不重训或另选对照，不跨词典对齐分量编号。留意极小后验和不足一格的分量，不能用临床因果解释。固定头分解和删除重拟合分开记账。
4. **依据证据选实质新结构，以下尚未注册。** 若局部均值和剩余共同波动确有不同取舍，可分开后验加权的一阶偏离乘积与中心化的轴间波动，预定稳定的小占用回退、同边际破坏同格对应及等规模对照，排除重复列改变惩罚。也可先核查非 MI 的独立瓶颈，伴 MI 的 STTC 对 P 折均只改善 0.00010603，第 3 折反退，AC 相对此前 ABoff 没有改变该输出。若另有更强证据，依复盘决定。禁止只扫描轴对、移位、分组大小、窗口、秩或惩罚，不改选 ACraw、ACcross、ACdiag、ABpool、ABs 等任何旧对照，不拼旧臂或用真实标签门控。
5. **独立提交推送注册并核实远端后才提取新码和训练。** 五外层十内层各用自己的训练词典及统计量，同折 T、K、P、AC 参照。对 T 宏均差 ≥+0.0010、至少四折提高、最差类均差 ≥−0.0020，MI 和 STTC 整体与两困难组均改善。事前锁定相对新胜者 AC 的进步条件、MI 及单标 NORM 保护、伴 MI 的 STTC 保护和可证伪机制条件。单条原始波形、单一五输出矩阵。通过与否均核查删减、回退、配对、数值及部署。每次阶段提交立即推送，按 70%–80% 协议接力。只能记为 fit 进展，不得宣称独立 Tier 3。
6. 既有工件限 `results/cache/next_hl/` 分组 fit。使用 `cross.locked()`、`cross_fit._inputs()`，仿 `cross_fit._partition` 的 ids、old、blocks、stamp 调 `cross_fit._load(held,stamp)`，无需重训。外折用 `cross_design.read((i,),fold,outer_only=True)`，完整分区用 `cross_design.load(held,fold)`。顺序 T 1895、F 408、Z 408、新块 960/384/576/0、Irel 639。Z 禁 MI，AC 新块仅 MI，完整臂 D 384 后接 C 576。无支持 26 条。摘要绑定源码，勿改旧脚本与工件。公开复核用 `tests/test_next_cross_release.py`、`tests/test_next_cross_verify.py` 和 `tests/test_next_cross_sensitivity.py`。

### Gen-13 已执行的历史队列

1. 依次完整阅读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md，核对交接父提交、远端、上下文监控、封存清单 SHA 与领取凭据。读[分组规程](arena/next/preregister.md)、[复现说明](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[P 裁决](arena/next/occupancy_research.md)、[V 注册](arena/next/enrichment_preregister.md)、[AA 裁决](arena/next/subspace_research.md)、[同对](arena/next/aa_endpoints.md)、[固定阳性](arena/next/aa_matched.md)、[扰动](arena/next/aa_impact.md)、[AB 注册](arena/next/direction_preregister.md)与[AB 裁决](arena/next/direction_research.md)。积极派发 gpt-6.3-astra xhigh 原生子代理。用户要求继续纯 HL 冲击 Tier 3。全程仅用分组 fit，P、V、AA、AB 禁止进入 dev。K 的 Fold 9 验收已结束，禁止重跑、恢复、改检查点或依其结果调参。禁止重开、重测、读取 Fold 10 记录或归档、使用终测反馈、外部预测与关键点。
2. **先查哪些 MI 对真正需要方向。** 以 ABoff 为共同起点，利用[公开配对位图](arena/next/direction_cases.json)复算 AB、ABs、ABpool、ABabs 的独有和共同修复、新增与保留。先分仅 MI 和伴异常的 MI，再分单标 NORM、带 HYP 的无 NORM 异常、其余无 NORM 异常、混标 NORM 阴性。保持半同分及折内分母。特别检查 AB 对 ABoff 在仅 MI 净修复 1,428 对而单标 NORM 净新增 1,604 对的取舍。ABs 对 AB 净多修复的 1,077 个整体 MI 对和 ABpool 的 1,260 个是否为同一批。区分删占用、删方向、共同扰动和独有信息。核实带 HYP 阴性折均改善但合计净新增 10 对的敏感性，不将配对当独立样本。
3. **分开占用、散布和旧列抵消。** 用同格现有系数复算 ABq、ABs、AB、ABoff 四格相对关闭的原分与同对交互，查 F、原 Fisher 和形态项的抵消。对照 ABpool、ABabs 的 Q 与 S 项。按旧头固定分解和按删块重拟合结果分开记账。AB 与 ABmean 编码内积折均 0.99194，ABalt 为 −0.06167，前者只相差 530 对净修复。查方向相近、排序相反时的近分正确与共同错。用各自训练分区尺度和同折近邻，不能跨词典对齐同号分量。
4. **按证据选实质新结构，以下未注册。** 若同一格的局部散布比时间方向更能解释共同修复，查词典对角二阶是否丢掉同一分量内多轴残差的共同偏离。可检验去掉对角的条件交叉矩、或相对全段的局部轴间关系，并以同样轴边际、打破同格对应的确定性对照区分相关和幅度。先读旧 F4、S、O 边界，控制列数、算力和稀疏支持。若取舍主要由旧形态与有界响应抵消解释，优先依证据另选机制。不得改选 ABpool、ABs、ABabs、AAperm、AAmi0、AAhalf、Vraw、Pwhole 等任何旧对照，不扫描移位、秩、窗口或惩罚。不能只换方向符号、拼旧臂或用真实标签门控。
5. **单独注册、提交推送并核实远端后才提取新码和训练。** 五外层和十内层各用自己的训练词典和训练统计量，T、K、P 作同折参照。对 T 宏均差 ≥+0.0010、至少四折提高、最差类均差 ≥−0.0020，MI 和 STTC 整体与两困难组均改善。事前锁定对 P 的进步、MI 及单标 NORM 保护和可证伪的机制条件。单条原始波形、单一五输出矩阵。通过与否均复核删减、回退、配对、数值和部署。阶段提交立即推送。只能记为 fit 进展。按 70%–80% 协议接力。
6. 只读 `results/cache/next_hl/` 的分组 fit 工件。用 `direction.locked()`、`direction_fit._inputs()` 及 `direction_fit._partition` 中构造 old 和 stamp 的步骤调用 `direction_fit._load(held,stamp)`，无需重训。单折新列可用 `direction_design.read((i,),fold,outer_only=True)`，完整分区用 `direction_design.load(held,fold)`。列序 T 1895、F 408、Z 408、本轮 408/24/384/0、Irel 639。Z 禁 MI，方向块仅 MI 可见。缺窗 26 条。缓存摘要绑定脚本，禁止修改旧源码和旧工件。公开登记和报告可用 `tests/test_next_direction_release.py`、`tests/test_next_direction_verify.py` 复核。

### Gen-12 已执行的历史队列

1. 依次完整阅读 AGENTS.md、本文件、PLAN.md、skills/explore-ecg-policy/SKILL.md，核对交接父提交、远端、监控、封存清单 SHA 和领取凭据。读[分组规程](arena/next/preregister.md)、[复现说明](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[P 裁决](arena/next/occupancy_research.md)、[V 注册](arena/next/enrichment_preregister.md)、[分量支持](arena/next/v_support.md)、[分差](arena/next/v_margins.md)、[岭投影](arena/next/v_projection.md)、[AA 注册](arena/next/subspace_preregister.md)、[裁决](arena/next/subspace_research.md)和[错配复算](arena/next/subspace_tie.md)。积极派发 gpt-6.3-astra xhigh 原生子代理。用户要求继续纯 HL 冲击 Tier 3。仅用分组 fit，P、V、AA 禁止进入 dev。K 的 Fold 9 验收已结束，不重跑、恢复、改检查点或依其结果调参。Fold 10 唯一终测已消耗，严禁重开、重测、读取终测记录或归档、使用终测反馈、外部预测和关键点。
2. **先在 fit 查 AA 与 AAperm 为什么近乎打平。** 从相同的 AAmi0 起点，按[公开位图](arena/next/subspace_cases.json)复算仅 AA 与仅 AAperm 修复、引入、共同错和近分正确。已核对过删一折和计数，不要只重复该表。将 MI 负例的单标 NORM、带 HYP 的异常阴性、其余异常阴性分开，另分仅 MI 与伴异常的阳性。重点解释单标 NORM 净领先 470 对、仅 MI 对带 HYP 净落后 98 对是否为同批阳性的取舍。对两臂的端点按净得失计数，核对折内分母及固定头逐条删除的敏感性。保持半同分，不把配对当作独立样本。
3. **区分列数和实际扰动。** 每分区核验 AA、AAhalf、AAperm、AAlow 的基对训练 Z 的投影方差、共享比例及有效秩，用既有头相对 AAmi0 的新列分数和旧列抵消重算训练与留出的增量。AA 与 AAperm 都是 24 维，但相对关闭的翻转数差异很大。可比对训练分区内的预测能量、旧形态与 Fisher 的冗余、同折近邻和上述同对分差。不要跨词典对齐编号。若错配也保留明显共享方向，不能将它视作随机噪声。AAhalf 不是晋级备选。
4. **根据证据另选实质结构。** 不再扫描秩、移位或 λ，不改选 AAperm、AAmi0、AAhalf、Vraw、Vcat、Vfull、Pwhole 等旧对照。若结果主要由可用信号的强弱解释，可检验保留同一分量内原矩差的稳定时间位置或相位次序，例如早期与晚期残差在同一拍的有向对比，保持同样格数与边际的破坏顺序对照。先读历史 U、G、H、O 的失效边界，不复制分时相拼接、错拍或单纯乘积。若同对证据更支持其他机制，优先用证据决定。这些方向尚未注册。
5. **独立提交推送并核对远端注册后才提取新码及训练。** 继续五外层、十内层独立重拟合，同折 T、K、P 对照。对 T 宏均差 ≥+0.0010、至少四折提高、最差类均差 ≥−0.0020，MI 和 STTC 两整体及两困难组均改善。事前锁定对 P 的进步、MI 保护及可证伪机制条件。只用原始单条波形和一个五输出矩阵，不拼旧臂、不用真实标签门控。复核删减、回退、配对、数值与部署。所有工作仅作 fit 研究，阶段提交立即推送，按 70%–80% 协议接力。
6. 分区工件仅限 `results/cache/next_hl/` 的分组 fit，入口 `constraint.audited_inputs(False)`、`occupancy.locked()`、`enrichment.locked()`、`subspace.locked()`。用 `subspace_fit._features(held,fold)` 返回 t、f、z、missing，h 为 Irel。按该脚本 `_partition` 的 ids 与 signature 调 `_load`，可核对网格头、基和训练摘要，无需重训。原单位列序 T 1895、F 408、Z 408、Irel 639。AAmi0 仅将 MI 的 Z 关闭。26 条无支持 F、Z 全零。勿改旧脚本或私有工件，摘要绑定源码。公开复核用 `tests/test_next_subspace_release.py` 和 `tests/test_next_subspace_tie.py`。

### Gen-11 已执行的历史队列

1. 依次完整阅读 AGENTS.md、HANDOFF.md、PLAN.md、skills/explore-ecg-policy/SKILL.md。核实交接父提交、远端、上下文脚本、封存清单 SHA 和领取凭据。读[分组规程](arena/next/preregister.md)、[复现说明](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[P 裁决](arena/next/occupancy_research.md)、[MI 四格](arena/next/p_cells.md)、[分差](arena/next/p_margins.md)、[背景](arena/next/p_background.md)、[近邻](arena/next/p_neighbors.md)、[V 注册](arena/next/enrichment_preregister.md)、[裁决](arena/next/enrichment_research.md)与[交叉分解](arena/next/enrichment_effects.md)。积极派发 gpt-6.3-astra xhigh 原生子代理。继续纯 HL，所有工作只用分组 fit。禁止 P、V 进入 dev，禁止重跑或恢复 K 的 Fold 9 验收、动检查点或根据开发结果调参。禁止重开、重测、读取 Fold 10 或终测归档、使用终测反馈、外部预测与关键点。
2. **先复盘相对 Vfull 的同一批 MI 逆序。** 仅 MI 对其他异常在加 R、加 D、合用三种情况下均五折退步，合用净新增 2,760 对。按[已公开位图](arena/next/enrichment_cases.json)和半同分约定，重建仅 D 与合用同翻的净新增 1,339 对、仅合用翻的 890 对，保留已修复及始终错误作比较。分开全段 F、新 R 与 D、原 T 和 Irel 重拟合的原分变化。查两端同一分量两侧格数、低占用与高支持轴、异常阴性伴 STTC/CD/HYP 的交集。不能跨词典比较分量编号。观察这些损失是否集中在稀疏分量，或是对新列的旧列抵消不同。与单标 NORM、伴 MI 的 STTC 和无 STTC 的 HYP 做同口径保护检查。核查 Vraw 和 Vcat 的同对变化为何不同，不得将它们改选。
3. **根据复盘选择实质结构，以下尚未注册。** 若损失来自两侧不共享分量，考虑把一侧缺少支持的波形基元与两侧都支持的条件差明确分开，设计等宽错误配对、删共同块或删独有块的反事实。若主要来自与旧列的冗余，先分解已有列与新量在各训练分区内共享和独有的分差，再检验可复现的解析约束，避免简单调整正则或等距换基。若证据不支持两者，可按错误类型检查全段 Fisher 对不同时间区域的取舍。不要重新组合旧预测、用真实标签门控或改选 Pwhole、Pshift、Vraw、Vcat、Vfull、O、Kall。
4. **先独立注册、推送和核对远端再提取新码及训练。** 五外层和十内层分别重拟合，T、K、P 作同折参照。保留对 T 五折宏增益 ≥+0.0010、至少四折为正、最差类均差 ≥−0.0020，MI 和 STTC 整体及两困难组均改善。事前锁定对 P 的进步条件、整体 MI 和仅 MI 保护线及机制对照。只有一个原始波形输入和一个五输出矩阵。复核同对修复、新增、删减、回退、数值和部署。独立 Tier 3 仍不能确认。各阶段立即推送，按 70%–80% 协议交接。
5. 分区工件仅限 `results/cache/next_hl/` 的分组 fit。用 `constraint.audited_inputs(False)`、`constraint.published()`、`occupancy.locked()`、`enrichment.locked()` 核查。用 `p_shards.read((i,),fold,outer_only=True)` 读取各留出行，`p_shards.background` 还原补集。用 `enrichment_design.load(held,fold)` 从 P 未归一化矩重建八臂。V 单头列序 T 1895、F 408、R 24、D 384、Irel 639，少于五拍新增列全零。O、P 的摘要绑定源码，勿改旧脚本、观测或缓存。公开表可用 `tests/test_next_enrichment_release.py` 和 `tests/test_next_enrichment_effects.py` 复核。不要把重跑旧臂当作新实验。

### Gen-10 已执行的历史队列

1. 按 AGENTS.md 指定顺序完整读四份启动文件，核实独立交接的父提交、远端、上下文脚本、封存清单 SHA 和领取凭据。读[分组规程](arena/next/preregister.md)、[复现说明](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[O 裁决](arena/next/coherence_research.md)、[分量核查](arena/next/energy_mass.md)、[同一批近邻](arena/next/energy_neighbors.md)、[P 注册](arena/next/occupancy_preregister.md)、[P 裁决](arena/next/occupancy_research.md)及[敏感性](arena/next/occupancy_sensitivity.md)。用户要求继续推进纯 HL 冲击 Tier 3。积极派发指定 gpt-6.3-astra xhigh 原生子代理。只用 fit。P 注册明确不接触 dev。不可重跑或恢复 K 的 Fold 9 验收、动检查点或用其结果调参。禁止重开或读取 Fold 10、终测归档、使用终测反馈、外部预测与关键点。
2. **先复盘 P 整体 MI 与仅 MI 方向为何不同。** 在原五外折内把 MI 阳性按是否伴其他异常拆开，阴性按 NORM 与其他异常再分，两侧交叉分解 P 对 K 和 T 的全部 MI 修复、新错和各格对总体 AUROC 的贡献。核对各格合计严格还原总差，保留折内分母。定位仅 MI 对异常阴性净修复 762 对而整体 MI 均差 −0.00003720 的来源。分开 Q、S、新旧列重拟合分差，可参照 [O 复盘](arena/next/energy_margins.md)，核对 Pscatter、Pmass 和 Pwhole 的同对变化。关注伴 MI 的 STTC 排序和无 STTC 的 HYP 漏报，不用真实伴随标签做推理门控。
3. **再检验全段和局部到底多大程度共享信息。** P 与 Pwhole 宏均差只有 +0.00000275，不要以任一臂胜负断定特定时相有效。用同一分区词典，复算所选窗及其余格的占用和中心化二阶，先验证按格数加权还原全段未归一化矩。核查同折近邻及错对上的局部与背景差、覆盖率和 Pshift 真实重合率。P 的加权格数和归一化会丢失什么，先用 fit 证据决定。分量编号不可跨词典对应。若不支持局部与背景分解，可改从当前共同错误审计其他共享假设。
4. **一个尚未注册的新方向**是以记录内窗外分布为背景，对照同一分量在窗内外的相对富集与条件散布，同时保留全段共同信息。需要同维、同采样量错位和删去相对量的反事实对照，明确小占用、空补集和缺拍的确定性回退。用简单拼接、等距重排或重复旧列检查正则效应。不得只调 λ、改选 Pwhole、Pshift、Pscatter、O 系列或 Kall，也不得把旧臂预测拼入新头。若另有更强证据，可以选择其他实质结构。
5. **仅在独立注册提交、推送并核对远端后开始新提取和训练。** 五外层、十内层分别重拟合，T、K、P 同折作参照。保留对 T 的五折宏增益 ≥+0.0010、至少四折为正、最差类均差 ≥−0.0020，MI 与 STTC 整体和两个困难组均改善。预先锁定相对 P 的进步与机制条件，防止整体 MI 继续倒退，复核删减、配对、回退、数值与部署。原始单条波形、单个五输出矩阵。仅记为 fit 研究进展，不能据此确认独立 Tier 3。各阶段立即推送，按 70%–80% 协议交接。
6. 工件只取本地 `results/cache/next_hl/` 的分组 fit。可用 `constraint.audited_inputs(False)`、`constraint.published()`、`occupancy.locked()`、`occupancy_design.load(held,fold,t=None)`、`occupancy_design.support(fold)`。私有 `occupancy_observations` 分片含未归一化的同窗、全段、错位 Q 和 S 以及同窗 M。注意不足五拍时这三套新增量均置零，不能拿零值当真实全段矩。需独立核对 manifest、分片摘要与顺序，不修改既有提取代码或缓存，摘要绑定源码。公开 P 表用 `tests/test_next_occupancy_release.py` 复核。不要加载全 fit 重拟合、开发缓存或直接重跑 P 当作新实验。

### Gen-9 已执行的历史队列

1. 按 AGENTS.md 完整读四份指定文件，核对独立交接提交的父提交、远端、上下文监控、封存清单 SHA 和领取凭据。用户要求继续纯 HL 冲击 Tier 3，积极派发 gpt-6.3-astra xhigh 原生子代理。先读[分组规程](arena/next/preregister.md)、[复现手册](arena/next/reproduce.md)、[K 注册](arena/next/constraint_preregister.md)、[分差](arena/next/fisher_pairs.md)、[近邻](arena/next/fisher_neighbors.md)、[重复性](arena/next/fisher_repeat.md)、[O 注册](arena/next/coherence_preregister.md)与[裁决](arena/next/coherence_research.md)。只用 fit。严禁重跑或恢复 K 的 Fold 9 验收、动检查点或依其结果调参。禁止重新领取、读取或重测 Fold 10、读终测归档、使用终测反馈、外部预测或关键点。
2. **先解释为何不做拍间配对也能改善。** 复盘 O、Oshift、Oenergy、Ocommon 对 K 及彼此的同对修复、独有修复和共同新增逆序，重点是仅 MI、伴 MI 的 STTC 和无 STTC 的 HYP，并查 O 的宏均差为何由 CD、HYP 贡献较大。不同方案各找回 9 条 HYP 不等于同一批记录。可用各折内 K 配对原分及训练分区标准化的稳定近邻，把 O 的新码分差与重拟合后的旧列变动分开，不能把这种分解当删列因果。不得跨分区比较同号 GMM 分量。
3. **优先核查能量与分量占用的混合，尚未预注册。** F1 在全段 980 格汇总 q[(z−μ)²/σ²−1]，O 的窗内 M 则为 mean(q(z−μ)²/σ²)。同窗下 M 等于中心化二阶量加每分量的平均后验质量，后者对该分量 16 个主轴相同。还存在全段和有效拍截窗、联合与单独归一化的差别。先在 fit 核对恒等式、分量占用和近邻差异，再决定是否把占用与中心化二阶分离，将同窗、全段和等规模错位对照纳入预注册。要区分仅改变采样与增加新信息，避免把正则下重复一列的效应误读为机制。若证据不支持，可另行检验训练折内形态与二阶残差的共享和独有信息。以上均为待验证方向，禁止事后改选 O、Oenergy、Oshift、Kall 或仅换 λ。
4. 真正新结构须先单独提交注册、推送并核对远端，再提取和训练。所有 15 个训练分区重新求解，T、K 同折参照。相对 T 宏均差 ≥+0.0010、至少四折为正、最差类均差 ≥−0.0020，MI 和 STTC 两整体及两个困难组都改善。事前锁定对 K 的进步和机制判据，核查删减、配对、回退、部署。单条波形和单一五输出矩阵，不拼 OOF，不用真实标签门控，不以 fit 代替独立 Tier 3。每阶段提交立即推送，70%–80% 按协议交接。
5. 仅从本地 `results/cache/next_hl/` 读取 fit 私有工件。`constraint.audited_inputs(False)`、`constraint.published()`、`coherence.locked()`、`coherence_design.load(held, fold)` 供核验使用。O 的私有 `coherence_observations` 按分区存 M、C、R 和两种错位的 C、R，未存 q。只用原训练分区词典和 fit 波形就能复算。不要改既有提取脚本及观测文件，摘要绑定源码。不得用全 fit 工件作折外输入。[O 公开登记](arena/next/coherence_lineage.csv)可由公开汇总独立重建。

### Gen-8 已执行的历史队列

1. 依 AGENTS.md 完整读四份文件并核实 Git、独立交接提交的父提交、远端、监控和封存清单摘要及领取凭据。用户要求持续推进纯 HL，积极派发 gpt-6.3-astra xhigh 原生子代理。先读[分组规程](arena/next/preregister.md)、[复现手册](arena/next/reproduce.md)、[J/K](arena/next/constraint_preregister.md)、[K 的 fit 复盘](arena/next/k_review.md)、[M](arena/next/morphology_research.md)、[N](arena/next/voltage_research.md)及各自注册。M、N 已完成，不重跑当作新结构。K 的 Fold 9 验收已关闭，绝不执行 constraint_dev run 或 resume、不动检查点、不依其结果调参。禁止重新领取、重测、打开 Fold 10 记录或归档、使用终测结论做开发。不得用神经网络或外部预测。
2. **先查 fit 共同逆序中仍缺什么信息。** 两轮 HYP 约束或乘积都未挽回 43 条原始新增漏报，且无 STTC 的 HYP 在 J 与 K 仍共错 211,953 对。反向检查原有 Fisher 码的作用。按 `policies/candidates/F1` 的实际源码核实 PCA、GMM 的编码与标准化顺序，分开一阶、二阶残差，检查 HYP、STTC 与 MI 的修复、新增及共同错对。各分区词典不同，不能直接跨折比较相同分量编号。匹配近邻仍应在外折同组内，标准化仅用相应训练分区。J 换 K 后原 T 的惩罚改变，多个块的拟合系数一起变化，不能将分解当成删列因果证据。
3. **用证据选一项真正改变表示的假设，以下尚未注册。** 可以检查现有 Fisher 汇聚是否把相似局部波形在不同心动时相、相邻拍或不同导联分布的差异抹平。先读历史 U 和 U_block 的失败，避免照搬分时相码。例子是对同一记录的局部描述量，比较可复现的拍间共同部分与偏离该部分的残差，用保边际的错拍配对、去残差和同规模非同步对照区分拍间对应的价值。另一方向是区分原 Fisher 码、形态及 Hloop 的共享成分和各自独有的残差，必须有训练分区内的实质约束与等规模错位验证。不要只调整 λ、再换电压乘积或改选旧对照。根据 fit 复盘可换更有依据的检验。
4. 按原规程先单独提交、推送注册并核实远端，再对 15 个分区重新求解。完整 T、K 均作参照。坚持对 T 五折宏增益 ≥0.0010、至少四折为正、各类均差 ≥−0.0020、MI 和 STTC 整体与两个困难组都改善，事先锁定相对 K 的进步和机制条件。用一个原始波形到一个五输出矩阵，不拼 OOF，不用真实伴随标签门控。过线与否均要复核配对修复、回退、部署和删减，严格限制 dev。不得宣称已拿到新的独立 Tier 3 成绩。阶段提交立即推送，70%–80% 按协议交接。
5. 只读 fit 的 `results/cache/next_hl/` 中原始波形、分组、分区词典、分片、网格与外折结果。用 `constraint.audited_inputs(False)`、`constraint.published()`、`morphology.locked()`、`voltage.locked()` 等核对。禁用全 fit 的词典、全 fit 重拟合工件或开发缓存作外折输入。M、N 的逐条变化和全格审计留在私有目录。[M 登记](arena/next/morphology_lineage.csv)和 [N 登记](arena/next/voltage_lineage.csv)可单凭公开汇总重建，CPU 耗时不能跨批次简单比较。

### Gen-7 已执行的历史队列

1. 遵守 AGENTS.md 顺序完整读四份指定文件，核实独立交接提交父提交、远端 main、监控、封存清单 SHA 和领取凭据。继续用户要求的纯 HL 研究，积极派发 gpt-6.3-astra xhigh 原生子代理。先读[分组规程](arena/next/preregister.md)、[复现步骤](arena/next/reproduce.md)、[J/K](arena/next/constraint_research.md)和[L](arena/next/spatial_research.md)及各自预注册。不得读取 Fold 10、终测归档或外部预测，不用终测结果开发。
2. **K 与删减的 Fold 9 验收已结束。** 不运行 `constraint_dev run` 或 `resume`，不删改检查点或对 Kall、L 补测。禁止依据这次 dev 调参、扩网格或更换胜者。用 `scripts.next_hl.constraint_release` 只核对公开汇总。分组登记为 [J/K](arena/next/constraint_lineage.csv)及[L](arena/next/spatial_lineage.csv)。历史 `arena/lineage.csv` 的 fit 条件留一及整集 P95 和本轮口径不同。本轮开发登记单列。
3. **先在 fit 定位收益来源，以下设想尚未注册。** K 相对 J 在全部外折都选 (10,10)，两者只在 STTC、HYP 的 T 列惩罚有差异。建议用现有原分、原单位系数及训练折均值，按旧 T 的形态 583、Fisher 768、有界奇偶 272+272、Hloop 351、r 144 和 qr 144 拆解同对修复与新增的分差，重点检查 HYP 伴 CD、无 STTC 及伴 MI 的 STTC。匹配近邻时只用训练分区标准化，在折内配对。探究为何 HYP 阈值漏报增加而排序改善。不能把这种描述性分解当作删列的因果效应。
4. 在新目录或新文件中提出实质不同的可证伪结构。例如检验同一原始形态与它的有界奇偶变换是否在所有输出上都需要独立系数。按第 3 步证据选择一组有明确方向的硬约束或训练折内正交分解，设置等规模错位对照、全开和去块版。不要只换 λ、改选 Kall 或继续试相似的邻导压缩。先注册推送并核对远端，再对原五个外层、十个内层重新求解。完整 T 和 K 都作参照。主赛道仍是单一波形到单一五输出矩阵，禁止拼接 OOF 或真实伴随标签门控。
5. 本机 `results/cache/next_hl/` 有 fit 的原始波形、折分、分区词典、观测、网格、外折头及各阶段私有审计。只取与 fit 验证相关的文件。可用 `constraint.audited_inputs(False)`、`constraint.published()`、`spatial.locked()` 及相应 replay 检查。不要把全 fit 重拟合工件作为外折输入。维持原分五折对 T 至少 +0.0010、至少四折为正、最差类均差 ≥−0.0020、MI 和 STTC 整体及两困难组改善。要检验新进展还须事前规定与 K 的比较和目标机制证据。优先在 fit 完成结构归因、回退和压缩核查，严格限制 dev。不得宣称已取得新的独立 Tier 3 终测。每阶段提交立即推送，在 70%–80% 依协议接力。

### Gen-6 已执行的历史队列

1. 按 AGENTS.md 顺序完整阅读四份文件，再读 [分组规程](arena/next/preregister.md)、[复现手册](arena/next/reproduce.md)、[G](arena/next/order_research.md)、[H](arena/next/trajectory_research.md)、[I 注册](arena/next/repolarization_preregister.md)与 [I 的取舍](arena/next/repolarization_research.md)。核实独立交接提交的父提交、远端、上下文脚本和封存清单摘要与领取凭据，不打开 Fold 10 记录、归档、神经网络预测或其他外部输出。用户要求继续推进。积极派发指定配置子代理，各阶段提交立即推送。
2. **先审计共享假设，再另行注册。** 现有五输出岭头给所有类别相同的特征集合和惩罚。Irel 主要改善 HYP、STTC，却破坏 MI，Isort 的相位位置对照几乎达到宏均差要求。建议先用既有折外结果和训练折内观测，分解 Irel 相对 Hloop 的改对与改错，区分旧列权重变化和新复极列的贡献，重点看伴 MI 的 STTC 以及仅 MI 困难组。可检查 HYP 伴 CD、无 STTC 两组判断新收益来自哪里。不得从历史终测或新 dev 反馈设计候选。
3. **优先检验输出特异的观测约束，尚未预注册。** 可在一个共同设计矩阵和一份系数矩阵内，解析约束复极交互只进入指定输出，保留其余输出共享的 QRS 观测。对照相同规模但不同输出的约束、全输出开放和全部禁用。精确定义允许哪些列、原分方向、干预对照、内层选参、校准、目标组、删减及淘汰条件。先提交推送注册并核对远端，再对 15 个训练分区实际重拟合。禁止拼接各臂已选的 OOF 分数、外部投票或以真实标签门控。不可用改名或事后改选 Isort 代替新结构。
4. 本机 `results/cache/next_hl/` 有分组索引、fit 波形、词典、观测、分块、网格和折外模型。用 `nested.verify_inputs()`、`observe.verify_raw()`、`c_cube.locked_rows()`、`repolarization.additions()` 与 `repolarization._published()` 校验。Irel 的 639 列含完整 Hloop 的 351 列、Iwave 144 列和同拍有符号乘积 144 列，T 的 1,895 列按分区另取。不得借用历史全 fit 观测或词典作为分区输入。新产物单独命名，不覆盖前轮。公开表见 [G](arena/next/order_lineage.csv)、[H](arena/next/trajectory_lineage.csv)、[I](arena/next/repolarization_lineage.csv)。
5. 继续按原分五折宏增益至少 +0.0010、四折为正、最差类均差 ≥−0.0020 和指定目标组改善判决。至少同时保护 MI、STTC 整体及两困难组。仅在过线后做预定删减与有限 dev 验收。未过则留在 fit 复盘并选择结构性检验。不可宣称新的独立 Tier 3 成绩。按 70%–80% 协议交接。

### Gen-5 已执行的历史队列

1. 按 AGENTS.md 依次完整阅读规定文件，然后读 [患者分组规程](arena/next/preregister.md)、[首轮裁决](arena/next/research.md)、[复现手册](arena/next/reproduce.md)、[八格预注册](arena/next/c_preregister.md)与[八格裁决](arena/next/c_research.md)。核实 Git、独立交接提交、上下文监控、封存摘要和既有领取凭据。禁止打开 Fold 10 记录、归档或历史神经网络输出。用户要继续推进，须实际运行新实验。
2. **先审计共同假设再预注册。** 八格已经拆完，不能重跑当新方向或只调惩罚。优先检验逐拍导联传播次序能否补充 C 中分开汇总的时序、胸前过渡及同步负面积。建议以同一拍邻导早期负向进入和退出时差、稳定方向比例、跨拍顺序可重复性为新观测，对照破坏同拍对应但保留边际量的确定性删减。另可独立检验局部波形变化与整体心拍模板的相对形态，或相位配准后的跨导联轨迹。以上是方向建议，尚未预注册；先用 fit 共同错例与匹配近邻核对假设，记录预测分歧和淘汰条件。等大小正负候选池敏感性检查仍待做。按用户要求继续派发指定配置子代理。
3. **新一轮须先提交推送注册再训练。** 复用原 5 个外层和 10 个内层训练分区、各自独立词典和摘要校验。当前本机 `results/cache/next_hl/` 已有原始 fit、index、dictionaries、observations、blocks、grid、oof。用 `scripts.next_hl.nested.verify_inputs()`、`observe.verify_raw()`、`c_cube.locked_rows()` 检查。按 `nested.run_partition` 与 `finalize` 的分区方式开发独立的新分支，使用新的输出名称，勿覆盖历史结果。不得把全 fit 的固定词典或全量历史观测输入外折。T 与 C 都作同折参照，不能只看局部 MI。按既定线相对 T 至少 +0.0010、四折为正、单类均差不低于 −0.0020，另要求目标组改善。仅过线后按计划做删减和有限 dev 验收；不得把 fit 或 dev 宣称为独立 Tier 3 达标。
4. 若仍未达标，在 fit 内复盘修复保留及新错，按证据选择新的结构性检验。不得将同一批调参反复试探 dev 或改写已封存的 T。阶段性提交立即推送并按 70%–80% 协议接力。

### 4.0 Gen-4 已执行的历史队列

以下四步为接棒时的任务记录，均已按预注册执行。A、B、E 均未晋级，故不做四格合用。MI、CD 困难组的残差条件在五折中均成立，已做 C、D、X 及消融。C 五折均提升，平均 +0.00034446，仍低于 +0.0010。C 的时序与空间归因已完成。历史条件留一、开发集及分组五折分别记账，本文件第 3 节仍保留历史口径。

1. 启动时按顺序完整阅读 `AGENTS.md`、本文件、`PLAN.md`、`skills/explore-ecg-policy/SKILL.md`，再读 [arena/next/plan.md](arena/next/plan.md) 和对应的[排序](arena/next/ranking.md)、[近邻](arena/next/cases.md)、[共同错误](arena/next/overlap.md)证据。核对交接父提交、远端、上下文脚本和已领取状态。后续训练只用 fit，结构裁决和最终阈值限 dev。不得加载终测归档、参考神经网络输出或再次访问 Fold 10。
2. **先做分组与预注册。** 在新目录实现评测层专用的 fit 患者分组五折清单和断言，严格沿用底座官方顺序、过滤、标签摘要和记录数。先筛 fit 再读取记录，患者信息仅用于分组和互斥核验。不要改只读 harness 或已封存 T。把拆分摘要、预定特征、正则网格、内层选参、消融与淘汰条件在训练前提交并推送。只公开汇总与摘要，私有索引、特征和大缓存留在忽略目录。
3. **建立可比的 T 对照并行开发 A、B、E。** 积极派发 `gpt-6.3-astra` / `xhigh` 原生子代理，分目录实现和合成测试。A 分离逐拍电压与传导，B 保留同拍同导联复极关系，E 只改闭式成对排序目标。外层及内层分别以各自训练子集拟合词典及统计量，禁止把已有全 fit 词典或观测矩阵当作外折输入。可在同一训练分区内共享已核验的特征计算。先做资源估计和小规模接线测试，再实际跑患者分组验证。
4. **按预注册裁决并继续后续工作。** 记录目标组净逆序、五折同口径增益、改对和改错、部署开销。按计划触发删减、四格消融、C/D 分支或失败假设复盘，限制 dev 访问。只有满足预定条件的候选才能进入 dev 比较。原 T 的 dev 已超过 0.925，本轮内部目标为 0.930 及稳定增益。不得把开发验证写成新的独立 Tier 3 终测。每次阶段提交立即推送并核对，按 70%–80% 协议接力。

### 4.1 Phase 5 历史结果与只读边界

**下列为历史记录。后续研究禁止打开终测归档、读取 Fold 10 记录或用终测结果开发，旧归档回读说明不再适用于开发任务。**

1. **终测次数已用尽。** [完整 T 封存目录](policies/selected/)与 [fold10.claim](policies/selected/fold10.claim) 必须永久保留。清单文件的 SHA-256 为 `0a45e325d0d217076c1dac72b5f8d4d2c8cb370579c70a2e149847040ba22624`。不可再次执行正式终测，不得通过重建工作树、重封存或其他入口读取测试记录。开发阶段的未领取说明仅为历史记录。
2. **仅回读归档。** 本机 `results/cache/frozen_run/result.npz` 文件的 SHA-256 为 `b06c93dbf7510fa36edae704465887527c8085af075077d7b5da547a3cafa624`。只用 `load_result(expected_digest=...)` 或已核验的 `python -B -m scripts.phase5_analysis` 读回。没有本机缓存时使用公开汇总和 `tests/test_phase5_release.py`。禁止提交数据、逐条概率或临时缓存。
3. **主结果。** T 的 test Macro-AUROC 0.92177233 [0.91423, 0.92871]，Macro-AUPRC 0.81351609，0.5 和 dev 阈值 Macro-F1 为 0.72637443 和 0.74778638。CPU 单线程 P95 4.77633 ms。达到 Tier 2。T 减 A4b 12 为 −0.006506，配对 95% 区间 [−0.011182, −0.001750]，双侧 p = 0.00999。B3 等权平均 AUROC 为 0.93171893，比 A4b 12 高 0.003441（p = 0.00200），比 Hybrid 高 0.000928（p = 0.30969）。B3 未证明显著超过 Hybrid，不属于纯 HL。
4. **复核边界。** 已重放 MyCAD 12、24、36、两项 12+24 与 Hybrid 的 168 项历史点值。九组比较各 28 项，seed 2026 的 1,000 次共享重抽样均有效。MyCAD 归档没有行 ID，无法排除同标签换序。RF_PSF、CardiacCRT、Euclidean_SSM、CRT 只有[历史汇总](results/benchmarks/historical.md)，未推算配对检验。
5. **附录只用 fit/dev。** [掩码](results/reports/masks.md)的 19,218 条均与参考逐位相同，B1、B2、B2_block 的 dev AUROC 为 0.84542845、0.92480735、0.92675127。[泛化附录](results/reports/transfer.md)的 23 子类 AUROC/AUPRC 为 0.91669250/0.46125350。100 Hz 原 T 的 AUROC 为 0.90197450，和 500 Hz H5 有幅度及预处理差异。未读测试集的额外模态，所有结果均不回流 T。

## 5. 关键发现与已淘汰假设（随代数累加）

- Gen-28 复盘 AQ。235 双支持第 3、4 折，AP、AQ 同时丢掉 643 对 AO 相对 AL 的修复，各自另丢 87、83 对，共同挽回 AO 新错 241 对。AO 未翻部分两者共同净 −160。AQ 丢的 726 对中固定 AO 只扣 R 残差也丢 465 对。第 0 折 AQ 对 AQshift 的 HYP +1,156、STTC +309，分别贡献宏均 202.81 和 29.96 个百万分点。Q、R 同带至少三次经过只占总行程 .627%、2.569%。13,309 条奇偶独立重放，扣除增益与时间后残差跨导联内积余弦中位数 .940、.547，错相 .183、.003，不能用重复性单独断定分类方向。
- AR 以另一半心拍其余五胸导的残差重建本半一根导联，两向平均。对 AC 和 AL 宏均差 +0.00017593、+0.00007149。低于同半 5.281 个百万分点，三项比较只计一处差异。对 AL，伴 MI 的 STTC 净 +479，无 STTC 的 HYP −102，后者伴 CD 两组 −409。删 R 后两困难组分别 −551、+344。放弃跨半必需的解释，禁止改选，保留 AL。未改底座、原 T 与封存。

- Gen-27 复盘 AP。235 条双支持第 3、4 折 AO 到 AP −276、−353。其中丢失 AO 的 730 对修复，挽回 317 对新错，AO 未翻部分再净 −216。各扣一条最不利正负端仍 −170、−271。固定 AO 或 AP 头只换 R 残差为 D，235 双支持合计 −581、−957，另三组却 +735、+177。只换分母或最终块长均不足以解释。两困难组中 R 的 U 时间行正向分摊最大。P 累加对实测首末差的余弦中位数 Q/R .982/.946，先压缩再累加为 −.709/.452。局部折返奇偶重放 .929/.968，错相 −.075/−.108，不能证明其分类方向。
- AQ 按同一电压带的上、下行次数分配每步净行程，保持每格能量，用比例角度把 U 分为往返和净移动。对 AC、AL 宏均差 +0.00016001、+0.00005557。未过对 AL 宏增益及对 AQflat 的三项比较，七臂和 AC 都选 (10,10)，三项只反映一处差异。对 AL 伴 MI 的 STTC、无 STTC 的 HYP 净 +375、+216，严格 0.5 净少错 7、1 条。235 条双支持 −180，另三组 +360。删 R 后双支持两部分再变化 −96、+66。放弃每步净比例必需的解释，禁止改选。保留 AL，原 T 与封存不变。

- Gen-26 复盘 AO。删 R 重解在无 STTC 的 HYP 净 +554，固定扣列却 −1407。235 条净 −540，另三组 +1094，双端至少五拍仍为 −518、+1121。235 条损失中，恢复 AL −463，AN 删 R 未翻的部分 −427，两种划分交叠。第 4 折无 STTC 的 HYP 从 AN 到 AO +807。最大的正向分摊来自 R 预测时序行，错拍和排序主要改变残差。R 残差相对时间偏移一阶解释中位数 3.51%，预测中位的时间行有 38.52% 接近饱和。胸导相对幅度变化在奇偶拍间余弦 .942，错开后 −.006。
- AP 按同段预测 P 的各相位和各胸导能量，构造两者独立时的预期幅度，保留超出或低于该幅度的程度。比 AC、AL 分别高 0.00018981、0.00008538，宏均不及 APabs、APsort 3.324、10.141 个百万分点。七臂和 AC 均选 (10,10)，三种比较只反映一处差异。伴 MI 的 STTC、无 STTC 的 HYP 对 AL 净 +606、+311，严格 0.5 净少错 3、0 条。两端都有至少五拍时，后者 +142，235 条 −56，另三组 +198。删 Q 后宏均反升 1.666 个百万分点。不能宣称条件幅度或其相位位置必要，禁止改选对照，保留 AL。原 T 和封存不变。

- Gen-25 复盘 AN。无 STTC 的 HYP 第 4 折对 AL 净 −552，各扣一条最不利阳性和阴性仍 −429。235 条删 R 后净 +517，固定扣 R 却 −3215。该组 8 条无图阳性贡献 +257，单是第 2 折一条即 +229。R 图输出奇偶拍扰动中，被测电压项占 90.22%。匹配后无 STTC 的 HYP 阳性中，同段其他导联前三个时间方向之外的胸导差分能量份额 Q、R 约 .16%、.53%，奇偶余弦 .905、.650，后一半错相位降至 .114、.015。两半共用投影，不能据此确认分类机制。
- AO 每拍用该记录其余拍估计同段胸导差分的跨导联关系，输出预测和残差。五折对 AC +0.00015836、对 AL +0.00005392。七臂和 AC 都选 (10,10)。比错拍、排序分别低 23.688、6.076 个百万分点，内选和固定格相同，三个比较只计一份差异。错拍 Q/R 改变量平方和 581.74/1371.23，排序 3233.38/5580.96。伴 MI 的 STTC、无 STTC 的 HYP 对 AL 净 +572、+43，严格 0.5 净少错 8、3 条。删 R 分别 −635、+554，235 条删 R 却 −540。放弃同拍和残差相位必要性的解释，保留 AL，不改选对照。原 T 和封存不变。

- Gen-24 复盘 AM。AMabs 独有且 AC、同相均未翻的部分在伴 MI 的 STTC、无 STTC 的 HYP 和 235 条阳性净 +73、+571、+174。每折各扣最有利阳性后为 0、+301、−32。235 条 AM 对 AL 净 −942，AJ 低分池 −852。AM 换 AMabs 在 235 条固定终点和起点两头换输入净 −4,822、−1,453，实际重解 +1,780。相近重心和能量的导联对，去均值累积分布差在奇偶半拍的方向余弦为 Q .910、R .539。复极初段最强间隔占非弱侧能量 57.70%，QRS 尾部 39.64%。
- AN 用另一段导联间的累积分布距离建立图，汇总按边权加权的导联电压差。比 AC 高 0.00008367，五折提高，比 AL 低 0.00002076，只有第 3 折提高。高于保重心的 ANflat 19.084 个百万分点，低于错导 ANturn 9.719 个百万分点。七臂和 AC 均选 (10,10)。伴 MI 的 STTC、无 STTC 的 HYP 对 AL 净 +40、−584，严格 0.5 分别净少错 2、7 条。放弃导联对应必要性的解释，不改选任何对照，保留 AL。原 T 和封存不变。

- Gen-23 复盘 AL。对 AC 宏均差 +0.000104435386，固定头逐条删除有四次低于增益线。伴 MI 的 STTC 对同相净 +2，也有四次单条删除反转。无 STTC 的 HYP 对同相净 −55，原 AJ 极低分池 −105。235 条阳性在 AC、AK 均未翻的部分净 −77，五折退步。固定 AL 或同相的系数只换输入净 +85、+101，实际 −65。Q 尾和 R 初相对位置奇偶空间余弦 .974、.852，跨段 −.265，扣除共同时间与幅度的同拍动态残差仅 .032。
- AM 保留 AL，将各导联按差分平方计算的相对早晚乘另一段同导联电压。七臂及 AC 五折均选 (10,10)。两困难组对 AL 净多错 370、1,112 对，严格 0.5 却净少错 14、1 条。235 条对 AL 净 −942，其中 AL 相对同相首次翻转的部分收回 77、丢失 54，净 +23。删 Q 每折宏均提高。AMabs 较 AL 仅高 0.00006563，仍低于 +0.00010。放弃时间符号和同导联必要性的解释，对照不改选。保留 AL，原 T 和封存不变。

- Gen-22 复盘 AK。无 STTC、无 MI、伴 CD 的 235 条 HYP 阳性对 AJ 净修复 605 对，其中回到同相 +467，AJ 未翻部分 +138。固定两头换输入各净多错 253、802 对。对同相净 +216，沿用 AJ 极低分池 +224，池外 −8。奇偶拍原中位方向余弦 Q/R .959/.943，AK 调整方向 .260/.312。平移和伸缩方向解释 QRS、复极电压偏离能量的 60.74%、23.05%，同拍边界对应强于错拍，近分错误两侧无统一类别方向。
- AL 在归一化前依记录内共同形态估计每拍每段的两个端点误差，同步校正 12 导联。相对同相，配准、错拍和反向逐条能量及改变量长度相同，扰动平方和 Q 41.07246、R 52.89074。七臂和 AC 五折均选 (10,10)。AL 比 AC 宏均高 0.00010444，五折均正。比错拍、反向、同相分别高 14.390、17.020、7.578 个百万分点，固定格和两类均值不算额外证据。伴 MI 的 STTC、无 STTC 的 HYP 对 AC 净 +287、+353，严格 0.5 净多错 0、2；对同相净 +2、−55。33 项通过，AL 取代 AC 为 fit 胜者，不能确认独立 Tier 3。

- Gen-21 复盘 AJ。与 AJsame 相比，无 STTC 的 HYP 多找回 4 条历史漏报，仅净修复 4 对。该组整体净 −679，固定极低分池 −779，池外 +100。无 MI 伴 CD 的 235 条阳性净 −389，其中回到 AC −157，新翻 −232。持续码 Q/R 训练旧列共享 80.50% / 81.26%。固定 AJ 和 AJsame 两头只换输入，该 235 条各净 +913 / +307，完整重解却退。原复极块跨相位跨导联共同变化 .2653，对照错拍 .0934，删最远拍后 .2301 / .1003，近分匹配的波动总量没有稳定类别方向。
- AK 将同相投影视作整拍，对相对中位的残差限长，用完整散布下调与强波动方向重合的部分，再恢复原能量。对 AC 宏均差 +0.00009543，五折提升。七臂与 AC 五折均选 (10,10)。未过宏增益、伴 MI 的 STTC 对 AKsame、三个对照各三项。每个对照的三项只计一处差异。对 AC 伴 MI 的 STTC、无 STTC 的 HYP 净 +237、+514，阈值净多错 4、3 条。对 AKsame 两组净 −48、+106。对照同能量但实际改变远小于 AK，不能分离扰动强度与方向来源，不改选。保留 AC 和原 T。

- Gen-20 复盘 AI。伴 MI 的 STTC、无 STTC 的 HYP 三种局部处理共同翻转的 213 与 549 对中，211 和 533 对在 AH 或 AHrev 也翻过。扣掉回到 AC 的部分，真正新翻分别净 0、+1。AI 对 AC 的 HYP 净修复 2,778 对中有 2,091 对出自固定极低分池。AIsym 的步差修正和能量匹配对带 CD 的 HYP 阳性可给出相反方向。5,195 条高持续记录中，复极平均方向占 AF 内积能量的 88.07%，旧观测的近分距离未显示稳定类别方向。
- AJ 在同相投影上加同拍逐方向的持续偏移，按相对起伏下调。对 AC 宏均差 +0.00005613，三折正。32 项中未过宏增益、整体 STTC、AJturn 和 AJsame 各三项及伴 MI 的 STTC 对 AJsame。七臂及 AC 均选 (10,10)。AJ 对 AJsame 五折宏均都退步，无 STTC 的 HYP 净 −679，43 条旧新增漏报却多找回 4 条。对 AC 删任一块后整体 STTC 和无 STTC 的 HYP 均改善。错向对照在 9,131 条记录至少一块触及缩放上限。禁止改选，保留 AC，原 T 不变。

- Gen-19 复盘 AH。前向对反向在伴 MI 的 STTC、无 STTC 的 HYP 各净 +114、−481 对。后者同时伴 MI、CD 的 100 条阳性五折均输，净 −365 对，逐折各去掉一条最不利的阳性后净 +40 对。固定两套头只换前向输入则各净 +589、+205 对，不能据此选择方向。最终两向半差占 Q、R 相对同相的平均扰动平方 75.93%、95.40%，相邻步差在原向量横向占 80.43%、85.83%。
- AI 用内部相位方向消除入步、出步的平行分量，将横向两步的对称乘积加回 AH 对称部分。反读参照段时不变。AI 对 AC 五折改善，比 AIshift 仅高 0.000000060082，两折为正。比 AIsym 低 0.000001123120，只一折为正。七臂及 AC 都选 (10,10)，AIsym 三项只反映一处差异。伴 MI 的 STTC 相对 AIsame 净多错 19 对，三种局部处理同翻即净多错 19 对，另三格合计净零。无 STTC 的 HYP 同翻净 +95 对。保留 AC，禁止改选，原 T 不变。

- Gen-18 复盘 AG。整体 HYP 净修复 2,557 对，其中 2,412 对两端在两头下都不超过 0.5、阳性在 AC 下不超过 5%。246 条无 STTC 且伴 MI 的 HYP 阳性同时充当另一组 STTC 阴性，分别净 +1,031、−24 对。AG 找回 AF 独有 HYP 新错 3,223 对，同时失去其修复中的 2,426 对。无 STTC、伴 CD 且无 MI 的 HYP 阳性，固定扣去 Q 和 R 的完整头领先 5,510 对，实际全删重解后落后 538 对。QRS 和复极相邻转向的跨拍一致度为 0.892、0.510，固定远连也很高。
- AH 在均值外积上加中心化有序滞后矩，按同相投影范数逐拍缩放。对 AC 五折提高，伴 MI 的 STTC、无 STTC 的 HYP 各净修复 346、312 对。对 AHsame 为 +61、−96，对 AHrev 为 +114、−481。伴 CD 的 HYP 删 Q 反而净修复 70 对。七臂及 AC 都选 (10,10)，未过反向的宏均值、两类均值、固定格两类均值仅反映同一差异。不能认定前向更好，禁止改选 AHrev，AC 保持 fit 胜者，原 T 不变。

- Gen-17 复盘 AF。无 STTC 的 HYP 两端在 AC 与 AF 都不超过 0.5 时净多错 669 对，至少一端改判则净修复 29 对。AC 与 AE 同判、AF 翻的部分，阳性带 MI 和 CD 净 −642，其中逐折各一条阳性合计 −551。QRS 按向量长度排序的扰动平方仅 4.26% 来自低幅位置，98.95% 来自方向变化。D 的两个时间主效应在两困难组均五折正向，但固定 AF 删 D、W 或两者在无 STTC 的 HYP 与实际重解结论均相反。
- AG 用另一段轨迹的二阶矩作用于被测段的时间偏离。七臂都选 (10,10)，AG 整体 HYP 提高 0.00040161，STTC 提高 0.00008268。对 AC 伴 MI 的 STTC、无 STTC 的 HYP 分别净修复 285、408 对。前者胜等能量 AGiso 123 对，却输给 AGrank 53 对。删 Q 后伴 CD 的 HYP 反而少错 53 对。AG 宏均差 +0.00009686，未达 +0.00010，保留 AC，原 T 不变。

- Gen-16 复盘 AE。相对 AC 三种时间处理同翻，且在 AEamp、AEsym、AEskew 中仅 AEsym 也翻的配对，伴 MI 的 STTC 净 +164，无 STTC 的 HYP 净 −255，均五折同向。AEsort 重分配 18.36% 的相位能量，跨拍中位后总平方和高 2.74%。强内峰的导联时间跨度中位数为 24 ms。固定 AE 扣 S 与重解删 S 在无 STTC 的 HYP 结论相反。
- AF 同步采样 16 个 QRS 与 12 个复极向量，计算内积矩阵与对平均复极的有向面积。七臂均选 (10,10)。相对 AC 宏均 +0.00002946，四折提高，未过宏增益及 HYP 保护。AFqrank 的宏平均、两类均值与固定格两类比较只算一处差异。相对 AC，伴 MI 的 STTC 净修复 640 对，无 STTC 的 HYP 净多错 646 对，后者漏报 590 → 589、误报 222 → 215。相对 AE 两组分别净 +177、−493。AF 独有翻转在两组分别净 +382、−545。保留 AC，原 T 不变。

- Gen-15 复盘 AD。仅 MI 对带 HYP 阴性净多错 159 对，其中伴 STTC 多错 264 对，无 STTC 少错 105 对。第 1、3 折 AD 与两种删减共同新增的带 HYP 逆序，旧列与 D 平均在缓和交叉分数的损失。匹配实际惩罚后，主峰有符号相对绝对值在伴 MI 的 STTC 净修复 397 对，整体 STTC 折均仅高 0.0000054。同折形态匹配后四头共同错的阴性按 r 和 qr 距离更近的期望比例约 70%。
- AE 在同拍逐相位比较跨导联的主峰与复极乘积，交换导联后分别取和与差再跨拍汇总。对 AC 宏均差 +0.00003201，五折均为正，未到 +0.00010。七臂均选 (10,10)，未胜 AEsort 的宏平均、两类均值与固定格两类均值只算一处差异。伴 MI 的 STTC 相对 AC 净修复 463 对，相对 AEsort 净输 4 对、相对 AEpool 净赢 4 对。无 STTC 的 HYP 漏报 590 → 591、误报 222 → 221。三类未开放输出保持不变。AC 仍为 fit 胜者，原 T 不变。

- Gen-14 复盘 AC。ACoff 到 AC 合用才翻的配对，只有 MI 对无 NORM 异常净 +640、单标 NORM 净 −918，五折均保持这个取舍。ACdiag 到 AC 按所有顺序平均分账，条件均值乘积对仅 MI 五折均正、对单标 NORM 四折负。55.70% 的记录与分量组合不足一个等效格，合计只占交叉码平方范数的 0.623%。固定 AC 删除交叉与实际重拟合在第 2 折给出相反方向。
- AD 分开局部均值乘积和共同波动，小占用按一个等效格回退。七臂都选 (10,10)，同格 MI、内选 MI 和宏均差反映一处差异。AD 对 AC 五折宏平均提高三折，整体 MI 净 +1,494 对，单标 NORM 净 +1,441 对。仅 MI 对带 HYP 阴性净 −159、其余无 NORM 净 +122，去第 1、3、4 折任一折仅 MI 均差翻正，不据此放宽判据。伴 MI 的 STTC 和无 STTC 的 HYP 与 AC 不变。原 T 不变，AC 仍为 fit 胜者。

- Gen-13 复盘 AB。以 AB 为起点，ABs 和 ABpool 共同修复 8,717 对，共同新增 7,268 对，其中回到 ABoff 净 +1,411 对，两者独有翻转分别净 −372、−189 对。AB 相对 ABoff 在仅 MI 净修复 1,428 对，其中 AB、ABs 和 ABpool 共同变化净 +1,427 对。仅 MI 对带 HYP 净多错 10 对但折均改善，删第 2、3、4 折任一折均翻负。ABpool 的轴间差异在仅 MI 五折为正，单标 NORM 四折为负。
- AC 在完整窗前 16 格内比较同一分量中不同主轴的后验加权交叉矩。比 T、P 分别高 0.00261642、0.00054472，均五折为正。较 P，整体 MI、仅 MI、单标 NORM、伴 MI 的 STTC 净修复 14,241、6,519、2,649、84 对。无 STTC 的 HYP 漏报 598 → 590、误报 219 → 222。八臂全选 (10,10)，四个非 MI 输出相同，固定格、内选 MI 和宏平均是同一处机制差异。必要排序均差在删折和固定头逐条删除后仍过线，附加比较三处有删折翻转。分组 fit 反复用于探索，未经新 dev 或独立终测。

- Gen-12 的 AA 相对 AAperm 近分净赢 321 对、带外净输 331 对。仅 MI 阳性有 63 条在单标 NORM 净赢且带 HYP 净输，反向 64 条，两者合计只贡献 +63、−15 对。固定头删一，整体 MI 1,764 次翻正。AA、AAperm 的训练投影方差保留 23.64%、8.65%，有效秩 12.08、11.35，增量有效自由度 3.77、6.62。实际 MI 新列训练共享 94.79%、77.27%，外折净变化 RMS 0.004664、0.006959，方向余弦 0.212。错配仍有共享，差异不止幅度。
- AB 对 P 宏均差 +0.00033054，AUPRC 0.84204980。相对 P，整体 MI 和仅 MI 净修复 2,229、1,564 对，单标 NORM 净新增 214 对，伴 MI 的 STTC 净修复 84 对。无 STTC 的 HYP 漏报 598 → 590、误报 219 → 222。八臂都选 (10,10)，其余四输出相同。AB 胜打乱方向和普通有向差，未胜绝对差及同格均值。固定格 MI、内选 MI 和宏平均只反映同一处差异。删占用后整体 MI、仅 MI 和带 HYP 子组均改善。禁止事后改选。

- Gen-11 的 V 相对 Vfull 在仅 MI 的 17,771 对新增中，高支持和低支持端的 D 分差贡献分别为 −0.04910、−0.00248。高支持占 D 绝对贡献的 91.58%，修复对为 91.71%。七种异常阴性均退。阴性带 HYP 的配对只占 28.77%，却占单加 D 净损失的 75.07%。D 五折均拉低仅 MI 排序，旧列五折均部分抵消。V、Vraw 的 MI 新列分数训练共享比例为 54.18%、75.26%，原分均方误差在一折、四折改善。不能归咎于低占用，也不能认定共享高就更好。
- AA 的 MI 限于与旧观测共享比例最高的 24 个原矩差方向。对 P 宏均差 +0.00034943，AUPRC 0.84205117，整体 MI、仅 MI、伴 MI 的 STTC 净修复 3,253、313、84 对。无 STTC 的 HYP 漏报 598 → 590、误报 219 → 222。八臂全部外折均选 (10,10)。仅 AA 对 15,751 对，仅 AAperm 对 15,761 对。AA 的 MI 和宏均差分别为 −0.000000312417、−0.000000062483，去掉第 0、1、2 折任一折均翻正。对错配的宏平均、MI、同格 MI 三项均未过，只计一处差异。既不能证明高共享约束有效，也不得事后改选对照。

- Gen-10 的 K → P 在 MI 对无 NORM 阴性净修复 1,471 对，对单标 NORM 净新增 2,053 对，混标 NORM 净修复 183 对，总计净新增 399 对。仅 MI 对其他异常净修复 762 对。两侧占用总变差中位数 0.7922，窗内和背景分别有 30.31%、37.02% 的分量少于一格后验，归一化会丢掉散布幅度。格数加权还原全段原矩最大差 <1.78×10⁻¹⁵。
- V 保留全段并加相对占用 R 和加权条件差 D，宏增益主要来自 CD、HYP，Macro-AUPRC 0.84161464。较 P 在单标 NORM 净修复 1,020 对，较 Vfull 净新增 370 对。仅 MI 较 P 净新增 2,624 对，伴 MI 的 STTC 净修复 139 对。无 STTC 的 HYP 漏报 598 → 596，误报 219 → 215。全部外折均选 (10,10)，同格及内选只计一份证据。V 最大包体 189,542 字节，单线程 P95 折均 26.58 ms。不得将对照更高的宏平均当作晋级。

- Gen-9 复盘 O、Oshift、Oenergy 和 Ocommon 在仅 MI 四者共同净修复 1,056 对，O 独有净新增 65 对。J 换 K 后无 STTC 的 HYP 新漏报 43 条中，四者共同找回 8 条。归一化 M 的折内距离平方 62.92% 来自分量共同方向，与占用的配对差对齐度为 0.9571。S 的轴内差异占 79.34%。17,046 条有完整窗，26 条无支持，错位对照实际共享格数为 14.39%。
- P 将 Q 和 S 独立归一化各乘 1/√2，在五折均胜 K。相对 K，五类 AUROC 均差依次为 +0.00016985、−0.00003720、+0.00046445、+0.00018777、+0.00080056。仅 MI 和伴 MI 的 STTC 各净修复 762、255 对，删 Q 后仅 MI 反而净修复 445 对。无 STTC 的 HYP 漏报 607 → 598、误报 212 → 219，43 条找回 10 条、11 条重漏 1 条。P 最大包体 170,564 字节，单线程 P95 折均 28.11 ms。
- P 落后于未晋级的 O 的宏均值，严禁事后改选。十臂全部外折均选 (10,10)，固定格与内选不是两次独立验证。P 比 Pwhole 的微弱领先在删去单折时有 3/5 次翻负，固定头逐条删除有 43 次翻负，不涉及重训。对 K 与 Pmix 两种删法均不翻。不能把 P 的增益简单解释为截窗或所有类别都需要占用。

- Gen-8 的 J 和 K 对仅 MI 的 211,874 对共同逆序，K 二阶 Fisher 分差平均 −0.02440，65.72% 为负。形态近邻等大池对照中，无 STTC 的 HYP 新增 43 次漏报按二阶距离更近判对阳性的期望比例是 72.01%，共同漏报 564 条为 47.31%。奇偶拍上的差异高度重复，同标签对照也有这种现象。
- O 相对 K 在仅 MI 修复 10,265 对、新增 9,243 对，保留 K 相对 T 原修复的 80.95%。相对 Oshift 和 Oenergy 各净新增 372、307 对。删去 R 后反而净修复 99 对。与 O 的编码余弦中位数，隔拍为 0.9951，错相位为 0.4354。O 在无 STTC 的 HYP 漏报从 607 降至 596，误报从 212 升至 214，原 43 条找回 9 条，11 条全部保留。Oshift、Oenergy 也各找回 9 条。O 全五类的折均 AUROC 均高于 K，无法由此确认跨拍机制。全部选 (10,10)，固定格与内选并非独立证据。

- Gen-7 的 J → K 在无 STTC 的 HYP 净修复 8,456 对，其中 564 条共同漏报贡献 +9,270 对。新增 43 条漏报、找回 11 条。两种依次替换方法平均，原分变化令漏报 +59.5，标定切点下移抵消 27.5。43 条新漏报的原分均降 0.09247，其中 272 个源形态量为 −0.09052，Fisher 为 −0.04806，奇偶响应各自部分抵消。仅 MI 原分无变化，伴 MI 的 STTC 净修复 1,116 对，伴 CD 的 HYP 净修复 228 对。
- M 在 HYP 对相关最高半数的源形态和奇响应强制共享系数，未胜 K 或直接删奇响应的 Mdrop。Mpruned 全部共享后相对 M 在无 STTC 的 HYP 净新增 4,678 对逆序，部署包未缩小。N 将两种电压分别乘侧壁劳损，未胜 Nshift，HYP 整体不及 Nsort 和 NC。M、N 均保留 K 在该组原有修复的 99% 以上，但都没有找回 43 条新增漏报。各臂全选五折 (10,10)，同格与内选不是两次独立验证。

- Gen-6 复盘发现 Irel 相对 Hloop 在仅 MI 组净新增 13,544 对逆序，13,505 对来自同步换参的四折。J 仅对 STTC 与 HYP 开放 r 和 qr。K 还只在这两类将原 T 惩罚乘 10。K 相对 T 在仅 MI 和伴 MI 的 STTC 净修复 5,944 与 2,357 对，无 STTC 的 HYP 则在严格 0.5 下多 31 次漏报。J 比 Jall 的优势在固定 (10,10) 后反向，Kall 也高于 K。支持按输出区分惩罚，未证明硬约束本身更优。K 未满足预设 dev ≥0.930 且配对区间下界 >0。
- Gen-6 继续。Lboth 合并相邻胸导 r 和 qr 后比等宽远对照 Lfar 高 0.00008286，比 K 低 0.00003451，保留 K 在伴 MI 的 STTC 上相对 T 修复的 92.87%。折内最大体积只节省 960 字节。三个不开放输出在相同网格下最大原分差低于 2.7×10⁻¹⁵。不要将固定格子和内选一致误读成独立复验。

- Gen-5 等大候选池校正后，523 条 MI 共同漏报中阴性更近的比例由 74.19% 降至期望 55.47%。G 相对 C 净少 2,861 对逆序，但整体 MI 不及错拍。无可测对的阳性在 G 中净新增 783 对，Hloop 则对 C 净修复 213 对。Hloop 比 C 五折宏平均和 MI 都高，但伴 MI 的 STTC 对 T 净新增 497 对。
- Gen-5 的 Irel 在伴 MI 的 STTC 上相对 Hloop 净修复 2,485 对，在仅 MI 上净新增 13,544 对。相对 T 的 STTC、HYP 增益约 +0.001195、+0.003670，NORM、MI、CD 均下降。Isort 的宏均差为 +0.00098095，固定一倍惩罚只余 +0.00013948。不能归因于删掉时序本身。三轮没有候选获准进入 dev。

- Gen-4 延续。八格按六种加入顺序分配 C−C0 的 MI 增量，逐导联时序约 53%，胸前过渡约 11%，相邻同步约 36%。宏平均主效应以胸前过渡最大且 5/5 为正，MI 主效应以时序最大，邻导同步的 MI 方向 5/5 为正。三块均未同时通过宏平均和 MI 的稳定性要求。时序×同步在困难组上的二阶交互为 −0.000722，收益部分重叠。去同步 Ctp 的宏均差 +0.00031831，保留完整 C 修复的 90.59%，但相对完整 C 净多 857 个逆序。不要仅靠增加同类负面积统计继续推进。

- Gen-4 的 A 未降低 HYP 伴 CD 或无 STTC 时的逆序。B 在伴 MI 的 STTC 上净修复 646 对，但边际观测已净修复 619 对。E 分层等权五折均退步，停止等权重排。C 在仅 MI 对异常阴性上净修复 4,790 对，单导联最大负面积对照无此收益。D 的宏平均低于单模板及去连续性版。T 的折内逆序中 78.28% 在五个完整新方向上仍然共同排错。20 次共同漏报复盘有 18 次阴性更近，阴性候选池较大，不能据此断定病因。

- Gen-3 的 fit/dev 排序审计发现，伴 CD 时 HYP 组内 AUROC 约 0.830/0.831，伴 MI 时 STTC 约 0.855/0.833。T 的逆序对有 63.07% / 64.05% 在六支策略上共同排错。HYP 降阈值在 dev 多找回 40 个阳性，同时多 53 个误报，且不能改变排序。X 的 CD 排序两边均优于 T，但直接加同步块的收益在已有 Fisher 后明显缩小。T 的 HYP #678 与 STTC #147 为假设来源，不能用个例证明机制。下一阶段优先做独立对照，禁用投票拼装和真实伴随标签门控。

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
| `Gen-3`（Codex `gpt-6.3-astra` `xhigh`） | Done | `91a5fba` → `c75a2f2` | Phase 5 唯一终测、九组配对与附录完成，401 项测试通过。后续 fit/dev 错例分析与 Tier 3 方案完成，19 项新增测试通过。尚未启动新训练。 | 70.11% 触发 HANDOFF_NOW |
| `Gen-4`（Codex `gpt-6.3-astra` `xhigh`） | Done | `df4ea34` → `9021caf` | 两批分组验证、22 项登记、配对错误与部署复核，追加 C 八格拆解。125 项测试通过。保留 T，未访问 dev 或重开 Fold 10。 | 70.04% 触发 HANDOFF_NOW |
| `Gen-5`（Codex `gpt-6.3-astra` `xhigh`） | Done | `8e5b2ed` → `c1e7e10` | G、H、I 三轮 22 个版本、110 个外折模型、233 项测试。未访问 dev 或重开终测。 | 70.30% 触发 HANDOFF_NOW |
| `Gen-6`（Codex `gpt-6.3-astra` `xhigh`） | Done | `636e22e` → `95bc85f` | J/K、删减、一次限定 Fold 9 验收与胸导合并 L，120 个外折头，359 项测试。保留 T，未重开终测。 | 70.42% 触发 HANDOFF_NOW |
| `Gen-7`（Codex `gpt-6.3-astra` `xhigh`） | Done | `2148d8c` → `dad2bc3` | K 折内旧列和阈值复盘、M 与 N 两轮共 60 个外折头。474 项测试通过。保留 T，无新增 dev 或终测。 | 70.33% 触发 HANDOFF_NOW |
| `Gen-8`（Codex `gpt-6.3-astra` `xhigh`） | Done | `916a9d3` → `ff1e4e2` | Fisher 一二阶、近邻与奇偶拍复盘，O 七臂 35 个外折头。544 项测试通过，无新增 dev 或终测。 | 71.16% 触发 HANDOFF_NOW |
| `Gen-9`（Codex `gpt-6.3-astra` `xhigh`） | Done | `03cfe18` → `9824231` | O 同对及分差、占用与散布复盘，P 十臂 50 个外折头，183 项测试通过。P 新晋 fit 胜者，无新增 dev 或终测。 | 70.04% 触发 HANDOFF_NOW |
| `Gen-10`（Codex `gpt-6.3-astra` `xhigh`） | Done | `d492b43` → `3650d76` | P 四格、分差与背景复算，V 八臂 40 个外折头及四臂同对复盘。271 项测试通过，保留 P，无新增 dev 或终测。 | 70.23% 触发 |
| `Gen-11`（Codex `gpt-6.3-astra` `xhigh`） | Done | `5ae6305` → `3eeeb8f` | V 支持度、分差和投影复盘，AA 八臂 40 个外折头及错配对照。365 项测试通过，保留 P，无新增 dev 或终测。 | 70.41% 触发 |
| `Gen-12`（Codex `gpt-6.3-astra` `xhigh`） | Done | `fcc92a0` → `4b17f9f` | AA 与错配同对、投影和分数复盘，AB 八臂 40 个外折头。280 项测试通过，交接另验 19 项。保留 P，无新增 dev 或终测。 | 70.02% 触发 |
| `Gen-13`（Codex `gpt-6.3-astra` `xhigh`） | Done | `d9d6c58` → `98d01bc` | AB 同对、四格、近邻和轴间分解，AC 八臂 40 个外折头。372 项测试通过，交接另验 38 项。AC 为新 fit 胜者，无新增 dev 或终测。 | 70.09% 触发 |
| `Gen-14`（Codex `gpt-6.3-astra` `xhigh`） | Done | `dab4145` → `2134b3b` | AC 同对、匹配、四组轴与条件均值分解，AD 七臂 35 个外折头。446 项测试通过，交接另验 27 项。保留 AC，无新增 dev 或终测。 | 70.02% 触发 |
| `Gen-15`（Codex `gpt-6.3-astra` `xhigh`） | Done | `61522b9` → `8b62427` | AD 同对及分差、STTC 近邻与符号复盘，AE 七臂 35 个外折头。523 项测试，交接另验 56 项。保留 AC，无新增 dev 或终测。 | 70.03% 触发 |
| `Gen-16`（Codex `gpt-6.3-astra` `xhigh`） | Done | `ced1f9d` → `4607c17` | AE 同对、匹配、分差和相位复盘，AF 七臂 35 个外折头。622 项测试，交接另验 72 项。保留 AC，无新增 dev 或终测。 | 70.19% 触发 |
| `Gen-17`（Codex `gpt-6.3-astra` `xhigh`） | Done | `96252cd` → `445581e` | AF 阈值、同对、原分与轨迹复盘，AG 七臂 35 个外折头。711 项回归，交接另验 59 项。保留 AC，无新增 dev 或终测。 | 70.35% 触发 |
| `Gen-18`（Codex `gpt-6.3-astra` `xhigh`） | Done | `96402da` → `6e113f2` | AG 阈值、同对、二阶矩与删减复盘，AH 七臂 35 个外折头，805 项回归，交接另验 64 项。保留 AC，无新增 dev 或终测。 | 70.67% 触发 |
| `Gen-19`（Codex `gpt-6.3-astra` `xhigh`） | Done | `22c03bf` → `068752e` | AH 同对、阈值、分差和几何复盘，AI 七臂 35 个外折头，952 项回归，交接另验 72 项。保留 AC，无新增 dev 或终测。 | 70.15% 触发 |
| `Gen-20`（Codex `gpt-6.3-astra` `xhigh`） | Done | `4f69469` → `879c939` | AI 同对、阈值、原分删减及去均值复盘，AJ 七臂 35 个外折头，1,108 项回归，交接复验 76 项。保留 AC，无新增 dev 或终测。 | 70.00% 触发 |
| `Gen-21`（Codex `gpt-6.3-astra` `xhigh`） | Done | `7705bb6` → `3774e31` | AJ 分层、切点、旧列共享及逐拍复盘，AK 七臂 35 个外折头，1,261 项回归加发布和报告 16 项，交接复验 80 项。保留 AC，无新增 dev 或终测。 | 70.16% 触发 |
| `Gen-22`（Codex `gpt-6.3-astra` `xhigh`） | Done | `bc6bd81` → `df0faeb` | AK 五项复盘，AL 七臂 35 个外折头，1,477 项回归和 2 项报告测试，交接复验 96 项。AL 为新 fit 胜者，无新增 dev 或终测。 | 70.06% 触发 HANDOFF_NOW |
| `Gen-23`（Codex `gpt-6.3-astra` `xhigh`） | Done | `2de30d2` → `4f0ff52` | AL 五项复盘，AM 七臂 35 个外折头，775 项回归加 4 项报告测试，交接复验 114 项。保留 AL，无新增 dev 或终测。 | 70.01% 触发 HANDOFF_NOW |
| `Gen-24`（Codex `gpt-6.3-astra` `xhigh`） | Done | `e214450` → `ab84ccc` | AM 四项复盘，AN 七臂 35 个外折头，1,014 项回归和 5 项报告测试，交接复验 116 项。保留 AL，无新增 dev 或终测。 | 71.03% 触发 HANDOFF_NOW |
| `Gen-25`（Codex `gpt-6.3-astra` `xhigh`） | Done | `64290fb` → `80fdae8` | AN 五项复盘，AO 七臂 35 个外折头，1,034 项回归和 4 项报告测试，交接复验 131 项。保留 AL，无新增 dev 或终测。 | 70.33% 触发 HANDOFF_NOW |
| `Gen-26`（Codex `gpt-6.3-astra` `xhigh`） | Done | `e34aa6e` → `f1b7dec` | AO 五项复盘，AP 七臂 35 个外折头，1,196 项回归和 6 项报告测试，交接复验 148 项。保留 AL，无新增 dev 或终测。 | 70.08% 触发 HANDOFF_NOW |
| `Gen-27`（Codex `gpt-6.3-astra` `xhigh`） | Done | `5a25415` → `d8797b1` | AP 四项复盘、AQ 七臂 35 个外折头，1,424 项回归通过。保留 AL，无新增 dev 或终测。 | 70.04% 触发 HANDOFF_NOW |
| `Gen-28`（Codex `gpt-6.3-astra` `xhigh`） | Done | `8b90100` → `4f9e639` | AQ 五项复盘和 AR 七臂 35 个外折头，1,742 项回归加 6 项报告测试，交接复验 185 项通过。保留 AL，无新增 dev 或终测。 | 71.05% 触发 HANDOFF_NOW |
| `Gen-29`（Codex `gpt-6.3-astra` `xhigh`） | Active | 起于 Gen-28 独立交接提交 | 只用分组 fit，复核伴 CD 的 HYP 取舍及跨半重建，依证据另注册实测。 | 待检查 |
