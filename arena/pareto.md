# Track A 部署体积与开发集表现

从[谱系表](lineage.csv)核对了 19 个候选，排除仅用于归因的 `_block` 对照。选择使用未舍入的 Fold 9 Macro-AUROC。候选同分时依次选部署更小、名称字典序靠前者。

## 三个部署档位

Full 使用最终晋级策略，须小于 64,000,000 B。Compact 在小于 Full 且小于 2,000,000 B 的前沿点中择优。Micro 在小于 16,000 B 的前沿点中择优。每档单独推理。

| 档位 | 策略 | fit 留一 AUROC | dev AUROC | dev AUPRC | F1 @0.5 | 调阈值 F1 | CPU P95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Micro | [seed_univariate](seed_univariate/metrics.json) | 0.89763052 | 0.89433454 | 0.74508179 | 0.65494365 | 0.70678924 | 1.094325 |
| Compact | [T_pruned](T_pruned/metrics.json) | 0.93447728 | 0.92642197 | 0.82142514 | 0.73625771 | 0.76181951 | 4.786325 |
| Full | [T](T/metrics.json) | 0.93520018 | 0.92706029 | 0.82297900 | 0.73893991 | 0.76242829 | 5.023375 |

指标均为宏平均。含 PCA/GMM 词典的策略在留一时固定整个 fit 拟合的词典。CPU P95 沿用原登记值，后台负载会影响延迟。Fold 9 用于结构选择和调阈值，不能替代独立终测。

| 档位 | 策略 | 推理源码 B | 参数 B | 阈值 B | 部署合计 B |
| --- | --- | ---: | ---: | ---: | ---: |
| Micro | seed_univariate | 5,876 | 9,646 | 168 | 15,690 |
| Compact | T_pruned | 22,488 | 81,899 | 168 | 104,555 |
| Full | T | 22,562 | 92,352 | 168 | 115,082 |

## 全部非支配点

若另一策略部署体积不增、AUROC 不降且至少一项严格改善，则该候选被支配。相同坐标均保留。

| 策略 | 部署 B | dev Macro-AUROC |
| --- | ---: | ---: |
| [seed_univariate](seed_univariate/metrics.json) | 15,690 | 0.89433454 |
| [seed_v0](seed_v0/metrics.json) | 18,200 | 0.89553763 |
| [F5](F5/metrics.json) | 23,062 | 0.89868675 |
| [F3_pruned](F3_pruned/metrics.json) | 41,488 | 0.91837623 |
| [F3](F3/metrics.json) | 41,676 | 0.91901322 |
| [W](W/metrics.json) | 41,905 | 0.91901979 |
| [X](X/metrics.json) | 70,211 | 0.92463261 |
| [Y_pruned](Y_pruned/metrics.json) | 79,147 | 0.92485599 |
| [Y](Y/metrics.json) | 93,843 | 0.92578452 |
| [T_pruned](T_pruned/metrics.json) | 104,555 | 0.92642197 |
| [T](T/metrics.json) | 115,082 | 0.92706029 |

## 复现

已有三个档位的缓存时，在仓库根目录运行 `python -B -m scripts.pareto T`。脚本核对源码、参数、阈值、文件大小、标签顺序、留一及开发集指标。

在无缓存的工作副本中，先按[评测说明](../harness/README.md)准备环境，再执行以下命令。

```powershell
python -B -m scripts.build_seed_control
python -B -m harness.evaluate_policy results/cache/sources/seed_univariate --save seed_univariate
python -B -m scripts.build_round T --prune
python -B -m harness.evaluate_policy results/cache/sources/T_pruned --save T_pruned
python -B -m scripts.build_round T
python -B -m harness.evaluate_policy results/cache/sources/T --save T
python -B -m scripts.pareto T
```
