# seed_v0

## 输入与计算

每个导联在本记录内独立处理。若峰峰值小于 0.025 mV 或原电压超出 ±8 mV，则该导联权重为零。检测到重复削顶时权重乘以 0.25。对肢体导联，利用相关的 Einthoven 和 Goldberger 等式残差做软降权。判据用于筛查信号质量，选定后不根据开发集调整。

单条记录输出 294 个实数。每导联有 9 个时域统计与 10 个频带功率，再加上 66 个导联对的相关系数。时域统计和相关系数按一秒块去直流，频谱使用整条记录的单边 FFT。固定尺度保留绝对幅值信息。无心搏定位、外部关键点或跨记录归一化。

## 求解和标定

在 fit 内中心化特征矩阵和目标，得到 \(X_c,Y_c\)。对每个候选正则强度做 Cholesky 分解，截距不参与惩罚。

\[
L L^\top = X_c^\top X_c + \lambda I,\qquad
W=(LL^\top)^{-1}X_c^\top Y_c,\qquad b=\bar y-\bar x W .
\]

每行的帽子矩阵对角线为 \(h_i=1/n+\|L^{-1}x_{c,i}^\top\|_2^2\)。不构造完整的帽子矩阵。以 \(s_i=y_i-(y_i-\hat y_i)/(1-h_i)\) 计算留一预测，并按五列均方误差选一个共享的正则强度。训练单测以逐条删除、重新拟合的结果对照这一公式。

对每列留一分数估计正负类均值、合并类内方差和半计数平滑先验。等方差高斯判别的对数几率是一条直线，斜率限制为非负。任一类少于两个样本时退回常量先验。推理使用一次矩阵乘法和五个独立 Sigmoid 映射。开发标签仅用于 F1 阈值和评测。

## 复现

先读 [评测说明](../../harness/README.md)。在新的工作副本中执行下面的命令会在被 Git 忽略的目录内生成完整和删减两个缓存。两次训练相互独立。若已有同名缓存，保留原目录并在干净的工作副本复跑。

```powershell
$python = 'C:\Users\jguo121\Documents\MyCAD\.venv\Scripts\python.exe'
& $python -B -m harness.evaluate_policy policies/seed_v0 --save seed_v0
& $python -B -m scripts.build_seed_control
$control = 'results/cache/sources/seed_univariate'
& $python -B -m harness.evaluate_policy $control --save seed_univariate
& $python -B -m scripts.seed_diagnostics seed_v0
```

首次登记时再运行以下命令。已有条目的仓库会拒绝覆盖历史。若只需复核本机缓存，可直接调用 `scripts.record_run.verify(run_path, policy_path)` 对照源码、权重、标签顺序、阈值、指标和体积。

```powershell
& $python -B -m scripts.record_run seed_v0 policies/seed_v0 --stage P2
& $python -B -m scripts.record_run seed_univariate $control --stage P2 --parent seed_v0
& $python -B -m scripts.compare_runs policies/seed_v0 $control
```
