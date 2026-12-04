# 01 报告页码 ↔ 表图 ↔ 代码 速查

依据提交版 `report.pdf`（16 页，按 PDF 文本分页核对）。代码路径相对于 `LABs/LAB2/`。

## 页码地图

| 页 | 小节 | 表 | 图 | 代码入口 |
|---:|---|---|---|---|
| 1 | 封面 + 目录 | — | — | — |
| 2 | 0 环境与设备 | 表 0 | — | `code/q1_neural_network/main.py:52`（Adam/SGD 选择）、`code/q2_clustering/config.json` |
| 3 | 1.1 实验 A 结果 | 表 1 | 图 1 | `main.py:16-29`（PLANS）、`:56-72`（循环） |
| 4 | 1.2 实验 A 分析 | — | 图 2 | `submit/code/q1_neural_network/models.py:29`（输出层 `sizes[-1]`） |
| 5 | 1.3 实验 B 结果（前半） | — | — | `submit/code/q1_neural_network/train.py:31-34`（更新） |
| 6 | 1.3 续 | 表 2 | 图 3、图 4 | `utils/diagnostics.py::gradient_profile`（ρℓ） |
| 7 | 1.4 实验 B 分析 | — | — | 同上（梯度剖面解释） |
| 8 | 1.5 第一题小结 | — | — | — |
| 9 | 2.1 设置 → 2.2 比较 | 表 3 | — | `code/q2_clustering/config.json`、`submit/code/q2_clustering/submission.py` |
| 10 | 2.2 续 | 表 4、表 5 | — | `submission.py` 八函数 + 框架 `train.py`/`evaluate.py` |
| 11 | 2.2 续 | — | 图 5、图 6 | `_tmp/T0009/make_figures.py`（出图脚本，本地） |
| 12 | **2.3 跨种子稳定性（拓展）** | 表 6 | — | `code/q2_clustering/p2_robustness.py`、`p2_config.json` |
| 13 | 2.3 续 | — | 图 7、图 8 | `code/q2_clustering/analyze_p2_results.py` |
| 14 | 2.4 输出核验 → 2.5 T1 → 2.6 T2（拓展） | 表 7 | — | `code/q2_clustering/gmm_anomaly.py`（`local`/`run`） |
| 15 | 2.6 续 → 2.7 小结 | 表 8 | — | `code/q2_clustering/gmm_anomaly.py cpu`、`verify_gmm_cpu.py` |
| 16 | 3 实验总结 | — | — | — |

## 表图清单

| 编号 | 页 | 一句话内容 | 数据来源 |
|---|---:|---|---|
| 表 0 | 2 | 环境与数据来源（本机 CPU / A100；Slurm 177703） | `outputs_T0006_20261119_01/`、`outputs_eval_T0008_…` 的 manifest |
| 表 1 | 3 | 实验 A 四组 MSE | `outputs_T0006_20261119_01/expression/results.json` |
| 表 2 | 6 | 实验 B 四组 MSE 与参数量 | `outputs_T0006_20261119_01/gradient/results.json` |
| 表 3 | 9 | Q2 数据/配置/口径 | `code/q2_clustering/config.json` |
| 表 4 | 10 | KMeans/GMM × 8 个 K | `outputs_eval_T0008_…/summary.json` |
| 表 5 | 10 | K=10 明细（惯性/似然、簇大小、耗时） | 同目录 `runs` |
| 表 6 | 12 | P2 十种子（拓展） | `outputs_T0016_20261123_224500_190299/` |
| 表 7 | 14 | GMM 两类结果（拓展） | `outputs_T0023_local_*`、`gmm_anomaly.py` |
| 表 8 | 15 | 冻结干预四设置（拓展） | `outputs_T0024_cpu_20261125_01/` |
| 图 1 | 3 | 实验 A 训练 MSE 曲线 | `.../expression/training.png` |
| 图 2 | 4 | `x2=0` 截面 | `.../expression/fitting.png` |
| 图 3 | 6 | 实验 B 训练曲线 | `.../gradient/training.png` |
| 图 4 | 6 | 逐层相对梯度 ρℓ | `.../gradient/gradients.png` |
| 图 5 | 11 | Silhouette 与 ARI 随 K | `docs/reports/figures/q2_metrics_vs_k.png` |
| 图 6 | 11 | 选中 K=10 的簇大小 | `docs/reports/figures/q2_selected_sizes.png` |
| 图 7 | 13 | 十种子指标分布（拓展） | `docs/reports/figures/p2_metrics.png` |
| 图 8 | 13 | 跨种子 ARI 稳定性（拓展） | `docs/reports/figures/p2_stability.png` |

## 报告外的拓展（不进 `report.pdf`）

| 拓展 | 文档 | 代码 |
|---|---|---|
| ① 解析构造 + 第二层激活消融 | `docs/reports/ablation_exp1.md` | `code/q1_neural_network/ablation_exp1.py` |
| ② 结构/初始化/训练预算 | `ablation_exp2_results.md` | `ablation_exp2.py`、`ablation_exp2_config.json`、`run_ablation_exp2_T0011.sbatch`、`analyze_ablation_exp2.py` |
| ③ 深度 × 激活 | `ablation_exp3_results.md` | `ablation_exp3.py`、`ablation_exp3_config.json`、`run_ablation_exp3_T0013.sbatch`、`analyze_ablation_exp3.py` |
| ④ P1 小学习率反例 | `p1_learning_rate_results.md` | `p1_learning_rate.py`、`p1_config.json`、`run_p1_T0018.sbatch`、`analyze_p1_results.py` |
| ⑤ PCA 可视化 | `q2_pca.md` | `code/q2_clustering/visualize_pca.py` |

上表五项均已在 `docs/tasks/EXPERIMENTS.md`（本文件夹 `04_experiments_inventory.md`）登记。
