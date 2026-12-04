# 拓展实验代码：报告 2.3 与 2.6

> 对应提交报告里的两项拓展：**2.3 跨种子稳定性探究（P2 十种子）** 与 **2.6 T2（GMM 异常诊断 + 冻结干预）**。
> 这些脚本**不在 `submit/` 提交包内**（提交只含五件套），是报告数字与图表的生成代码，验收时按本文定位即可。
> 全文由 `_tmp/T0027/build_digest.py` 从仓库真实文件注入，行号与提交版本一致。

## 0 一页总览

| 报告 | 脚本 | 行数 | 作业 | 原始产物 |
|---|---|---|---:|---|
| 2.3 表 6、图 7、图 8 | `p2_robustness.py` + `p2_config.json` | 337 + 21 | Job190299 | `outputs_T0016_20261123_224500_190299/` |
| 同上（出图） | `analyze_p2_results.py` | 203 | 本地只读 | `outputs_T0017_20261123_01|02/` |
| 2.6 表 7 | `gmm_anomaly.py local/run` | 464 | Job（CUDA 未跑，见 §5） | `outputs_T0023_local_20261125_0*` |
| 2.6 表 8 | `gmm_anomaly.py cpu` | 同上 | 本地 CPU float64 | `outputs_T0024_cpu_20261125_01/` |
| 2.6 核验 | `verify_gmm_cpu.py` | 113 | 本地 CPU | `outputs_T0024_cpu_verification_20261125_01/` |

两条命令就够了：`p2_robustness.py run/analyze` 与 `gmm_anomaly.py cpu`，其余都是"只在原地读、不改原文件"的分析脚本。

---

# 一、P2 十种子（报告 2.3）

## 1.1 十种子与邻域 K 写在哪

全部在 [p2_config.json](../../code/q2_clustering/p2_config.json)：`candidate_k = [8,10,12]`、`seeds = [17,42,123,2026,20261123,7,11,29,101,314]`、`n_init = 3`，其余（迭代上限、容差、`reg_covar`、Silhouette 3000/20261011、4 线程）与主实验 `config.json` 完全一致。

**规模换算**：2 方法 × 3 个 K × 10 种子 = **60 候选**；× 3 重启 = **180 次重启**——正好是报告 2.3 写的"60 个候选、180 次重启"。

## 1.2 `p2_robustness.py`（337 行）结构

| 行 | 函数 | 作用 |
|---:|---|---|
| 26–33 | 常量 | `CONFIG` / `INPUT` / `INPUT_SHA256 = a07578f6…` / `SOURCES`（12 个随跑快照的源文件）/ `METHODS` |
| 35–70 | 小工具 | `read_json`、`require`、`hashes`（逐文件 SHA-256）、`write_csv`、`describe`（n/min/median/max/mean/std，样本标准差 `ddof=1`） |
| 72–154 | `collect` | 读 `manifest` / `runs` / `candidates` / `clusters.npy`，核对计划集合与实际集合一致（缺种子、多候选都报错），哈希不匹配即拒绝 |
| 154–230 | `analyze` | 组内 45 对 ARI、跨方法 ARI、逐种子的 K 选择、配对指标差；写 6 个 CSV + `summary.json` + `summary.md` |
| 233–270 | `execute` | **正式跑**：Slurm + A100 + 输入哈希 + 配置未改动四道闸；快照源码；调课程 `main.run`；跑完再核源码哈希；写 `p2_manifest.json` 与 `artifact_hashes.json` |
| 273–317 | `smoke` | 90×2 合成数据的冒烟：8 候选/16 重启、篡改 `clusters.npy` 必须被拒、删一条 `runs.json` 必须被拒 |

**四处最值得记的代码**：

1. **四道环境闸（233–239）**：`SLURM_JOB_ID` 存在、CUDA 可用、卡是 A100、`features.npz` 哈希等于 `a07578f6…`、`p2_config.json` 解析结果与内置 `CONFIG` 相同。任意一条不符就拒绝运行——这是"正式结果不能在本机跑"的机械保证。
2. **源码快照（244–247）**：把 12 个源文件（含 `submission.py`、`main.py`、`evaluate.py`）复制进输出目录，跑完再比一次哈希（262 行）——保证"记录的结果就是这份代码跑出来的"。
3. **组内 ARI（161–176）**：`itertools.combinations(members, 2)` 对 10 个种子两两算 `adjusted_rand_score`，每组 45 对；6 组共 270 对。
4. **诚实的 caveats（203–212）**：8 条限制直接写进 `summary.json`，包括"45 对 ARI 共享 10 次拟合，不是 45 次独立试验""`n_init=3` 是内部重启而非三个外部种子""只测了 K=8/10/12 邻域""ARI 与内部指标不证明隐藏标签准确率"。验收时这些话可以直接引用。

## 1.3 `analyze_p2_results.py`（203 行）做了什么

| 行 | 内容 |
|---:|---|
| 23–60 | 独立实现：`inventory`（哈希清单）、`contingency`（列联表）、`ari_from_counts`（**不用 sklearn 的 ARI 公式**）、`aligned_difference`（匈牙利对齐后数不同行） |
| 61–100 | 复跑 `p2.analyze` 并与云端结果逐字节对比（6 个 CSV + `summary.json`），再核对 60 候选/180 重启的 `manifest` |
| 100–135 | **300 对 ARI 审计**：270 对组内 + 30 对跨方法，`ari_from_counts` 与 `sklearn.adjusted_rand_score` 的绝对差必须 `< 1e-12` |
| 137–158 | 与主实验输出 `outputs_eval_T0008_…` 对比：同种子同候选的 ARI、选中 `clusters.npy` 的对齐差异、基线哈希 |
| 158–186 | 画 `p2_metrics.png`：三面板（Silhouette / CH 对数轴 / DB），**每个种子一个点**、菱形为均值，不丢任何种子 |
| 186–200 | 画 `p2_stability.png`：左为 6 组的 45 对 ARI 的最小值/中位数，右为 K=10 的 20×20 ARI 矩阵（KM/GM × 10 种子） |

**报告图 7 对应 158–186 行，图 8 对应 186–200 行**；表 6 的数字来自 1.2 里 `analyze` 的 `describe()` 输出。

## 1.4 报告数字 ↔ 代码

| 报告内容 | 代码出处 |
|---|---|
| 表 6 的 Silhouette 均值±标准差 | `analyze` 的 `describe(metric values)`，`std` 取 `ddof=1`（样本标准差；报告表 6 注也写明了这一定义） |
| 表 6 的 ARI 均值/最小/中位/最大 | `ari_pairs` → 按组 `describe(group_pairs)` |
| "KMeans K=10 十个分区完全一致" | 组内 45 对 ARI 全为 1（`ari_pairs` 全 1.0） |
| "GMM 一个种子异常" | `per_seed_k` 里 `seed=20261123` 的 `chosen_k=12`，其余为 10 |
| 图 7 / 图 8 | `p2_metrics.png` / `p2_stability.png` |

---

# 二、GMM 异常与冻结干预（报告 2.6）

## 2.1 `gmm_anomaly.py`（464 行）结构

| 行 | 函数 | 作用 |
|---:|---|---|
| 32–47 | 常量 | `P2` 默认指向 Job190299 的实验目录、`PCA` 指向 T0020；`KEYS=("gmm_k10_seed17","gmm_k10_seed20261123")`；`FEATURE_HASH`、`INDEX_HASH`；`TERMS=("weight","normalization","mahalanobis","entropy")` |
| 68–77 | `align` | 列联表 + `linear_sum_assignment(-table)` 做**最大重叠**匹配；注释明确"reference is NOT ground truth" |
| 79–91 | `variants` | 生成四变体；`sphere = Σ_k π_k Σ_d v_kd /(Σ_k π_k · D)` 即"按先验加权的原始方差均值" |
| 93–122 | `score_points` | 直接差分 float64 评分：`q = log w − ½Σlog(2πv) − ½Σ(x−μ)²/v`，`ll=logsumexp`，并把 `ll` 精确分解成四个项（权重/归一化/马氏/熵） |
| 124–140 | `legacy_check` | 用原 `gmm_estep`（float32 展开式）在同一批行上重算，与 float64 直接差分对比 |
| 142–158 | `group_contributions` | 把似然差按"改变行/未改变行"分组，并输出项分解 |
| 163–216 | `load_inputs` | 读两个归档模型、标签、指标行、诊断子集索引，核对哈希 |
| 225–300 | `structure_plots` / `density_plot` | 参数四图与密度图（T0023 用） |
| 302–309 | `seal` | 写 `summary.json` + `artifact_hashes.json`，并记录输入在运行前后是否变了 |
| 311–450 | `execute` | 三模式主体：`local`（3000 行诊断）、`run`（CUDA 全量 + 干预）、`cpu`（用户授权的 float64 全量补充） |
| 452–461 | `main` | 命令行三选一，`threadpool_limits(limits=4)` |

## 2.2 干预是怎么定义的（表 8 的四个设置）

`variants()`（79–91）先算出一个**标量**：

```
s² = Σ_k π_k Σ_d v_kd / (Σ_k π_k · D)      # 按先验加权的维度平均方差
```

然后固定均值、只改两件事：

| 设置 | 权重 | 方差 |
|---|---|---|
| `original` | 原值 | 原对角方差 |
| `uniform_weights` | 全部 1/10 | 原对角方差 |
| `shared_sphere` | 原值 | 全部替换为 `s²I` |
| `uniform_shared` | 全部 1/10 | 全部替换为 `s²I` |

`execute` 在第 337–349 行把 `protocol.json` **先写死**（`refit=False`、`means_fixed=True`、`s²` 的定义式、评分 dtype 与公式、评价口径），再开始算——"先定规则，后看结果"，这是可审计的关键。

## 2.3 三个自洽检查（被追问时最有说服力）

1. **项和恒等式**：`score_points` 里 `torch.testing.assert_close(sum(terms), ll, atol=1e-8, rtol=1e-10)`——把对数似然分解成四项且必须相加还原，防止"分数算错但看起来正常"。
2. **float32 vs float64**：`legacy_check` 用原 `gmm_estep`（展开式、float32）在同批行上重算，输出 `mean_ll_difference` 与 `assignment_disagreements`，证明"直接差分 float64"与"原实现"差异可忽略（报告 2.6 的 247.560221 优势因此不是精度假象）。
3. **最近均值恒等式**（`execute` 第 423–430 行）：等方差 + 均匀权重时，GMM 的硬分配必然等于"到冻结均值的最近邻"。代码用 `assert_array_equal(nearest, labels["uniform_shared"])` 直接断言——这既是实现正确性检查，也是"球形化后分区只由均值决定"的数学依据。

## 2.4 `verify_gmm_cpu.py`（113 行）：独立核验

| 行 | 检查 |
|---:|---|
| 21–29 | 源目录必须是"完整 CPU 补充"（`device=cpu`、`metric_dtype=float64`、`CPU_supplement_not_CUDA_replay`、四项干预都跑过、指标全 ok） |
| 29–34 | 15 个密封产物逐个 SHA-256 比对；输入哈希与 `features.npz`/`diagnostic_indices.npy` 固定值比对 |
| 35–45 | 项和恒等式、归档标签一致、`density_groups` 的均值差可复算 |
| 46–60 | 用 **scipy `norm.logpdf`** 在 32 随机 + 32 最低 Δ + 32 最高 Δ 行上独立重算密度与分配，与 `point_diagnostics.npz` 比对 |
| 62–78 | 用 **sklearn** 在同一口径（Silhouette 用 3000 行子集、CH/DB 全量）独立算三项指标，与 `summary` 比对（`rtol=1e-8`） |
| 79–90 | 标签层面的两两相等：`uniform_weights == original`、`shared_sphere == uniform_shared`，并用 `pairwise_distances_argmin_min` 验证最近均值 |
| 90–100 | 快照/源目录前后哈希不变，写 `verification.json` |

## 2.5 报告数字 ↔ 代码

| 报告 | 代码 |
|---|---|
| 表 7 两行（1083.0103 / 1330.5751 等） | `summary["archived_runs"]`（`objective` 字段）+ `density_groups` |
| "6612/56000 行不同、ARI 0.8762" | `changed_rows` 与 `archived_pair_ARI`（`align` 后统计） |
| 表 8 四行与 "1337 行改变" | `summary["interventions"][name]` 的 `changed_vs_special_aligned` 与三项指标 |
| 表 8 的"似然 1330.57 → −156.85" | `direct64_mean_log_density` |
| 表 7 与表 8 对同一设置 Silhouette 为 0.819941 / 0.819943 | 表 7 取 **GPU float32** 归档指标，表 8 取 **CPU float64** 重算指标，末位差异属精度来源不同，不是矛盾 |

---

# 三、哪些是复用课程框架、哪些是新增

| 环节 | 来源 |
|---|---|
| 候选拟合（KMeans/GMM 迭代、重启、选优） | **复用**课程 `main.py` / `train.py` / `evaluate.py`，P2 通过 `course_run(...)` 直接调用，`submission.py` 用快照副本 |
| 指标计算 | **复用** `evaluate_partition`（Silhouette 3000 行子集、CH/DB 全量） |
| 十种子配置与规模 | 新增（`p2_config.json`） |
| 环境/哈希/快照/防篡改 | 新增（`execute` 四道闸 + `smoke` 的两类拒绝测试） |
| 独立 ARI 复算与出图 | 新增（`ari_from_counts` 不用 sklearn） |
| 冻结干预、直接差分评分、项分解 | 新增（`variants` / `score_points` / `group_contributions`） |
| 独立核验（scipy 密度、sklearn 指标、最近均值） | 新增（`verify_gmm_cpu.py`） |

---

# 四、12 问速答

| # | 追问 | 回答 |
|---:|---|---|
| 1 | 十种子怎么保证不是挑的 | 种子在 `p2_config.json` 事前固定，报告与代码同一份；`describe()` 保留全部 10 个值，出图时"每个种子一个点"、不丢点 |
| 2 | 60 候选 180 重启怎么算的 | 2 方法 × 3 个 K × 10 种子 = 60；每个候选 `n_init=3` → 180 |
| 3 | 为什么 45 对 ARI 不能当 45 次独立试验 | 45 对来自同一组 10 次拟合，样本相关；这条写进了 `summary.json` 的 caveats |
| 4 | 内部重启和外部种子什么区别 | `n_init=3` 是同一候选内部的 3 次初始化选优；种子是 10 次独立的候选拟合 |
| 5 | 为什么只测 K=8/10/12 | 邻域检验，事前固定；不覆盖全部 8 个 K，caveats 已声明 |
| 6 | ARI 为什么自己实现 | 避免"用被检验的库检验自己"；300 对与 sklearn 差 < 1e-12 |
| 7 | 怎么保证没改原产物 | `analyze` 前后比 `artifact_hashes.json`；`verify` 前后比全目录哈希 |
| 8 | s² 为什么是这个式子 | 按先验加权的维度平均方差；先写进 `protocol.json` 再算，未按结果调 |
| 9 | 为什么只改权重/方差、不改均值 | 冻结均值才能把"分区变化"归因到权重与协方差，而不是又换了一组中心 |
| 10 | 为什么球形化后分配等于最近均值 | 等方差 + 均匀权重时后验 ∝ exp(−‖x−μ‖²/2s²)，argmax 即最近均值；代码里有断言 |
| 11 | 高似然为什么不能说明分区更好 | 似然评的是密度拟合，Silhouette/CH/DB 评的是硬分区几何；宽方差能抬高前者而不改善后者 |
| 12 | 为什么用 CPU float64 重算 | 排除 float32 展开式评分的舍入影响；同时明确声明"不是 CUDA 回放" |

---

# 五、复现命令与产物

```bash
cd LABs/LAB2/code/q2_clustering

# P2：正式拟合（必须 Slurm + A100）→ 本地只读分析 → 出图
sbatch run_p2_T0016.sbatch
python p2_robustness.py analyze --source outputs_T0016_<stamp>_<jobid>/p2 --output outputs_T0016_<stamp>_<jobid>/p2_analysis_local
python analyze_p2_results.py --source outputs_T0016_<stamp>_<jobid> --output outputs_T0017_<stamp>

# P2：不占算力的冒烟（90×2 合成数据，8 候选/16 重启）
python p2_robustness.py smoke --output outputs_T0016_local_smoke_<stamp>

# GMM：本地 3000 行诊断 / CUDA 全量 / CPU float64 全量
python gmm_anomaly.py local --output outputs_T0023_local_<stamp>
sbatch run_gmm_anomaly_T0023.sbatch          # CUDA 版，本次未执行
python gmm_anomaly.py cpu   --output outputs_T0024_cpu_<stamp>
python verify_gmm_cpu.py --source outputs_T0024_cpu_<stamp> --output outputs_T0024_cpu_verification_<stamp>
```

前提：`conda activate ai26`（本机默认 `python` 没有 torch）；`sbatch` 脚本自己会 `conda activate ai26`、断言 CUDA 与 A100、`tee` 日志并检查 `PIPESTATUS`。

产物：`p2/experiment/`（课程管线原样输出）、`p2_analysis/`（六个 CSV + `summary.json/md`）、`p2_metrics.png`、`p2_stability.png`；GMM 侧 `protocol.json`、`point_diagnostics.npz`、`intervention_labels.npz`、`summary.json`、`gmm_anomaly_interventions.png`、`verification.json`。

---

# 附录：全文

## A `p2_config.json`

```json
{
  "dtype": "float32",
  "candidate_k": [8, 10, 12],
  "seeds": [17, 42, 123, 2026, 20261123, 7, 11, 29, 101, 314],
  "n_init": 3,
  "kmeans_max_iter": 200,
  "kmeans_tol": 0.0001,
  "gmm_max_iter": 100,
  "gmm_tol": 0.0001,
  "reg_covar": 0.0001,
  "standardize": false,
  "silhouette_sample_size": 3000,
  "silhouette_seed": 20261011,
  "selection_metric": "silhouette",
  "threads": 4
}
```

## B `p2_robustness.py`

```python
"""P2 supplementary experiment: fixed ten-seed fits and read-only partition analysis.

Reuses the course pipeline without modifying submission.py or the original config.
Formal fitting is restricted to Slurm/A100. Analysis never refits or recomputes
CUDA quality metrics; it reads saved metrics and computes label-only ARI on CPU.
"""
import argparse
import csv
import itertools
import json
import os
import platform
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

import extras
from main import run as course_run
from utils import data, results

PACKAGE = Path(__file__).resolve().parent
CONFIG = PACKAGE / "p2_config.json"
INPUT = PACKAGE / "data/features.npz"
INPUT_SHA256 = "a07578f6e1ab9d17667b987b25b1b9bc1f06a5f1f678a127e31dc78bc5ff0b38"
SOURCES = ("p2_robustness.py", "p2_config.json", "run_p2_T0016.sbatch",
           "submission.py", "main.py", "extras.py", "train.py", "evaluate.py",
           "utils/__init__.py", "utils/data.py", "utils/results.py", "utils/runtime.py")
METHODS = ("kmeans", "gmm")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashes(root):
    return {path.relative_to(root).as_posix(): results.sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file()
            and path != root / "artifact_hashes.json"}


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    valid = np.asarray([x for x in values if x is not None], dtype=np.float64)
    require(bool(np.isfinite(valid).all()), "nonfinite statistic")
    return dict(n=len(valid), complete=len(valid) == len(values),
                min=float(valid.min()) if len(valid) else None,
                median=float(np.median(valid)) if len(valid) else None,
                max=float(valid.max()) if len(valid) else None,
                mean=float(valid.mean()) if len(valid) else None,
                std=float(valid.std(ddof=1)) if len(valid) > 1 else None)


def collect(source):
    """Validate every candidate, not only the pipeline's exported winner."""
    recorded_hashes = read_json(source / "artifact_hashes.json")
    require(recorded_hashes == hashes(source), "artifact inventory/hash mismatch")
    meta = read_json(source / "p2_manifest.json")
    require(meta["status"] == "finished", "run did not finish normally")
    require(meta["source_hashes"] == {name: results.sha256(source / "source_snapshot" / name)
                                    for name in SOURCES}, "source snapshot mismatch")
    experiment = source / "experiment"
    report = read_json(experiment / "results.json")
    cfg = data.validate_config(read_json(experiment / "config.json"),
                               development=meta["development"])
    expected_cfg = data.validate_config(meta["configuration"], development=meta["development"])
    require(cfg == expected_cfg == report["config"], "configuration mismatch")
    require(read_json(experiment / "plan.json") == report["plan"], "plan mismatch")
    plan = report["plan"]
    require(plan["input_sha256"] == meta["input_sha256"], "input identity mismatch")
    require(plan["development"] == meta["development"], "development identity mismatch")
    require(plan["device"] == meta["device"], "device identity mismatch")
    require(plan["implementation_sha256"] == meta["source_hashes"]["submission.py"],
            "implementation identity mismatch")
    for name in ("config.json", "fit_config.json"):
        field = "config_sha256" if name == "config.json" else "fit_config_sha256"
        require(results.sha256(experiment / name) == plan[field], f"{name} mismatch")
    require(read_json(experiment / "fit_config.json") == cfg, "fit config differs")
    if not meta["development"]:
        require(meta["input_sha256"] == INPUT_SHA256 and meta["device"] == "cuda",
                "formal input/device differs from P2 protocol")
        require(cfg == data.load_config(source / "source_snapshot/p2_config.json"),
                "formal P2 config differs from source snapshot")
    rows = read_json(experiment / "runs.json")
    require(rows == report["runs"], "runs.json/results.json mismatch")
    expected = {(m, k, s) for m in METHODS for k in cfg["candidate_k"] for s in cfg["seeds"]}
    observed = [(r["method"], r["k"], r["seed"]) for r in rows]
    require(len(observed) == len(expected) and set(observed) == expected,
            "missing, duplicate or unexpected planned candidate")
    n_samples = meta["n_samples"]
    indices = np.load(experiment / "diagnostic_indices.npy", allow_pickle=False)
    expected_indices = np.sort(np.random.default_rng(cfg["silhouette_seed"]).choice(
        n_samples, cfg["silhouette_sample_size"], replace=False))
    require(np.array_equal(indices, expected_indices), "Silhouette subset mismatch")
    partitions, restart_rows, candidate_rows = {}, [], []
    for row in rows:
        key = f'{row["method"]}_k{row["k"]}_seed{row["seed"]}'
        require(row["key"] == key, "invalid candidate key")
        folder = experiment / "candidates" / key
        fit = read_json(folder / "fit.json")
        require(all(row.get(k) == v for k, v in fit["run"].items()), f"{key}: fit record mismatch")
        require(len(fit["restarts"]) == cfg["n_init"], f"{key}: missing restart records")
        require([x["restart"] for x in fit["restarts"]] == list(range(cfg["n_init"])),
                f"{key}: restart identity mismatch")
        for restart in fit["restarts"]:
            restart_rows.append(dict(key=key, method=row["method"], k=row["k"], seed=row["seed"],
                **{name: restart.get(name) for name in ("restart", "restart_seed", "n_iter",
                   "converged", "stop_reason", "objective", "likelihood_decreases", "error")}))
        item = {name: row.get(name) for name in ("key", "method", "k", "seed", "status",
                "actual_k", "converged", "stop_reason", "best_restart", "n_iter", "elapsed_seconds", "error")}
        if row["status"] == "succeeded":
            for filename, field in (("clusters.npy", "clusters_sha256"), ("model.npz", "model_sha256")):
                require(results.sha256(folder / filename) == row[field], f"{key}: {filename} hash mismatch")
            labels = np.load(folder / "clusters.npy", allow_pickle=False)
            require(labels.shape == (n_samples,) and labels.dtype == np.int32 and
                    bool((labels >= 0).all()) and bool((labels < row["k"]).all()),
                    f"{key}: invalid labels")
            ids, sizes = np.unique(labels, return_counts=True)
            require(len(ids) == row["actual_k"] and sizes.tolist() == row["cluster_sizes"]
                    and ids.tolist() == row["cluster_ids"], f"{key}: cluster sizes mismatch")
            partitions[key] = labels
            item.update(min_size=int(sizes.min()), max_size=int(sizes.max()),
                        cluster_sizes=json.dumps(sizes.tolist()))
        for metric in data.METRICS:
            saved = row.get("metrics", {}).get(metric, {})
            value = row.get(metric)
            require((saved.get("status") == "ok" and value is not None and
                     np.isfinite(value) and value == saved.get("value")) or
                    (saved.get("status") != "ok" and value is None), f"{key}: {metric} record invalid")
            item[metric] = value
            item[metric + "_status"] = saved.get("status", "fit_failed")
        candidate_rows.append(item)
    return meta, cfg, report, rows, partitions, restart_rows, candidate_rows


def analyze(source, output):
    source = Path(source).resolve()
    meta, cfg, report, rows, partitions, restarts, candidates = collect(source)
    output = Path(output).resolve()
    require(output != source and source not in output.parents, "analysis output must be outside source")
    output = results.create_output(output)
    grouped, ari_pairs, cross_pairs, winners, paired = [], [], [], [], []
    by_identity = {(r["method"], r["k"], r["seed"]): r for r in rows}
    for method in METHODS:
        for k in cfg["candidate_k"]:
            members = [by_identity[method, k, s] for s in cfg["seeds"]]
            group_pairs = []
            for a, b in itertools.combinations(members, 2):
                value = (float(adjusted_rand_score(partitions[a["key"]], partitions[b["key"]]))
                         if a["key"] in partitions and b["key"] in partitions else None)
                record = dict(method=method, k=k, seed_a=a["seed"], seed_b=b["seed"], ari=value)
                ari_pairs.append(record)
                group_pairs.append(value)
            grouped.append(dict(method=method, k=k, planned=len(members),
                successful=sum(r["status"] == "succeeded" for r in members),
                selected_nonconverged=sum(r["status"] == "succeeded" and not r["converged"] for r in members),
                failed_seeds=[r["seed"] for r in members if r["status"] != "succeeded"],
                actual_k=[r.get("actual_k") for r in members],
                metrics={name: describe([r.get(name) for r in members]) for name in data.METRICS},
                ari=describe(group_pairs)))
        for seed in cfg["seeds"]:
            members = [by_identity[method, k, seed] for k in cfg["candidate_k"]]
            complete = all(r.get("silhouette") is not None for r in members)
            best = max(r["silhouette"] for r in members) if complete else None
            tied = [r["k"] for r in members if abs(r["silhouette"] - best) <= 1e-6] if complete else []
            winners.append(dict(method=method, seed=seed, eligible=complete,
                tied_k=json.dumps(tied), chosen_k=min(tied) if tied else None,
                **{f'k{r["k"]}': r.get("silhouette") for r in members}))
    for k in cfg["candidate_k"]:
        for seed in cfg["seeds"]:
            a, b = (by_identity[m, k, seed] for m in METHODS)
            cross_pairs.append(dict(k=k, seed=seed, ari=(float(adjusted_rand_score(
                partitions[a["key"]], partitions[b["key"]]))
                if a["key"] in partitions and b["key"] in partitions else None)))
            paired.append(dict(k=k, seed=seed, **{metric + "_kmeans_minus_gmm":
                a[metric] - b[metric] if a.get(metric) is not None and b.get(metric) is not None else None
                for metric in data.METRICS}))
    all_success = all(r["status"] == "succeeded" and all(r.get(m) is not None for m in data.METRICS) for r in rows)
    summary = dict(development=meta["development"], all_candidates_and_metrics_ok=all_success,
        planned_candidates=len(rows), planned_restarts=len(rows) * cfg["n_init"],
        successful_candidates=len(partitions), failed_restarts=sum(r["stop_reason"] == "failed" for r in restarts),
        nonconverged_restarts=sum(r["stop_reason"] != "failed" and not r["converged"] for r in restarts),
        configuration=cfg, groups=grouped, pipeline_selection=report["selection"],
        k_win_counts={method: {str(k): sum(r["method"] == method and r["chosen_k"] == k for r in winners)
                              for k in cfg["candidate_k"]} for method in METHODS},
        source=str(source), source_hashes_sha256=results.sha256(source / "artifact_hashes.json"),
        caveats=["45 ARI pairs share 10 fitted runs, not 45 independent trials.",
                 "n_init=3 is internal restart selection, not three external seeds.",
                 "Only the K=8/10/12 neighborhood is tested in formal P2.",
                 "ARI stability and internal metrics do not prove hidden-label accuracy.",
                 "Recorded fitting times are not a controlled runtime benchmark.",
                 "Positive KMeans-minus-GMM favors KMeans for silhouette/CH; negative favors it for DB.",
                 "Analysis reads saved quality metrics; it does not recompute GPU metrics.",
                 "The pipeline export is experimental and does not replace the original final labels."])
    for name, records in (("candidates", candidates), ("restarts", restarts),
                          ("within_method_ari", ari_pairs), ("cross_method_ari", cross_pairs),
                          ("per_seed_k", winners), ("paired_method_metrics", paired)):
        write_csv(output / (name + ".csv"), records)
    results.save_json(output / "summary.json", summary)
    lines = ["# P2 machine summary", "", f"Development: {meta['development']}",
             f"Candidates: {len(partitions)}/{len(rows)}; all metrics valid: {all_success}", "",
             "| Method | K | Success | Silhouette median (min, max) | ARI min / median / max |", "|---|---|---|---|---|"]
    for group in grouped:
        score, ari = group["metrics"]["silhouette"], group["ari"]
        lines.append(f"| {group['method']} | {group['k']} | {group['successful']}/{group['planned']} | "
                     f"{score['median']} ({score['min']}, {score['max']}) | {ari['min']} / {ari['median']} / {ari['max']} |")
    lines += ["", *summary["caveats"]]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    require(read_json(source / "artifact_hashes.json") == hashes(source), "analysis modified source")
    print(json.dumps(dict(output=str(output), successful=len(partitions), planned=len(rows),
                          all_metrics_ok=all_success), indent=2))
    return summary


def execute(output, *, development=False, input_path=INPUT, config_path=CONFIG):
    if not development:
        require(bool(os.environ.get("SLURM_JOB_ID")), "formal run requires a Slurm job")
        require(torch.cuda.is_available(), "formal run requires CUDA; no CPU fallback")
        require("A100" in torch.cuda.get_device_name(0), "formal run requires A100")
        require(results.sha256(input_path) == INPUT_SHA256, "formal feature hash changed")
        require(data.load_config(config_path) == data.load_config(CONFIG), "formal P2 config changed")
    cfg = data.load_config(config_path, development=development)
    device = "cpu" if development else "cuda"
    output = results.create_output(output)
    snapshot = output / "source_snapshot"
    for name in SOURCES:
        destination = snapshot / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACKAGE / name, destination)
    source_hashes = {name: results.sha256(PACKAGE / name) for name in SOURCES}
    meta = dict(task="T0016", development=development, device=device, configuration=cfg,
        input_sha256=results.sha256(input_path),
        n_samples=90 if development else 56000,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, source_hashes=source_hashes, status="running")
    results.save_json(output / "p2_manifest.json", meta)
    try:
        code = course_run(config_path, output / "experiment", device, input_path=input_path,
                          implementation_path=snapshot / "submission.py", development=development)
        experiment = output / "experiment"
        if (experiment / "clusters.npy").exists():
            audit = extras.check_output(SimpleNamespace(output=experiment, input=input_path, development=development))
            results.save_json(output / "export_check.json", audit)
        require(source_hashes == {name: results.sha256(PACKAGE / name) for name in SOURCES}, "source changed during run")
        meta.update(status="finished", pipeline_exit_code=code)
    except Exception as error:
        meta.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        results.save_json(output / "p2_manifest.json", meta)
        results.save_json(output / "artifact_hashes.json", hashes(output))
    return code


def smoke(output):
    output = results.create_output(output)
    rng = np.random.default_rng(2311)
    X = np.concatenate([rng.normal((c, 0), .15, (30, 2)) for c in (-5, 0, 5)]).astype(np.float32)
    input_path = output / "toy.npz"
    np.savez(input_path, X=X)
    cfg = data.load_config(CONFIG)
    cfg.update(candidate_k=[2, 3], seeds=[17, 42], n_init=2,
               kmeans_max_iter=30, gmm_max_iter=50, silhouette_sample_size=60, threads=1)
    config_path = output / "toy_config.json"
    results.save_json(config_path, cfg)
    require(execute(output / "run", development=True, input_path=input_path, config_path=config_path) == 0, "toy pipeline failed")
    summary = analyze(output / "run", output / "analysis")
    require(summary["all_candidates_and_metrics_ok"] and summary["planned_candidates"] == 8
            and summary["planned_restarts"] == 16, "toy candidate/restart coverage failed")
    labels = np.array([0, 0, 1, 1, 2, 2])
    require(adjusted_rand_score(labels, (labels + 1) % 3) == 1, "ARI label permutation failed")
    require(adjusted_rand_score(labels, [0, 1, 0, 1, 0, 1]) < 0, "ARI distinct partition failed")
    # Keep damaged fixtures in this ignored smoke directory for inspection.
    damaged = output / "damaged_fixture"
    shutil.copytree(output / "run", damaged)
    target = next((damaged / "experiment/candidates").glob("*/clusters.npy"))
    with target.open("ab") as stream:
        stream.write(b"corrupted")
    try:
        collect(damaged)
    except ValueError as error:
        require("hash mismatch" in str(error), "wrong corruption rejection")
    else:
        raise AssertionError("tampering accepted")
    shutil.copyfile(output / "run" / target.relative_to(damaged), target)
    records = read_json(damaged / "experiment/runs.json")[:-1]
    results.save_json(damaged / "experiment/runs.json", records)
    report = read_json(damaged / "experiment/results.json")
    report["runs"] = records
    results.save_json(damaged / "experiment/results.json", report)
    results.save_json(damaged / "artifact_hashes.json", hashes(damaged))
    try:
        collect(damaged)
    except ValueError as error:
        require("planned candidate" in str(error), "wrong missing-seed rejection")
    else:
        raise AssertionError("missing candidate accepted")
    print("SMOKE PASSED: 8 toy candidates / 16 restarts; export/provenance; ARI; tamper and missing-seed rejection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "smoke", "analyze"):
        command = sub.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "analyze":
            command.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args.output)
        return 0
    if args.command == "analyze":
        return 0 if analyze(args.source, args.output)["all_candidates_and_metrics_ok"] else 1
    return execute(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
```

## C `analyze_p2_results.py`

```python
"""T0017: verify retrieved P2 files, independently audit ARI and make figures.

No fitting, GPU execution or quality-metric replay. Original artifacts are read-only.
"""
import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

import extras
import p2_robustness as p2
from utils import results


def inventory(root):
    return {f.relative_to(root).as_posix(): results.sha256(f)
            for f in sorted(root.rglob("*")) if f.is_file()}


def contingency(a, b):
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    table = np.zeros((int(a.max()) + 1, int(b.max()) + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    return table


def ari_from_counts(a, b):
    """Independent contingency formula (not sklearn's metric implementation)."""
    table = contingency(a, b)
    choose2 = lambda x: np.sum(x * (x - 1) // 2)
    observed = float(choose2(table))
    left, right = float(choose2(table.sum(axis=1))), float(choose2(table.sum(axis=0)))
    total = len(a) * (len(a) - 1) / 2
    expected = left * right / total
    upper = (left + right) / 2
    return 1.0 if upper == expected else (observed - expected) / (upper - expected)


def aligned_difference(a, b, subset):
    table = contingency(a, b)
    left, right = linear_sum_assignment(-table)
    _, ca = np.unique(a, return_inverse=True)
    _, cb = np.unique(b, return_inverse=True)
    mapping = np.full(table.shape[1], -1, dtype=np.int64)
    mapping[right] = left
    changed = np.flatnonzero(ca != mapping[cb])
    return dict(ari=float(adjusted_rand_score(a, b)), different_rows=len(changed),
                different_fraction=float(len(changed) / len(a)),
                different_subset_rows=len(np.intersect1d(changed, subset)))


def run(source, output):
    source = source.resolve()
    output = output.resolve()
    p2.require(source != output and source not in output.parents, "output must be outside source")
    original = inventory(source)
    output = results.create_output(output)
    summary = p2.analyze(source / "p2", output / "analysis")
    experiment = source / "p2/experiment"
    meta, cfg, report, rows, labels, restarts, _ = p2.collect(source / "p2")
    p2.require(not meta["development"] and len(rows) == 60 and len(restarts) == 180,
               "expected formal P2 60-candidate/180-restart output")
    source_checks = {}
    for name in p2.SOURCES:
        snapshot = (source / "p2/source_snapshot" / name).read_bytes().replace(b"\r\n", b"\n")
        local = (p2.PACKAGE / name).read_bytes().replace(b"\r\n", b"\n")
        source_checks[name] = snapshot == local
    p2.require(all(source_checks.values()), "local/snapshot code mismatch after newline normalization")
    audit = extras.check_output(SimpleNamespace(output=experiment, input=p2.INPUT, development=False))
    cluster_manifest = p2.read_json(experiment / "manifest.json")
    p2.require(cluster_manifest["completed_runs"] == cluster_manifest["successful_fits"] == 60
               and cluster_manifest["status"] == "completed", "unexpected experiment manifest")
    saved_summary = p2.read_json(source / "p2_analysis/summary.json")
    p2.require({k: v for k, v in summary.items() if k != "source"} ==
               {k: v for k, v in saved_summary.items() if k != "source"}, "cluster/local summary mismatch")
    csv_equal = {name: (source / "p2_analysis" / name).read_bytes() == (output / "analysis" / name).read_bytes()
                 for name in ("candidates.csv", "restarts.csv", "within_method_ari.csv",
                              "cross_method_ari.csv", "per_seed_k.csv", "paired_method_metrics.csv")}
    p2.require(all(csv_equal.values()), "cluster/local CSV mismatch")
    ari_errors = []
    for method in p2.METHODS:
        for k in cfg["candidate_k"]:
            members = [labels[f"{method}_k{k}_seed{s}"] for s in cfg["seeds"]]
            for a, b in itertools.combinations(members, 2):
                ari_errors.append(abs(ari_from_counts(a, b) - adjusted_rand_score(a, b)))
    subset = np.load(experiment / "diagnostic_indices.npy", allow_pickle=False)
    comparisons = []
    for k in cfg["candidate_k"]:
        for seed in cfg["seeds"]:
            a, b = (labels[f"{method}_k{k}_seed{seed}"] for method in p2.METHODS)
            ari_errors.append(abs(ari_from_counts(a, b) - adjusted_rand_score(a, b)))
            comparisons.append(dict(k=k, seed=seed, **aligned_difference(a, b, subset)))
    p2.require(max(ari_errors) < 1e-12 and len(ari_errors) == 300, "independent ARI audit failed")
    identities = {(r["method"], r["k"], r["seed"]): r for r in rows}
    margins, wins = [], []
    for method in p2.METHODS:
        for seed in cfg["seeds"]:
            for k in (8, 12):
                margins.append(dict(method=method, seed=seed, neighbor_k=k,
                    silhouette_k10_minus_neighbor=identities[method, 10, seed]["silhouette"] -
                                                  identities[method, k, seed]["silhouette"]))
            for metric in p2.data.METRICS:
                candidates = [identities[method, k, seed] for k in cfg["candidate_k"]]
                function = min if metric == "davies_bouldin" else max
                best = function(r[metric] for r in candidates)
                tied = sorted(r["k"] for r in candidates if abs(r[metric] - best) <= 1e-6)
                wins.append(dict(method=method, seed=seed, metric=metric, chosen_k=tied[0], tied_k=json.dumps(tied)))
    baseline = p2.PACKAGE / "outputs_eval_T0008_20261119_223025_177703"
    baseline_checks = []
    baseline_hash = results.sha256(baseline / "clusters.npy")
    for method in p2.METHODS:
        for k in cfg["candidate_k"]:
            for seed in (17, 42):
                key = f"{method}_k{k}_seed{seed}"
                old = np.load(baseline / "candidates" / key / "clusters.npy", allow_pickle=False)
                baseline_checks.append(dict(key=key, ari=float(adjusted_rand_score(old, labels[key]))))
    old_selected = np.load(baseline / "clusters.npy", allow_pickle=False)
    new_selected = np.load(experiment / "clusters.npy", allow_pickle=False)
    selected_comparison = aligned_difference(old_selected, new_selected, subset)
    p2.write_csv(output / "cross_method_alignment.csv", comparisons)
    p2.write_csv(output / "silhouette_margins.csv", margins)
    p2.write_csv(output / "all_metric_k_wins.csv", wins)
    p2.write_csv(output / "baseline_partition_checks.csv", baseline_checks)
    details = dict(quality_metrics_recomputed=False, optimizer_updates=0,
        total_ari_checked=len(ari_errors), independent_ari_max_abs_error=max(ari_errors),
        source_snapshot_normalized_equal=source_checks, cluster_local_csv_equal=csv_equal,
        exported_output_check=audit, hashed_artifacts=len(p2.read_json(source / "p2/artifact_hashes.json")),
        original_files=len(original), original_unchanged=False,
        baseline_clusters_sha256=baseline_hash, p2_clusters_sha256=results.sha256(experiment / "clusters.npy"),
        baseline_vs_p2_export=selected_comparison,
        baseline_same_seed_partition_ari=baseline_checks,
        pipeline_selection=report["selection"], elapsed_seconds=report["elapsed_seconds"],
        restart_stop_reasons={method: {str(k): {reason: sum(r["method"] == method and r["k"] == k
            and r["stop_reason"] == reason for r in restarts) for reason in sorted({r["stop_reason"] for r in restarts})}
            for k in cfg["candidate_k"]} for method in p2.METHODS})
    # Show every seed; no seed is dropped from the plotted quality distribution.
    colors = dict(kmeans="#1766a3", gmm="#cf6817")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    for ax, metric, title in zip(axes, p2.data.METRICS, ("Silhouette (higher)", "CH (higher)", "DB (lower)")):
        for method, offset in (("kmeans", -.16), ("gmm", .16)):
            means = []
            for index, k in enumerate(cfg["candidate_k"]):
                values = [identities[method, k, s][metric] for s in cfg["seeds"]]
                ax.scatter(index + offset + np.linspace(-.055, .055, len(values)), values,
                           s=22, color=colors[method], alpha=.7)
                means.append(np.mean(values))
            ax.plot(np.arange(3) + offset, means, marker="D", label=method, color=colors[method], linewidth=1)
        ax.set(xticks=np.arange(3), xticklabels=cfg["candidate_k"], xlabel="K", title=title)
        ax.grid(axis="y", alpha=.2)
        if metric == "calinski_harabasz":
            ax.set_yscale("log")
    axes[0].legend()
    fig.suptitle("P2 / Job190299: 10 seeds per group, n_init=3; dots=seeds, diamonds=means")
    fig.tight_layout()
    fig.savefig(output / "p2_metrics.png", dpi=180)
    plt.close(fig)
    matrix_labels = [f"{m}_k10_seed{s}" for m in p2.METHODS for s in cfg["seeds"]]
    matrix = np.asarray([[adjusted_rand_score(labels[a], labels[b]) for b in matrix_labels] for a in matrix_labels])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    groups = summary["groups"]
    axes[0].scatter(np.arange(6), [g["ari"]["median"] for g in groups], marker="D", label="median")
    axes[0].scatter(np.arange(6), [g["ari"]["min"] for g in groups], marker="v", label="minimum")
    axes[0].set(xticks=np.arange(6), xticklabels=[f"{g['method']}\nK={g['k']}" for g in groups],
                ylim=(.55, 1.02), ylabel="Pairwise ARI", title="Within group: all 45 seed pairs")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(axis="y", alpha=.2)
    axes[0].legend()
    im = axes[1].imshow(matrix, vmin=.87, vmax=1, cmap="viridis")
    tick_labels = [f"{'KM' if m == 'kmeans' else 'GM'}:{s}" for m in p2.METHODS for s in cfg["seeds"]]
    axes[1].set(xticks=range(20), yticks=range(20), xticklabels=tick_labels, yticklabels=tick_labels,
                title="K=10: within and cross method ARI")
    axes[1].tick_params(axis="both", labelsize=6.5)
    plt.setp(axes[1].get_xticklabels(), rotation=90)
    axes[1].axhline(9.5, color="white", linewidth=.8)
    axes[1].axvline(9.5, color="white", linewidth=.8)
    fig.colorbar(im, ax=axes[1], shrink=.8)
    fig.tight_layout()
    fig.savefig(output / "p2_stability.png", dpi=180)
    plt.close(fig)
    p2.require(original == inventory(source), "original run changed during analysis")
    p2.require(baseline_hash == results.sha256(baseline / "clusters.npy"), "baseline export changed")
    details["original_unchanged"] = True
    results.save_json(output / "verification.json", details)
    print(json.dumps(dict(output=str(output), artifacts_verified=details["hashed_artifacts"],
                          original_files_unchanged=len(original), independent_ari_error=max(ari_errors),
                          export_comparison=selected_comparison), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
```

## D `gmm_anomaly.py`

```python
"""Frozen GMM diagnostics; no fitting, no changes to assignment implementation.

local: archived labels/parameters/PCA + fixed 3000-row CPU density diagnosis.
run: Slurm CUDA full-row density diagnosis and frozen 2x2 interventions.
cpu: explicitly authorized full-row CPU supplement, float64 geometry metrics.
All modes use direct (x-mu)^2 float64 scores; metrics in run use original
float32 CUDA evaluation kernels and original common silhouette subset.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
import torch
from threadpoolctl import threadpool_limits

PACKAGE = Path(__file__).resolve().parent
P2 = PACKAGE / "outputs_T0016_20261123_224500_190299/p2/experiment"
PCA = PACKAGE / "outputs_T0020_20261124_01"
FEATURES = PACKAGE / "data/features.npz"
KEYS = ("gmm_k10_seed17", "gmm_k10_seed20261123")
FEATURE_HASH = "a07578f6e1ab9d17667b987b25b1b9bc1f06a5f1f678a127e31dc78bc5ff0b38"
INDEX_HASH = "70d72e904d21c308ec6d82b35d9dbbfe4b79a16c2d317305205726bb0ed5b60a"
MODEL_HASHES = (
    "d93983ab450192513f02a77d8de5aca4c9ebb06155a7ab07c4cf8ca334444ff0",
    "30cec0cdb7fc01f8f529bbe7642f9fffcd2dcab4f9f6c327979a2bd4d7181f15")
LABEL_HASHES = (
    "9d98f7c06a7176051bd1e5c70731c1ae706047df34e2eb2771ce47cab93435dc",
    "cd48d86588beb1ea205192d64eb6385f53443b70a17c8c18512d1e1a7d53833a")
TERMS = ("weight", "normalization", "mahalanobis", "entropy")
VARIANTS = ("original", "uniform_weights", "shared_sphere", "uniform_shared")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False) + "\n", encoding="utf-8")


def align(reference, labels, k=10):
    """Maximum overlap permutation. The reference is NOT ground truth."""
    table = np.zeros((k, k), dtype=np.int64)
    np.add.at(table, (reference, labels), 1)
    left, right = linear_sum_assignment(-table)
    mapping = np.empty(k, dtype=np.int64)
    mapping[right] = left
    aligned = mapping[labels]
    return aligned, mapping, table[:, np.argsort(mapping)]


def variants(model):
    """Predefined scalar: prior-weighted mean original variance across dimensions.

    Fixed before effects are evaluated, no tuning, no re-estimation of means.
    """
    w, mu, v = [model[n].astype(np.float64) for n in ("weights", "means", "variances")]
    sphere = float(np.sum(w[:, None] * v) / (w.sum() * v.shape[1]))
    uniform = np.full_like(w, 1 / len(w))
    shared = np.full_like(v, sphere)
    return dict(original=(w, mu, v), uniform_weights=(uniform, mu, v),
                shared_sphere=(w, mu, shared), uniform_shared=(uniform, mu, shared)), sphere


@torch.no_grad()
def score_points(X, parameters, device="cpu", batch=256):
    """Stable direct-difference scores and exact responsibility decomposition.

    q=log(weight) - .5*sum(log(2pi*v)) - .5*sum((x-mu)^2/v).
    log p = E_r[log weight] + E_r[log normalization]
            + E_r[-.5 Mahalanobis] + H(r).
    No quadratic expansion; never subtract large similar squared norms.
    """
    w, mu, v = [torch.as_tensor(a, dtype=torch.float64, device=device) for a in parameters]
    require(bool((w > 0).all() and (v > 0).all()), "nonpositive GMM parameters")
    logw = w.log()
    normalizer = -.5 * (v.log().sum(1) + mu.shape[1] * math.log(2 * math.pi))
    chunks = {key: [] for key in ("ll", "labels", *TERMS)}
    for start in range(0, len(X), batch):
        x = torch.as_tensor(X[start:start + batch], dtype=torch.float64, device=device)
        distance = -.5 * ((x[:, None, :] - mu[None, :, :]).square() / v).sum(2)
        q = logw + normalizer + distance
        ll = torch.logsumexp(q, 1)
        logr = q - ll[:, None]
        r = logr.exp()
        values = dict(ll=ll, labels=q.argmax(1), weight=(r * logw).sum(1),
                      normalization=(r * normalizer).sum(1),
                      mahalanobis=(r * distance).sum(1), entropy=-(r * logr).sum(1))
        torch.testing.assert_close(r.sum(1), torch.ones_like(ll), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(sum(values[t] for t in TERMS), ll, atol=1e-8, rtol=1e-10)
        for key, val in values.items():
            require(bool(torch.isfinite(val).all()), "nonfinite score " + key)
            chunks[key].append(val.cpu().numpy())
    return {key: np.concatenate(values) for key, values in chunks.items()}


def legacy_check(X, model, stable, implementation, device):
    """Same rows for float32 expanded and float64 direct scores, no refit.

    Full mode deliberately calls the original E-step once on all rows, matching
    original matrix shapes; GPU/library versions may still affect replay.
    """
    X32 = torch.as_tensor(X, dtype=torch.float32, device=device)
    args = [torch.as_tensor(model[n], dtype=torch.float32, device=device)
            for n in ("weights", "means", "variances")]
    with torch.no_grad():
        r, ll = implementation.gmm_estep(X32, *args)
    require(bool(torch.isfinite(r).all()) and math.isfinite(float(ll)), "legacy E-step nonfinite")
    return dict(expanded_float32_mean_ll=float(ll), direct_float64_mean_ll=float(stable["ll"].mean()),
                mean_ll_difference=float(ll) - float(stable["ll"].mean()),
                assignment_disagreements=int(np.count_nonzero(r.argmax(1).cpu().numpy() != stable["labels"])),
                maximum_responsibility_sum_error=float((r.sum(1) - 1).abs().max()))


def group_contributions(normal, special, changed):
    delta = special["ll"] - normal["ll"]
    answer = {}
    for name, mask in (("all", np.ones(len(delta), bool)), ("changed", changed), ("unchanged", ~changed)):
        n = int(mask.sum())
        answer[name] = dict(n=n, mean_delta_ll=float(delta[mask].mean()) if n else None,
                            median_delta_ll=float(np.median(delta[mask])) if n else None,
                            delta_quantiles_05_95_99=np.quantile(delta[mask], [.05, .95, .99]).tolist() if n else None,
                            sum_delta_ll=float(delta[mask].sum()),
                            contribution_to_total_mean=float(delta[mask].sum() / len(delta)),
                            positive_fraction=float((delta[mask] > 0).mean()) if n else None,
                            terms={t: float((special[t][mask] - normal[t][mask]).sum() / len(delta)) for t in TERMS})
    np.testing.assert_allclose(sum(answer[g]["contribution_to_total_mean"] for g in ("changed", "unchanged")),
                               delta.mean(), atol=1e-9)
    return answer


def source_equal(a, b):
    return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")


def load_inputs(p2, pca):
    paths = [FEATURES, p2 / "runs.json", p2 / "plan.json", p2 / "config.json",
             p2 / "diagnostic_indices.npy"]
    require(digest(FEATURES) == FEATURE_HASH and digest(paths[-1]) == INDEX_HASH, "input identity mismatch")
    plan, cfg = read_json(p2 / "plan.json"), read_json(p2 / "config.json")
    require(plan["input_sha256"] == FEATURE_HASH and not cfg["standardize"]
            and cfg["dtype"] == "float32" and plan["device"] == "cuda", "unexpected P2 protocol")
    require(digest(p2 / "config.json") == plan["config_sha256"], "configuration hash mismatch")
    indices = np.load(paths[-1], allow_pickle=False)
    expected = np.sort(np.random.default_rng(20261011).choice(56000, 3000, replace=False))
    require(cfg["silhouette_seed"] == 20261011 and cfg["silhouette_sample_size"] == 3000
            and np.array_equal(indices, expected), "subset protocol mismatch")
    records = read_json(p2 / "runs.json")
    models, labels, rows = [], [], []
    for key, mh, lh in zip(KEYS, MODEL_HASHES, LABEL_HASHES):
        row = next(r for r in records if r["key"] == key)
        folder = p2 / "candidates" / key
        mp, lp = folder / "model.npz", folder / "clusters.npy"
        require(row["status"] == "succeeded" and digest(mp) == row["model_sha256"] == mh
                and digest(lp) == row["clusters_sha256"] == lh, key + " archive mismatch")
        with np.load(mp, allow_pickle=False) as z:
            require(np.all(z["preprocessing_mean"] == 0) and np.all(z["preprocessing_scale"] == 1),
                    "nonidentity preprocessing")
            model = {n: z[n].copy() for n in ("weights", "means", "variances")}
        require(model["means"].shape == model["variances"].shape == (10, 512)
                and model["weights"].shape == (10,) and all(np.isfinite(a).all() for a in model.values())
                and np.all(model["weights"] > 0) and np.all(model["variances"] > 0)
                and np.isclose(model["weights"].sum(), 1), "invalid model")
        lab = np.load(lp, allow_pickle=False)
        require(lab.shape == (56000,) and np.issubdtype(lab.dtype, np.integer)
                and np.array_equal(np.unique(lab), np.arange(10)), "invalid labels")
        models.append(model); labels.append(lab); rows.append(row)
        paths.extend([mp, lp, folder / "fit.json"])
    with np.load(FEATURES, allow_pickle=False) as z:
        require(z.files == ["X"], "unexpected feature archive")
        X = z["X"]
    require(X.shape == (56000, 512) and X.dtype == np.float32 and np.isfinite(X).all(), "invalid features")
    # Use current evaluator only if it matches the frozen P2 source (LF/CRLF permitted).
    snapshot = p2.parent / "source_snapshot"
    for name in ("submission.py", "evaluate.py", "utils/runtime.py", "utils/data.py"):
        require(source_equal(PACKAGE / name, snapshot / name), "source drift: " + name)
        paths.extend([PACKAGE / name, snapshot / name])
    require(digest(snapshot / "submission.py") == plan["implementation_sha256"], "implementation provenance mismatch")
    scores = None
    if pca is not None:
        hashes = read_json(pca / "artifact_hashes.json")
        for name in ("embedding.npy", "fit_indices.npy", "pca_basis.npz", "summary.json"):
            require(digest(pca / name) == hashes[name], "PCA hash mismatch: " + name)
            paths.append(pca / name)
        require(digest(pca / "fit_indices.npy") == INDEX_HASH, "PCA subset mismatch")
        scores = np.load(pca / "embedding.npy", allow_pickle=False)
        require(scores.shape == (56000, 2) and np.isfinite(scores).all(), "invalid embedding")
    return X, models, labels, rows, indices, scores, paths


def load_implementation():
    spec = importlib.util.spec_from_file_location("frozen_gmm_kernels", PACKAGE / "submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def structure_plots(output, scores, labels, models):
    aligned, mapping, table = align(*labels)
    changed = aligned != labels[0]
    np.save(output / "changed_mask.npy", changed)
    np.save(output / "contingency.npy", table)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    order = np.random.default_rng(20261125).permutation(len(scores))
    for ax, lab, name in zip(axes[:2], (labels[0], aligned), ("GMM seed17", "GMM seed20261123 (aligned)")):
        ax.scatter(scores[order, 0], scores[order, 1], c=lab[order], cmap="tab10", vmin=0, vmax=9,
                   s=2, alpha=.4, linewidths=0, rasterized=True)
        ax.set_title(name)
    axes[2].scatter(*scores[~changed].T, c="lightgray", s=2, alpha=.25, linewidths=0)
    axes[2].scatter(*scores[changed].T, c="#d62728", s=3, alpha=.6, linewidths=0)
    axes[2].set_title(f"Changed assignments: {changed.sum()}/{len(changed)}")
    for ax in axes:
        ax.set(xlabel="PC1 (sample-fitted)", ylabel="PC2 (sample-fitted)")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(scores[:, 0].min() - .5, scores[:, 0].max() + .5)
        ax.set_ylim(scores[:, 1].min() - .5, scores[:, 1].max() + .5)
    fig.suptitle("Same archived PCA basis; captures 25.54% of full-data variance")
    fig.savefig(output / "gmm_anomaly_partition.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    im = ax.imshow(np.ma.masked_equal(table, 0), norm=LogNorm(vmin=1, vmax=table.max()), cmap="Blues")
    for i, j in np.ndindex(table.shape):
        if table[i, j]:
            ax.text(j, i, str(table[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if table[i, j] > 1000 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="seed20261123 component (aligned ID)",
           ylabel="seed17 component (reference ID)", title="Full-data contingency; zero cells blank; no ground truth")
    fig.colorbar(im, ax=ax, label="Number of rows (log scale)")
    fig.savefig(output / "gmm_anomaly_contingency.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    reorder = np.argsort(mapping)
    for offset, model, ind, color, title in zip((-.18, .18), models, (np.arange(10), reorder),
                                                ("#1f77b4", "#d62728"), ("seed17", "seed20261123")):
        boxes = axes[0].boxplot(model["variances"][ind].T, positions=np.arange(10) + offset,
                                widths=.3, patch_artist=True, showfliers=False,
                                manage_ticks=False, whis=(0, 100))
        for box in boxes["boxes"]:
            box.set_facecolor(color); box.set_alpha(.55)
        axes[1].bar(np.arange(10) + offset, model["weights"][ind], width=.34, label=title, color=color, alpha=.7)
    axes[0].set(yscale="log", ylabel="Diagonal variance across 512 dimensions",
                title="Per-component distributions (whiskers min/max)")
    axes[0].axhline(1e-4, color="black", linestyle="--", label="reg_covar = 1e-4")
    axes[1].set(ylabel="Mixture weight", title="Original mixture weights; matched component IDs")
    for ax in axes:
        ax.set(xticks=range(10), xlabel="Component ID aligned to seed17")
        ax.legend()
    fig.savefig(output / "gmm_anomaly_parameters.png", dpi=180); plt.close(fig)
    return changed, mapping, table


def density_plot(output, normal, special, changed, scope):
    delta = special["ll"] - normal["ll"]
    groups = group_contributions(normal, special, changed)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    # Shared bins on a symmetric log scale retain tails without hiding the bulk.
    transformed = np.sign(delta) * np.log1p(np.abs(delta) / 10)
    transformed_bins = np.linspace(transformed.min() - .01, transformed.max() + .01, 70)
    bins = np.sign(transformed_bins) * 10 * np.expm1(np.abs(transformed_bins))
    for mask, name, color in ((~changed, "Unchanged", "#1f77b4"), (changed, "Changed", "#d62728")):
        if mask.any():
            axes[0].hist(delta[mask], bins=bins, histtype="step", linewidth=1.5,
                         label=f"{name} (n={mask.sum()})", color=color)
    axes[0].axvline(0, color="black", linewidth=.7)
    axes[0].set(xscale="symlog", xlabel="Delta log density (symlog): seed20261123 - seed17", ylabel="Sample count")
    axes[0].legend()
    for off, g, color in ((-.17, "unchanged", "#1f77b4"), (.17, "changed", "#d62728")):
        axes[1].bar(np.arange(4) + off, [groups[g]["terms"][t] for t in TERMS], width=.32, label=g, color=color)
    axes[1].set(xticks=range(4), xticklabels=TERMS,
                ylabel="Contribution to total mean delta log density")
    axes[1].axhline(0, color="black", linewidth=.7); axes[1].legend()
    fig.suptitle(f"{scope}; direct float64; responsibility-weighted exact decomposition")
    fig.savefig(output / "gmm_anomaly_density.png", dpi=180); plt.close(fig)
    return groups


def seal(output, paths, before, summary):
    require(all(digest(p) == before[str(p)] for p in paths), "an input changed during analysis")
    summary["inputs_unchanged"] = True
    summary["input_sha256"] = before
    save_json(output / "summary.json", summary)
    save_json(output / "artifact_hashes.json", {str(p.relative_to(output)): digest(p)
              for p in sorted(output.rglob("*")) if p.is_file() and p.name != "artifact_hashes.json"})


def execute(args):
    start = time.perf_counter()
    require(not args.output.exists(), "choose a new output directory")
    cpu_full = args.command == "cpu"
    full = args.command in ("run", "cpu")
    task = "T0024" if cpu_full else "T0023"
    if args.command == "run":
        require(bool(os.environ.get("SLURM_JOB_ID")), "run must execute inside a Slurm allocation")
        require(torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0), "run requires Slurm A100")
    torch.set_num_threads(4)
    device = "cuda" if args.command == "run" else "cpu"
    metric_dtype = "float64" if cpu_full else "float32"
    print(f"{task}: {args.command}, device={device}, metric dtype={metric_dtype}; verifying inputs", flush=True)
    X, models, labels, rows, indices, scores, paths = load_inputs(args.p2, None if full else args.pca)
    paths.extend([Path(__file__), PACKAGE / "run_gmm_anomaly_T0023.sbatch"])
    before = {str(p): digest(p) for p in paths}
    args.output.mkdir(parents=True, exist_ok=False)
    snap = args.output / "source_snapshot"; snap.mkdir()
    for name in ("gmm_anomaly.py", "evaluate.py", "submission.py", "run_gmm_anomaly_T0023.sbatch"):
        shutil.copy2(PACKAGE / name, snap / name)
    shutil.copytree(PACKAGE / "utils", snap / "utils", ignore=shutil.ignore_patterns("__pycache__"))
    implementation = load_implementation()
    aligned, mapping, table = align(*labels)
    changed = aligned != labels[0]
    params, sphere = variants(models[1])
    # Persist the complete intervention definition before computing effects.
    protocol = dict(task=task, refit=False, means_fixed=True, shared_spherical_variance=sphere,
                    sphere_definition="sum_k(pi_k * sum_d(v_kd)) / (sum_k(pi_k) * D), original parameters only",
                    interventions=list(VARIANTS), score_dtype="float64", score_formula="direct (x-mu)^2/v",
                    evaluation_device=device, evaluation_dtype=metric_dtype,
                    CPU_supplement_not_CUDA_replay=cpu_full,
                    silhouette_rows=3000, silhouette_seed=20261011,
                    subset_distance_scope="within subset", CH_DB_scope="full original 512-dimensional features",
                    input_sha256=before)
    save_json(args.output / "protocol.json", protocol)
    summary = dict(task=task, mode=args.command, device=device, python=platform.python_version(),
                   started_at=datetime.now().astimezone().isoformat(),
                   pid=os.getpid(), cpu_logical_processors=os.cpu_count(), threads=4, score_batch_size=256,
                   metric_dtype=metric_dtype, CPU_supplement_not_CUDA_replay=cpu_full,
                   torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                   slurm={k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_NAME")},
                   mapping_special_to_normal=mapping.tolist(), changed_rows=int(changed.sum()),
                   archived_pair_ARI=float(adjusted_rand_score(*labels)),
                   shared_spherical_variance=sphere,
                   archived_runs=[{k: r[k] for k in ("key", "objective", "best_restart", "converged",
                                                   "silhouette", "calinski_harabasz", "davies_bouldin")} for r in rows])
    try:
        summary["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PACKAGE, text=True).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        summary["git_commit"] = None
    use_indices = np.arange(len(X)) if full else indices
    data = X if full else X[indices]
    np.save(args.output / "density_indices.npy", use_indices)
    print(f"Computing stable float64 densities on {len(data)} rows (two archived models)", flush=True)
    normal = score_points(data, tuple(models[0][n] for n in ("weights", "means", "variances")), device)
    special = score_points(data, params["original"], device)
    points = {"normal_" + k: v for k, v in normal.items()}
    points.update({"special_" + k: v for k, v in special.items()})
    np.savez_compressed(args.output / "point_diagnostics.npz", **points)
    summary["density_rows"] = len(data)
    summary["density_groups"] = density_plot(args.output, normal, special, changed[use_indices],
                                               "All 56000 rows" if full else "Fixed 3000-row subset ONLY")
    summary["same_rows_numerical_check"] = {}
    for name, model, stable, lab in zip(("normal", "special"), models, (normal, special), labels):
        check = legacy_check(data, model, stable, implementation, device)
        check["direct64_disagreements_with_archive"] = int(np.count_nonzero(stable["labels"] != lab[use_indices]))
        summary["same_rows_numerical_check"][name] = check
        print(f"Numerical check {name}: {json.dumps(check)}", flush=True)
    if not full:
        structure_plots(args.output, scores, labels, models)
        summary["parameters"] = [{"key": key, "min_variance": float(m["variances"].min()),
                                   "median_variance": float(np.median(m["variances"])),
                                   "max_variance": float(m["variances"].max()),
                                   "fraction_variance_below_2reg": float((m["variances"] < 2e-4).mean()),
                                   "component_median_variances": np.median(m["variances"], axis=1).tolist(),
                                   "weights": m["weights"].tolist()}
                                  for key, m in zip(KEYS, models)]
        summary["full_interventions_executed"] = False
    else:
        from utils import runtime
        from evaluate import evaluate_partition
        runtime.configure(device, metric_dtype, 4)
        implementation = load_implementation()  # refresh the module's device binding
        all_labels = dict(archived_normal=labels[0], archived_special=labels[1])
        density_means = {}
        for name in VARIANTS:
            print(f"Frozen intervention assignment: {name}", flush=True)
            out = special if name == "original" else score_points(X, params[name], device)
            all_labels[name] = out["labels"].astype(np.int32)
            density_means[name] = float(out["ll"].mean())
        np.savez_compressed(args.output / "intervention_labels.npz", **all_labels)
        results = {}
        for name, lab in all_labels.items():
            print(f"Geometry evaluation ({device} {metric_dtype}): {name}", flush=True)
            result = evaluate_partition(X, lab, indices, implementation)
            if name in density_means:
                result["direct64_mean_log_density"] = density_means[name]
            result["ARI_to_archived_normal"] = float(adjusted_rand_score(labels[0], lab))
            result["ARI_to_archived_special"] = float(adjusted_rand_score(labels[1], lab))
            result["changed_vs_special_aligned"] = int(np.count_nonzero(align(labels[1], lab)[0] != labels[1]))
            # Means retain component identities: raw changes isolate intervention
            # effects from any legacy32/direct64 baseline assignment differences.
            result["changed_vs_special_raw_ids"] = int(np.count_nonzero(lab != labels[1]))
            result["changed_vs_original_direct64_raw_ids"] = int(np.count_nonzero(lab != all_labels["original"]))
            result["ARI_to_original_direct64"] = float(adjusted_rand_score(all_labels["original"], lab))
            results[name] = result
        # Test the sufficient-condition identity independently of density scoring.
        nearest = []
        mu = torch.as_tensor(models[1]["means"], dtype=torch.float64, device=device)
        for i in range(0, len(X), 256):
            block = torch.as_tensor(X[i:i + 256], dtype=torch.float64, device=device)
            nearest.append((block[:, None] - mu).square().sum(2).argmin(1).cpu().numpy())
        np.testing.assert_array_equal(np.concatenate(nearest), all_labels["uniform_shared"])
        summary["interventions"] = results
        difference_key = ("differences_from_archived_CUDA_float32" if cpu_full
                          else "archived_metric_replay_differences")
        summary[difference_key] = {
            name: {metric: (results[name][metric] - row[metric]) if results[name][metric] is not None else None
                   for metric in ("silhouette", "calinski_harabasz", "davies_bouldin")}
            for name, row in zip(("archived_normal", "archived_special"), rows)}
        summary["all_metrics_ok"] = all(m["status"] == "ok" for r in results.values() for m in r["metrics"].values())
        summary["nearest_frozen_mean_identity_verified"] = True
        summary["full_interventions_executed"] = True
        # Summary is sealed even when metrics failed: preserve evidence, return nonzero.
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
        for ax, metric in zip(axes, ("silhouette", "calinski_harabasz", "davies_bouldin")):
            values = [results[n][metric] for n in VARIANTS]
            ax.bar(range(4), [v if v is not None else np.nan for v in values])
            ax.set(xticks=range(4), xticklabels=VARIANTS, title=metric)
            ax.tick_params(axis="x", labelrotation=35)
        fig.suptitle(f"Frozen anomalous means; direct64 assignment, {device} {metric_dtype} metrics")
        fig.savefig(args.output / "gmm_anomaly_interventions.png", dpi=180); plt.close(fig)
    summary["elapsed_seconds"] = time.perf_counter() - start
    summary["completed_at"] = datetime.now().astimezone().isoformat()
    seal(args.output, paths, before, summary)
    print(json.dumps({k: summary[k] for k in ("task", "mode", "changed_rows", "density_rows", "elapsed_seconds")}), flush=True)
    if full:
        require(summary["all_metrics_ok"], "one or more metrics failed; retain sealed summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("local", "run", "cpu"))
    parser.add_argument("--p2", type=Path, default=P2)
    parser.add_argument("--pca", type=Path, default=PCA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args)


if __name__ == "__main__":
    main()
```

## E `verify_gmm_cpu.py`

```python
"""Independent CPU checks for a sealed frozen-GMM supplement; never fit.

Recompute geometry with sklearn on exactly the recorded scopes. Check Gaussian
densities against scipy.stats.norm on fixed random and extreme diagnostic rows.
Write a separate verification directory, leaving source artifacts untouched.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn import metrics
from threadpoolctl import threadpool_limits

from gmm_anomaly import FEATURES, FEATURE_HASH, INDEX_HASH, P2, TERMS, align, digest, read_json, require, save_json


def verify(source, output):
    require(not output.exists(), "choose a new verification directory")
    summary = read_json(source / "summary.json")
    require(summary["device"] == "cpu" and summary["metric_dtype"] == "float64"
            and summary["CPU_supplement_not_CUDA_replay"]
            and summary["full_interventions_executed"] and summary["all_metrics_ok"], "not a complete CPU supplement")
    original = {str(p.relative_to(source)): digest(p) for p in source.rglob("*") if p.is_file()}
    sealed = read_json(source / "artifact_hashes.json")
    for key, value in sealed.items():
        require(digest(source / Path(key.replace("\\", "/"))) == value, "artifact mismatch: " + key)
    for key, value in summary["input_sha256"].items():
        require(digest(Path(key)) == value, "input changed: " + key)
    require(digest(FEATURES) == FEATURE_HASH and digest(P2 / "diagnostic_indices.npy") == INDEX_HASH,
            "feature/subset identity mismatch")
    with np.load(FEATURES, allow_pickle=False) as z:
        X = z["X"].astype(np.float64)
    sample = np.load(P2 / "diagnostic_indices.npy", allow_pickle=False)
    points = dict(np.load(source / "point_diagnostics.npz", allow_pickle=False))
    labels = dict(np.load(source / "intervention_labels.npz", allow_pickle=False))
    np.testing.assert_array_equal(np.load(source / "density_indices.npy", allow_pickle=False), np.arange(len(X)))
    for name in ("normal", "special"):
        ll = points[name + "_ll"]
        np.testing.assert_allclose(sum(points[name + "_" + t] for t in TERMS), ll, rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(points[name + "_labels"], labels["archived_" + name])
    np.testing.assert_array_equal(labels["original"], labels["archived_special"])
    delta = points["special_ll"] - points["normal_ll"]
    np.testing.assert_allclose(delta.mean(), summary["density_groups"]["all"]["mean_delta_ll"], atol=1e-10)
    # Fixed verification sample plus extremes; NOT a replacement silhouette subset.
    random = np.random.default_rng(20261125).choice(len(X), 32, replace=False)
    indices = np.unique(np.r_[random, np.argsort(delta)[:32], np.argsort(delta)[-32:]])
    density_checks = {}
    for name, key in (("normal", "gmm_k10_seed17"), ("special", "gmm_k10_seed20261123")):
        with np.load(P2 / "candidates" / key / "model.npz", allow_pickle=False) as model:
            w, mu, v = [model[n].astype(np.float64) for n in ("weights", "means", "variances")]
        q = np.log(w) + norm.logpdf(X[indices, None, :], loc=mu, scale=np.sqrt(v)).sum(2)
        independent = logsumexp(q, axis=1)
        np.testing.assert_allclose(independent, points[name + "_ll"][indices], rtol=1e-10, atol=1e-8)
        np.testing.assert_array_equal(q.argmax(1), points[name + "_labels"][indices])
        density_checks[name] = dict(n=len(indices), max_abs_ll_difference=float(np.max(np.abs(independent - points[name + "_ll"][indices]))))
    cache, checks = {}, {}
    for name, lab in labels.items():
        cache_key = lab.tobytes()
        if cache_key not in cache:
            print("Independent sklearn metrics:", name, flush=True)
            cache[cache_key] = dict(silhouette=float(metrics.silhouette_score(X[sample], lab[sample])),
                                    calinski_harabasz=float(metrics.calinski_harabasz_score(X, lab)),
                                    davies_bouldin=float(metrics.davies_bouldin_score(X, lab)))
        result = summary["interventions"][name]
        checks[name] = {}
        ids, sizes = np.unique(lab, return_counts=True)
        require(result["actual_k"] == len(ids) and result["cluster_sizes"] == sizes.tolist()
                and result["sample_covered_clusters"] == len(np.unique(lab[sample])), "cluster count mismatch")
        for metric, independent in cache[cache_key].items():
            np.testing.assert_allclose(result[metric], independent, rtol=1e-8, atol=1e-7)
            checks[name][metric] = dict(independent=independent, absolute_difference=abs(independent - result[metric]))
    np.testing.assert_array_equal(labels["original"], labels["uniform_weights"])
    np.testing.assert_array_equal(labels["shared_sphere"], labels["uniform_shared"])
    # Independent nearest-mean assignment to the FROZEN anomalous means.
    with np.load(P2 / "candidates/gmm_k10_seed20261123/model.npz", allow_pickle=False) as model:
        mu = model["means"].astype(np.float64)
    nearest, _ = metrics.pairwise_distances_argmin_min(X, mu)
    np.testing.assert_array_equal(nearest, labels["uniform_shared"])
    moved = labels["original"] != labels["shared_sphere"]
    origins, counts = np.unique(labels["original"][moved], return_counts=True)
    partition_comparison = {}
    for name in ("original", "shared_sphere"):
        aligned, mapping, table = align(labels["archived_normal"], labels[name])
        partition_comparison[name] = dict(aligned_changes_vs_normal=int(np.count_nonzero(aligned != labels["archived_normal"])),
                                           mapping_to_normal=mapping.tolist(), contingency=table.tolist())
    require(all(digest(source / relative) == value for relative, value in original.items()), "source output changed")
    output.mkdir(parents=True)
    np.save(output / "density_check_indices.npy", indices)
    result = dict(task="T0024", passed=True, source=str(source.resolve()),
                  source_summary_sha256=digest(source / "summary.json"),
                  verifier_sha256=digest(Path(__file__)), original_files_unchanged=len(original),
                  sealed_artifacts_checked=len(sealed), density_checks=density_checks,
                  density_check_seed=20261125, density_check_scope="32 random + 32 lowest/highest delta, unique rows",
                  independent_metric_checks=checks, unique_partitions_checked=len(cache),
                  nearest_frozen_mean_identity_verified=True,
                  moved_after_sphericalization=int(moved.sum()),
                  moved_original_component_counts=dict(zip(origins.astype(str).tolist(), counts.tolist())),
                  partition_comparison=partition_comparison)
    save_json(output / "verification.json", result)
    save_json(output / "artifact_hashes.json", {p.name: digest(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps({k: result[k] for k in ("passed", "original_files_unchanged", "unique_partitions_checked", "moved_after_sphericalization")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        verify(args.source, args.output)
```

## F `run_p2_T0016.sbatch`

```bash
#!/usr/bin/env bash
#SBATCH --job-name=lab2-q2-p2
#SBATCH --account=stu
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_default
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -uo pipefail
SCRIPT_DIR=""
for candidate in "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/LABs/LAB2/code/q2_clustering"; do
  if [[ -n "${candidate}" && -f "${candidate}/p2_robustness.py" ]]; then
    SCRIPT_DIR="$(cd "${candidate}" && pwd)"
    break
  fi
done
if [[ -z "${SCRIPT_DIR}" ]]; then
  echo "ERROR: submit from code/q2_clustering or the course repository root" >&2
  exit 1
fi
LAB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ID="$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-smoke_$$}"
run_root="${LOG_ROOT:-${LAB_ROOT}/logs/T0016}/${RUN_ID}"
mkdir -p "${run_root}" || exit 1
run_log="${run_root}/job.log"
if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NAME:-}" ]]; then
  for stream in out err; do
    source_log="${SLURM_SUBMIT_DIR}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.${stream}"
    if [[ -f "${source_log}" ]]; then
      mv -- "${source_log}" "${run_root}/" || exit 1
    fi
  done
fi
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh" || { echo "ERROR: cannot source conda" >&2; exit 1; }
conda activate ai26 || { echo "ERROR: cannot activate ai26" >&2; exit 1; }
set -u
export PYTHONIOENCODING=utf-8
cd "${SCRIPT_DIR}" || exit 1
PYTHON_BIN="${PYTHON_BIN:-python}"
"${PYTHON_BIN}" - <<'PY' 2>&1 | tee -a "${run_log}"
import sys
import torch
print("python:", sys.executable, "torch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA required; no CPU fallback"
name = torch.cuda.get_device_name(0)
print("device:", name)
assert "A100" in name, "Expected A100"
PY
statuses=("${PIPESTATUS[@]}")
if [[ "${statuses[0]}" -ne 0 || "${statuses[1]}" -ne 0 ]]; then
  echo "ERROR: GPU check/logging failed" >&2
  exit 2
fi
run_step() {
  "${PYTHON_BIN}" "$@" 2>&1 | tee -a "${run_log}"
  local statuses=("${PIPESTATUS[@]}")
  if [[ "${statuses[0]}" -ne 0 || "${statuses[1]}" -ne 0 ]]; then
    echo "ERROR: step/logging failed: $*" >&2
    return 1
  fi
}
output="outputs_T0016_${RUN_ID}/p2"
run_step p2_robustness.py run --output "${output}"
fit_status=$?
if [[ -f "${output}/experiment/results.json" ]]; then
  run_step p2_robustness.py analyze --source "${output}" --output "${output}_analysis" || exit 1
else
  echo "ERROR: no results.json; retain partial artifacts and logs" >&2
  exit 1
fi
[[ "${fit_status}" -eq 0 ]] || exit 1
echo "ALL DONE" | tee -a "${run_log}" || exit 1
echo "ARTIFACT_DIR: ${SCRIPT_DIR}/${output}" | tee -a "${run_log}" || exit 1
echo "ANALYSIS_DIR: ${SCRIPT_DIR}/${output}_analysis" | tee -a "${run_log}" || exit 1
echo "RUN_LOG: ${run_log}"
```

## G `run_gmm_anomaly_T0023.sbatch`

```bash
#!/usr/bin/env bash
#SBATCH --job-name=lab2-q2-gmm-diagnosis
#SBATCH --account=stu
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_default
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -uo pipefail
SCRIPT_DIR=""
for candidate in "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/LABs/LAB2/code/q2_clustering"; do
  if [[ -n "${candidate}" && -f "${candidate}/gmm_anomaly.py" ]]; then
    SCRIPT_DIR="$(cd "${candidate}" && pwd)"
    break
  fi
done
if [[ -z "${SCRIPT_DIR}" ]]; then
  echo "ERROR: submit from code/q2_clustering or the course repository root" >&2
  exit 1
fi
LAB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ID="$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-smoke_$$}"
run_root="${LOG_ROOT:-${LAB_ROOT}/logs/T0023}/${RUN_ID}"
mkdir -p "${run_root}" || exit 1
run_log="${run_root}/job.log"
if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NAME:-}" ]]; then
  for stream in out err; do
    source_log="${SLURM_SUBMIT_DIR}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.${stream}"
    if [[ -f "${source_log}" ]]; then
      mv -- "${source_log}" "${run_root}/" || exit 1
    fi
  done
fi
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh" || { echo "ERROR: cannot source conda" >&2; exit 1; }
conda activate ai26 || { echo "ERROR: cannot activate ai26" >&2; exit 1; }
set -u
export PYTHONIOENCODING=utf-8
cd "${SCRIPT_DIR}" || exit 1
PYTHON_BIN="${PYTHON_BIN:-python}"
"${PYTHON_BIN}" - <<'PY' 2>&1 | tee -a "${run_log}"
import sys
import torch
print("python:", sys.executable, "torch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA required; no CPU fallback"
name = torch.cuda.get_device_name(0)
print("device:", name)
assert "A100" in name, "Expected A100"
PY
statuses=("${PIPESTATUS[@]}")
if [[ "${statuses[0]}" -ne 0 || "${statuses[1]}" -ne 0 ]]; then
  echo "ERROR: GPU check/logging failed" >&2
  exit 2
fi
run_step() {
  "${PYTHON_BIN}" "$@" 2>&1 | tee -a "${run_log}"
  local statuses=("${PIPESTATUS[@]}")
  if [[ "${statuses[0]}" -ne 0 || "${statuses[1]}" -ne 0 ]]; then
    echo "ERROR: step/logging failed: $*" >&2
    return 1
  fi
}
output="outputs_T0023_${RUN_ID}/diagnosis"
run_step gmm_anomaly.py run --output "${output}" || exit 1
echo "ALL DONE" | tee -a "${run_log}" || exit 1
echo "ARTIFACT_DIR: ${SCRIPT_DIR}/${output}" | tee -a "${run_log}" || exit 1
echo "RUN_LOG: ${run_log}"
```
