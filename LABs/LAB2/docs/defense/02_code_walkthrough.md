# LAB2 验收代码手册

> 用途：验收时按报告小节翻代码、按追问翻解释。**本文件不入 `submit/`**，与提交五件套独立。
>
> 生成方式：代码段由 `_tmp/T0026/build_digest.py` 从仓库真实文件注入，非手工抄写；行号引用以提交版本为准。

## 0 三分钟导航

验收通常只问三件事，按此顺序准备：

| 问题 | 去哪看 |
|---|---|
| 你写的代码在哪、做了什么 | 第 1、2 章（Q1/Q2 全文 + 逐段要点） |
| 报告里的数字/图怎么来的 | 第 2、4 章（报告 ↔ 代码 ↔ 产物映射表） |
| 为什么这么写、换个写法会怎样 | 第 6 章（20 问速答）+ 各段"追问"栏 |

## 1 提交清单与状态

| 文件 | 行数 | SHA-256（前 8 位） | 作用 |
|---|---:|---|---|
| `submit/report.pdf` | 16 页 | `05ab320f` | 两题合并报告 |
| `submit/code/q1_neural_network/models.py` | 38 | `4f596de8` | MLP 构造与前向 |
| `submit/code/q1_neural_network/train.py` | 36 | `780ad062` | 训练循环与记录 |
| `submit/code/q2_clustering/submission.py` | 161 | `eb2b0d5d` | 5 个算法 + 3 个评价函数 |
| `submit/code/data/clusters.npy` | — | `31ada197` | `(56000,) int32`，10 簇，5049–6308 |

补充状态：`submit/code/q2_clustering/submission.py` 与工作区 `code/q2_clustering/submission.py` 逐字节一致（md5 `f42c8b21…`）；`clusters.npy` 的 SHA-256 与报告 2.4 节 `31ada197…c5b1921b` 一致。

## 2 报告 ↔ 代码 ↔ 产物 总映射

| 报告内容 | 代码出处 | 产物 / 来源 |
|---|---|---|
| 表 1 实验 A 四组参数 | `code/q1_neural_network/main.py` 的 `PLANS["expression"]` | `outputs_T0006_20261119_01/expression/results.json`、`summary.csv` |
| 表 2 实验 B 四组参数 | 同文件 `PLANS["gradient"]` | `outputs_T0006_20261119_01/gradient/results.json` |
| 图 1 训练 MSE 曲线 | `utils/plot.py::plot_results` | `.../expression/training.png` |
| 图 2 `x2=0` 截面 | 同上（`predictions.npz` 的 `grid/reference`） | `.../expression/fitting.png` |
| 图 3 实验 B 四组训练曲线 | 同上 | `.../gradient/training.png` |
| 图 4 逐层相对梯度 ρℓ | `train.py` 调 `utils/diagnostics.py::gradient_profile`，`plot_results` 画 | `.../gradient/gradients.png` |
| 表 3 Q2 全部设置 | `code/q2_clustering/config.json` | 同目录 `config.json`（被复制进输出目录） |
| 表 4/表 5 候选结果 | `submission.py` 八函数 + 框架 `train.py`/`evaluate.py` | `outputs_eval_T0008_20261119_223025_177703/` |
| 图 5/图 6 Silhouette、ARI、簇大小 | 同上 | `docs/reports/figures/q2_metrics_vs_k.png`、`q2_selected_sizes.png`（脚本 `_tmp/T0009/make_figures.py`） |
| 表 6/图 7/图 8 十种子稳定性 | 同上（10 seed 扩展实验） | `docs/reports/figures/p2_metrics.png`、`p2_stability.png`（脚本 `code/q2_clustering/analyze_p2_results.py`） |
| 表 7/表 8 GMM 冻结干预 | 只读已保存模型，不改 `submission.py` | `docs/reports/gmm_anomaly_cpu.md`、`figures/gmm_anomaly_cpu_*.png` |
| 2.4 最终输出核验 | 框架 `extras.py check-output` | `export_manifest.json`、`clusters.npy` |

---

# 第一部分 第一题：神经网络

## 1.1 八组实验参数从哪来

表 1、表 2 的"隐藏层 / 更新次数 / 学习率"全部来自下面这张表；`main.py` 用 `PLANS[task]` 逐组构造模型，所以报告表与代码是同一份数据。

```python
# 每组依次为：隐藏层宽度、激活、更新次数、学习率。
PLANS = {
    "expression": {
        "A": ([16], "relu", 3000, 0.01),
        "B": ([16], "relu", 9000, 0.01),
        "C": ([64], "relu", 3000, 0.01),
        "D": ([8, 4], "relu", 3000, 0.01),
    },
    "gradient": {
        "A": ([32] * 2, "sigmoid", 1000, 0.05),
        "B": ([32] * 8, "sigmoid", 1000, 0.05),
        "C": ([32] * 8, "relu", 1000, 0.05),
        "D": ([32] * 8, "sigmoid", 1000, 0.1),
    },
}
```

运行用 `optimizer = "adam" if task == "expression" else "sgd"`（`main.py:52`）：实验 A 用 Adam，实验 B 用 SGD，与报告表头一致。

**批量说明（易被问）**：报告表 1 写 "batch 1024"，代码里没有 `DataLoader`、也没有 mini-batch 采样，而是**每步一次全批前向**：用全部 1024 个训练样本算一次 MSE、反传一次、更新一次参数。因此这里的"batch"就是整批，`steps` 是参数更新次数而不是 epoch 数。答辩口径：*这是全批（full-batch）梯度下降，每步用 `train_x` 的全部 1024 行*。

## 1.2 训练流程（谁在调 `train`）

```python
    optimizer = "adam" if task == "expression" else "sgd"
    rows, predictions, weights = [], {}, {}
    started = time.perf_counter()

    for group, (widths, activation, steps, learning_rate) in PLANS[task].items():
        # Model
        model = MLP(data["train_x"].shape[1], widths, activation)
        model.load_state_dict(initial_states[group], strict=True)
        model = model.to(device=device, dtype=torch.float32)

        # Train
        history = train(model, data["train_x"], data["train_y"], steps=steps,
                        learning_rate=learning_rate, optimizer=optimizer,
                        diagnostics=task == "gradient")

        # Evaluate
        with torch.no_grad():
            prediction = model(data["grid_x"])
            train_mse = float((model(data["train_x"]) - data["train_y"]).square().mean())
            grid_mse = float((prediction - data["grid_y"]).square().mean())
        rows.append({"group": group, "widths": widths, "activation": activation,
                     "parameters": sum(p.numel() for p in model.parameters()),
                     "steps": steps, "learning_rate": learning_rate,
                     "train_mse": train_mse, "grid_mse": grid_mse, "history": history})
        predictions[group] = prediction.detach().cpu().numpy()
        weights[group] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        print(f"{task}/{group}: train={train_mse:.6g}, grid={grid_mse:.6g}", flush=True)
```

三个关键点（验收常追问）：
1. `model.load_state_dict(initial_states[group], strict=True)`：课程给定初值必须**严格**加载，参数名与形状不能有一处不符 → 这是 `models.py` 里属性名必须叫 `hidden`、`activation`、`output` 的原因。
2. `diagnostics=task == "gradient"`：只有实验 B 采梯度剖面，实验 A 不采，节省时间。
3. 训练结束用**网格 4225 点**算 `grid_mse`，即报告表 1/表 2 的"网格 MSE"，与 `train_mse`（1024 点）是两个量。

## 1.3 `models.py`（提交版本，38 行）

```python
"""需补全：MLP 的模型构造与前向传播。"""

from torch import nn


class MLP(nn.Module):
    def __init__(self, input_size, widths, activation="relu"):
        super().__init__()
        sizes = [input_size, *widths]

        # TODO 1：补全三个属性的构造，保留赋值左侧的名称。
        # hidden：按顺序保存带偏置的隐藏层 Linear，类型为 nn.ModuleList。
        # activation：按参数选择 nn.ReLU() 或 nn.Sigmoid()。
        # output：从最后一个隐藏层映射到 1；无隐藏层时从 input_size 映射到 1。
        hidden_layers = []
        for i in range(len(sizes) - 1):
            in_dim = sizes[i]
            out_dim = sizes[i+1]
            hidden_layers.append(nn.Linear(in_dim, out_dim))
        self.hidden = nn.ModuleList(hidden_layers)

        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            raise ValueError("Illegal input of the activation function")
        
        self.output = nn.Linear(sizes[-1], 1)    # -1表示取最后一个

    def forward(self, x):
        # TODO 2：依次经过隐藏层及激活，最后经过线性输出层。
        # 输入形状为 (B, input_size)，返回形状为 (B, 1)。
        for layer in self.hidden:
            y = layer(x)
            x = self.activation(y)
        return self.output(x)
    
```

要点表：

| 行 | 代码 | 作用 / 追问 |
|---|---|---|
| 9 | `sizes = [input_size, *widths]` | 输入维 + 各隐藏层宽度。本题 `input_size=2`（`train_x` 形状 `(1024,2)`） |
| 16 | `range(len(sizes) - 1)` | 隐藏层个数 = `len(widths)`；逐段连 `sizes[i] → sizes[i+1]` |
| 20 | `nn.ModuleList(...)` | 用 ModuleList 而非 Sequential：`diagnostics.py` 要对 `model.hidden` **逐层注册 forward hook** 取激活前 `z`，必须能逐层访问 |
| 22–27 | `activation` | 按参数选 ReLU/Sigmoid，非法值 `ValueError`；属性名必须是 `activation`（`diagnostics.py` 用 `isinstance(model.activation, nn.Sigmoid)` 判断局部导数） |
| 29 | `nn.Linear(sizes[-1], 1)` | 输出层：最后一个隐藏层宽度 → 1。`sizes[-1]` 保证"无隐藏层"时自动退化为 `input_size → 1` |
| 34–36 | 循环 `layer → activation` | 隐藏层之间才有激活 |
| 37 | `return self.output(x)` | 输出层**不接激活**：标量回归，输出与 `train_y:(1024,1)` 同形 |

## 1.4 `train.py`（提交版本，36 行）

```python
import torch

from utils.diagnostics import gradient_profile

UPDATER = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
}

def train(model, x, y, *, steps, learning_rate, optimizer="sgd", diagnostics=False):
    # 根据实验配置创建优化器，使用模型参数和固定学习率。
    updater = UPDATER[optimizer](
        model.parameters(), lr=learning_rate)
    history = []
    for step in range(steps + 1):
        # 记录完成 step 次更新后的状态；step=0 对应初始模型。
        if step % 100 == 0 or step == steps:
            # 这里只记录损失，不保留本次前向的计算图。
            with torch.no_grad():
                row = {"step": step, "train_mse": float((model(x) - y).square().mean())}
            if diagnostics and step in {0, steps}:
                # 首尾用固定的 128 个样本统计梯度，供 RMS 可视化使用。
                row["gradient_profile"] = gradient_profile(model, x[:128], y[:128])
            history.append(row)
        # 最后一次只记录结果，确保总共执行 steps 次更新。
        if step == steps:
            break

        # 此处需要补全
        # TODO：在此实现一次更新，使用当前模型、优化器和全部 x、y。
        updater.zero_grad()
        loss = (model(x) - y).square().mean()
        loss.backward()
        updater.step()
        # 补全位置结束
    return history
```

要点表：

| 行 | 代码 | 作用 / 追问 |
|---|---|---|
| 5–8 | `UPDATER` | 用字典把字符串映射到优化器类，`optimizer="adam"/"sgd"` 由 `main.py` 传 |
| 12–13 | 创建优化器 | 绑定 `model.parameters()` 与固定学习率（课程要求固定 lr，不做调度） |
| 15 | `for step in range(steps + 1)` | 多跑一圈：`step=0` 是初始模型（还没更新），`step=steps` 是最后一次更新后的状态 |
| 17 | `if step % 100 == 0 or step == steps` | 每 100 步记一点，末步必记 → 曲线点数 = `steps//100 + 2` |
| 19–20 | `with torch.no_grad()` | 记录损失不需要计算图，省内存；否则 3000 步会累积图 |
| 21–23 | `gradient_profile(model, x[:128], y[:128])` | 只在首末两步、只在开启 diagnostics 时采；**固定 128 个样本**保证四组可比 |
| 26–27 | `if step == steps: break` | 先记录后退出，保证"恰好在 `steps` 次更新后停止"，不是 `steps+1` 次 |
| 31–34 | 四行更新 | `zero_grad → MSE → backward → step`；顺序不可换（先清零再用旧梯度会被清掉） |
| 32 | `.square().mean()` | 用均值而不是求和：损失尺度与批量无关，报告里的 MSE 就是逐样本均方误差 |

## 1.5 图 1–4 的生成链

- 图 1/图 2/图 3 与图 4 都由 `utils/plot.py::plot_results(output_dir)` 从 `results.json` + `predictions.npz` 画出来；`python -m utils.plot <目录>` 可离线重画，不改任何数值。
- 图 4 的纵轴 ρℓ 来自下面的 `gradient_profile`：

```python
"""观察激活前梯度，不改写训练参数的 .grad。"""

import torch
from torch import nn


def gradient_profile(model, x, y):
    """计算隐藏层激活前梯度的 RMS、相对输出端的比例及局部导数均值。"""
    preactivations = []
    handles = [layer.register_forward_hook(lambda module, inputs, output: preactivations.append(output))
               for layer in model.hidden]
    try:
        prediction = model(x)
        loss = (prediction - y).square().mean()
        gradients = torch.autograd.grad(loss, [*preactivations, prediction])
    finally:
        for handle in handles:
            handle.remove()
    output_rms = float(gradients[-1].detach().square().mean().sqrt())
    layers = []
    for index, (z, gradient) in enumerate(zip(preactivations, gradients[:-1])):
        # 激活函数的局部导数，仅用于解释，不代替实测梯度。
        if isinstance(model.activation, nn.Sigmoid):
            a = z.detach().sigmoid()
            derivative = a * (1 - a)
        else:
            derivative = (z.detach() > 0).float()
        value = float(gradient.detach().square().mean().sqrt())
        layers.append({"layer": index + 1, "gradient_rms": value,
                       "relative_to_output": value / output_rms if output_rms else None,
                       "derivative_mean": float(derivative.mean())})
    return {"output_gradient_rms": output_rms, "layers": layers}
```

三个字段对应报告 1.3/1.4 的说法：
- `gradient_rms`：该隐藏层**激活前**输出的梯度 RMS（用 `register_forward_hook` 抓 `z`，再用 `autograd.grad` 求 ∂L/∂z）；
- `relative_to_output = 该层 RMS / 输出端 RMS`：报告里的 **ρℓ**，"前层比输出端小几个数量级"就是这个量；
- `derivative_mean`：激活局部导数均值，只用于解释（Sigmoid 最大 0.25、ReLU 为 0/1 比例），**不代替实测梯度**。
- 不动 `model.grad`：`autograd.grad(loss, ...)` 不会往 `.grad` 里累加，所以采完梯度后训练状态不受影响 —— 这也是报告说"训练前后各采一次"能成立的前提。

---

# 第二部分 第二题：聚类

## 2.1 表 3 与 `config.json`

| 报告表 3 项目 | 配置项 | 值 |
|---|---|---|
| 候选 K | `candidate_k` | 5, 8, 10, 12, 15, 20, 25, 30 |
| 随机种子 | `seeds` | 17, 42 |
| 初始化次数 | `n_init` | 3 |
| KMeans 迭代/容差 | `kmeans_max_iter` / `kmeans_tol` | 200 / 1e-4 |
| GMM 迭代/容差 | `gmm_max_iter` / `gmm_tol` | 100 / 1e-4 |
| 方差正则 | `reg_covar` | 1e-4 |
| 预处理 | `standardize` | `false`（原始空间） |
| Silhouette 抽样 | `silhouette_sample_size` / `silhouette_seed` | 3000 / 20261011 |
| 精度/线程 | `dtype` / `threads` | float32 / 4 |

规模换算：8 个 K × 2 个种子 = **16 个候选/方法**，×2 方法 = **32 个候选**；每个候选重启 3 次 = **96 次重启**，与报告表 3 末行一致。

## 2.2 `submission.py`（提交版本，161 行）

### 2.2.1 八段要点速查（先看表，再看代码）

| 函数 | 行 | 一句话作用 | 最可能被追问 |
|---|---:|---|---|
| `init_centers_kmeanspp` | 20–43 | 首点均匀随机，其后按 D² 加权（`multinomial`），退化时均匀补 | 为什么不用 argmin；为何传 `generator=rng` |
| `assign_clusters` | 46–53 | 展开式算 `(N,K)` 距离，取最小得 labels 与平方距离 | 为什么 `clamp_min(0)`；为什么不用 cdist |
| `update_centers` | 56–67 | `index_add_` 分段求和求均值，空簇保留旧中心 | 空簇为什么不能置 NaN |
| `gmm_estep` | 71–87 | 对角协方差对数域 E 步，返回 resp 与平均对数似然 | 为什么必须对数域；两次 GEMM 的展开 |
| `gmm_mstep` | 90–100 | 权重/均值/方差更新，`reg_covar` 保证正定 | 为什么要 `reg_covar`；零计数为何抛错 |
| `silhouette_score` | 104–122 | 平均轮廓系数（3000 行子集） | 为什么抽样；单点簇为何置 0 |
| `calinski_harabasz_score` | 125–140 | CH = 簇间/簇内离散度比（全量） | `W==0` 为何返回 1.0 |
| `davies_bouldin_score` | 144–161 | DB = 各簇最坏散度比均值（全量） | 对角 `M=0` 为何掩成 inf |

### 2.2.2 全文

```python
"""Lab2 第二题：补全五个算法函数和三个评价函数。

所有函数都使用 PyTorch Tensor，运行设备由全局 ``device`` 控制；
``device`` 由框架设置为 ``torch.device("cpu")`` 或 ``torch.device("cuda:0")``。
不要在函数中写 CPU/GPU 两套分支，也不要把张量转为 NumPy 做计算。
不能调用现成聚类求解器、初始化器或评价函数；scikit-learn 仅用于独立核验。
浮点类型由配置 dtype 或 --dtype 选择，默认 float32，也支持 float64。
新浮点张量应继承 X.dtype 和 X.device；算法返回的 labels 使用 torch.int32 或 torch.int64，
评价函数接收的 labels 为 torch.int64。平均对数似然与评价指标可返回有限 Python float
或同设备零维 Tensor。rng 为框架已设置种子的同设备 torch.Generator，随机抽样时传入
generator=rng。不要修改输入。框架负责转换、迭代、重启、评价抽样、汇总和保存文件。
评价函数只接收特征与预测分区，不接收真实标签。
"""
import torch
import math
from utils.runtime import device


# KMeans：初始化、分配与中心更新。
def init_centers_kmeanspp(X, n_clusters, rng):
    """TODO 1：返回 (K,D) 初始中心。"""
    N, D = X.shape
    centers = X.new_empty((n_clusters, D))
    min_sq = X.new_full((N,), float("inf"))
    selected = torch.zeros(N, dtype=torch.bool, device=X.device)

    first = int(torch.randint(0, N, (1,), generator=rng, device=X.device).item())
    centers[0] = X[first]
    selected[first] = True
    min_sq = torch.minimum(min_sq, (X - X[first]).square().sum(dim=1))

    for k in range(1, n_clusters):
        if bool(min_sq.sum() > 0):    
            index = int(torch.multinomial(min_sq, 1, generator=rng).item())
        else:    
            remain = torch.nonzero(~selected, as_tuple=False).flatten()    
            position = int(torch.randint(0, remain.numel(), (1,),generator=rng, device=X.device).item())  
            index = int(remain[position].item())
        centers[k] = X[index]
        selected[index] = True
        min_sq = torch.minimum(min_sq, (X - X[index]).square().sum(dim=1))

    return centers


def assign_clusters(X, centers):
    """TODO 2：返回 labels:(N,) 整数、min_sq_dist:(N,)。"""
    x_sq = X.square().sum(dim=1)
    mu_sq = centers.square().sum(dim=1)
    dist = x_sq.unsqueeze(1) + mu_sq.unsqueeze(0) - 2 * (X @ centers.t())
    dist = dist.clamp_min(0)
    min_sq_dist, labels = torch.min(dist, dim=1)
    return labels, min_sq_dist


def update_centers(X, labels, old_centers):
    """TODO 3：返回更新后的 (K,D) 中心，不修改输入。"""
    K, D = old_centers.shape
    sums = X.new_zeros((K, D))
    index = labels.long()
    sums.index_add_(dim=0, index=index, source=X)
    counts = torch.bincount(index, minlength=K)
    _counts = counts.clamp_min(1).to(X.dtype).unsqueeze(1)
    means = sums / _counts
    is_new_centers = (counts > 0).unsqueeze(1)
    new_centers = torch.where(is_new_centers, means, old_centers)
    return new_centers


# GMM：对角协方差下的 E 步与 M 步。
def gmm_estep(X, weights, means, variances):
    """TODO 4：对角协方差 GMM 的 E 步。"""
    log_weights = torch.log(weights)
    var_reciprocal = 1.0 / variances
    mean_term = (means.square() * var_reciprocal).sum(dim=1)
    x_sq = X.square() @ var_reciprocal.t()
    cross = X @ (means * var_reciprocal).t()        
    quad = x_sq - 2.0 * cross + mean_term

    D = X.shape[1]
    log_var = torch.log(variances).sum(dim=1)
    log_joint = log_weights - 0.5 * (D* math.log(2 * math.pi) + log_var + quad)
    lse = torch.logsumexp(log_joint, dim=1)
    resp = torch.exp(log_joint - lse.unsqueeze(1))
    mean_log_likelihood = lse.mean()

    return resp, mean_log_likelihood


def gmm_mstep(X, resp, reg_covar):
    """TODO 5：返回 weights:(K,), means:(K,D), variances:(K,D)。"""
    Nk = resp.sum(dim=0)
    if bool((Nk <= 1e-12).any()):
        raise ValueError("gmm_mstep: component with zero effective count")
    weights = Nk / Nk.sum()
    means = (resp.t() @ X) / Nk.unsqueeze(1)
    variances = (resp.t() @ X.square()) / Nk.unsqueeze(1) - means.square()
    variances = variances.clamp_min(0) + reg_covar

    return weights, means, variances


# 评价：框架提供原始特征与预测分区，以下函数负责计算指标。
def silhouette_score(X, labels):
    """TODO E1：返回平均 Silhouette，使用欧氏距离（不是平方距离）。"""
    dist = torch.cdist(X, X)
    unique, inverse = torch.unique(labels, return_inverse=True)
    K = unique.numel()
    one_hot = torch.nn.functional.one_hot(inverse, K).to(X.dtype)
    counts = one_hot.sum(dim=0)      
    sum_dist = dist @ one_hot         
    mean_dist = sum_dist / counts
    
    own = mean_dist.gather(1, inverse.unsqueeze(1)).squeeze(1)
    n_i = counts[inverse]
    a = own * n_i / (n_i - 1).clamp_min(1)
    others = mean_dist.masked_fill(one_hot.bool(), float("inf"))
    b = others.min(dim=1).values
    max_ab = torch.maximum(a, b)
    s = torch.where(max_ab > 0, (b-a)/max_ab, torch.zeros_like(a))
    s = torch.where(n_i > 1, s, torch.zeros_like(s))
    return s.mean()


def calinski_harabasz_score(X, labels):
    """TODO E2：返回 CH，框架传入全量原始特征。"""
    unique, inverse = torch.unique(labels, return_inverse=True)
    K = unique.numel()
    one_hot = torch.nn.functional.one_hot(inverse, K).to(X.dtype)
    counts = one_hot.sum(dim=0)
    means = (one_hot.t() @ X) / counts.unsqueeze(1)
    all_means = X.mean(dim=0)
    B = ((means - all_means).square().sum(dim=1) * counts).sum()
    x_sq = (one_hot.t() @ X.square()).sum(dim=1)
    w = x_sq - counts * means.square().sum(dim=1)
    W = w.clamp_min(0).sum()
    if float(W) == 0:
        return 1.0
    CH = (B /(K - 1)) / (W / (X.shape[0]-K))
    return CH



def davies_bouldin_score(X, labels):
    """TODO E3：返回 DB，框架传入全量原始特征。"""
    unique, inverse = torch.unique(labels, return_inverse=True)
    K = unique.numel()
    one_hot = torch.nn.functional.one_hot(inverse, K).to(X.dtype)
    counts = one_hot.sum(dim=0)
    means = (one_hot.t() @ X) / counts.unsqueeze(1)
    mean_dist = torch.cdist(X, means)
    S = (mean_dist * one_hot).sum(dim=0) / counts
    M = torch.cdist(means, means)
    if bool((S <= 1e-8).all()):
        return 0.0
    if bool((M <= 1e-8).all()):
        return 0.0
    M_mask = M.masked_fill(M == 0, float("inf"))
    R = ((S.unsqueeze(1) + S.unsqueeze(0)) / M_mask).max(dim=1).values
    DB = R.mean()
    return DB
```

### 2.2.3 KMeans 三函数的口头版（每段 3 句）

**初始化（20–43）**：先把 `min_sq`（到最近已选中心的平方距离）设成 `inf`，抽第一个点后更新为真实距离；之后每轮用 `torch.multinomial(min_sq, 1)` 按 D² 权重抽下一个，抽完再把 `min_sq` 取小。若所有点重合导致权重全零（`multinomial` 会报错），则退化为"在尚未选中的点里均匀抽"。

**分配（46–53）**：用 `‖x−μ‖² = ‖x‖² − 2x·μ + ‖μ‖²` 把距离写成一次矩阵乘 `X @ centers.t()`，得到 `(N,K)` 矩阵；`clamp_min(0)` 修掉浮点负值后取 `min(dim=1)` 得标签与平方距离。

**更新（56–67）**：`index_add_` 按标签把样本累加到 `(K,D)`，`bincount` 数每簇个数；空簇（`counts==0`）用 `torch.where` **保留旧中心**，保证返回形状恒为 `(K,D)` 且不含 NaN。

### 2.2.4 GMM 两函数的口头版

**E 步（71–87）**：在 log 域算 `log w_k − ½[Σ log 2πσ² + Σ (x−μ)²/σ²]`，其中二次项用 `X² @ (1/σ²)` 与 `X @ (μ/σ²)` 两次 GEMM 展开，避免构造 `(N,K,D)` 张量；再用 `logsumexp` 归一化得 responsibilities，并返回平均对数似然 `lse.mean()` 作为目标值。

**M 步（90–100）**：`N_k = Σ_i r_ik`，权重归一到 1，均值与方差都用同一套加权矩阵乘算出；方差先 `clamp_min(0)`（浮点可能微负）再加 `reg_covar`，保证严格正定；若某成分有效计数 ≤ 1e-12 就抛 `ValueError`，让框架把该重启判失败而不是产出 NaN。

### 2.2.5 三个指标的口头版

**Silhouette**：`a_i` 用"含自己的簇内平均距离"乘 `n_i/(n_i−1)` 还原成不含自己；`b_i` 把自己簇那一列掩成 `inf` 后取最小值；`s=(b−a)/max(a,b)`，单点簇按约定取 0。

**CH**：`B = Σ n_k ‖μ_k − μ̄‖²`，`W = Σ_k [Σ_{i∈k}‖x_i‖² − n_k‖μ_k‖²]`（避免再存残差矩阵），`CH=[B/(K−1)]/[W/(N−K)]`。

**DB**：`S_k` 为簇内平均散度，`M_jk` 为中心距；对角（含重合中心）掩成 `inf` 使该项贡献 0，取每簇最坏比值的均值。

## 2.3 框架怎么调用与校验（三处必需上下文）

### 2.3.1 类型/设备/精度校验

```python
def validate_tensor(value, shape, name):
    if (not isinstance(value, torch.Tensor) or value.device != runtime.device
            or tuple(value.shape) != tuple(shape) or value.dtype != runtime.dtype
            or not bool(torch.isfinite(value).all())):
        precision = str(runtime.dtype).removeprefix("torch.")
        raise ValueError(f"{name}: expected finite {precision} tensor on {runtime.device} with shape {shape}")
    return value


def assign_and_validate(X, centers, implementation):
    labels, distances = implementation.assign_clusters(X, centers)
    if (not isinstance(labels, torch.Tensor) or labels.device != runtime.device
            or labels.shape != (len(X),) or labels.dtype not in (torch.int32, torch.int64)
            or bool((labels < 0).any()) or bool((labels >= len(centers)).any())):
        raise ValueError("assign_clusters: expected integer labels on the configured device")
    distances = validate_tensor(distances, (len(X),), "assign_clusters distances")
    if bool((distances < 0).any()):
        raise ValueError("assign_clusters: negative squared distances")
    return labels, distances
```

结论：**五个算法函数的返回值必须是张量**，且设备、dtype（float32/float64）、形状、有限性全部精确匹配；labels 例外，只能是 int32/int64 且落在 `[0,K)`。

### 2.3.2 KMeans 迭代与收敛判据

```python
def fit_kmeans(X, k, seed, implementation, n_init=3, max_iter=200, tol=1e-4):
    """执行 KMeans 迭代，保留惯性最小的成功重启。"""
    # 每个候选有自己的主种子，每次重启再从中生成子种子。
    X = prepare_fit_input(X, k, n_init, max_iter, tol)
    master = torch.Generator().manual_seed(seed)
    best, histories = None, []
    for restart in range(n_init):
        restart_seed = int(torch.randint(0, 2**32, (1,), generator=master).item())
        history, previous_labels = [], None
        converged, reason = False, "max_iter"
        try:
            centers = validate_tensor(
                implementation.init_centers_kmeanspp(X, k, torch.Generator(device=runtime.device).manual_seed(restart_seed)),
                (k, X.shape[1]), "init_centers_kmeanspp")
            for iteration in range(1, max_iter + 1):
                labels, _ = assign_and_validate(X, centers, implementation)
                updated = validate_tensor(implementation.update_centers(X, labels, centers), centers.shape,
                                       "update_centers")
                shift = tensor_norm(updated - centers)
                relative_shift = shift / max(1.0, tensor_norm(centers))
                centers = updated
                objective = kmeans_inertia(X, centers, labels)
                if not np.isfinite(objective):
                    raise ValueError("non-finite KMeans objective")
                history.append(dict(iteration=iteration, objective=objective,
                                    relative_center_shift=relative_shift,
                                    phase="after_mean_update_before_final_reassignment"))
                unchanged = (torch.equal(labels, previous_labels)
                             if previous_labels is not None else False)
                if unchanged:
                    converged, reason = True, "labels_unchanged"
                    break
                if relative_shift <= tol:
                    converged, reason = True, "relative_center_shift"
                    break
                previous_labels = labels.clone()
            # 使用最终中心重新分配，保证模型参数与导出的簇编号一致。
            labels, _ = assign_and_validate(X, centers, implementation)
```

要点：`n_init` 次重启各自用不同的 `restart_seed`；收敛判据有两条（标签不再变化 / 中心相对位移 ≤ tol）；最后一次"用最终中心重新分配"，保证保存的中心与导出的 `clusters.npy` 一致；目标值是**惯性**（同簇平方距离和），越小越好 → 这解释了报告表 5 的"惯性 74,944.86"。

### 2.3.3 GMM 的 EM 迭代与选优

```python
def fit_gmm(X, k, seed, implementation, n_init=3, max_iter=100, tol=1e-4, reg_covar=1e-4):
    """执行对角 GMM 的 EM 迭代，保留平均对数似然最大的成功重启。"""
    # 每个候选有自己的主种子，每次重启再从中生成子种子。
    X = prepare_fit_input(X, k, n_init, max_iter, tol)
    if not np.isfinite(reg_covar) or reg_covar <= 0:
        raise ValueError("reg_covar must be positive")
    master = torch.Generator().manual_seed(seed)
    best, histories = None, []
    for restart in range(n_init):
        restart_seed = int(torch.randint(0, 2**32, (1,), generator=master).item())
        weights = torch.full((k,), 1.0 / k, dtype=runtime.dtype, device=runtime.device)
        variances = (X.var(dim=0, correction=0) + reg_covar).repeat(k, 1)
        history, decreases = [], 0
        converged, reason = False, "max_iter"
        try:
            means = validate_tensor(
                implementation.init_centers_kmeanspp(X, k, torch.Generator(device=runtime.device).manual_seed(restart_seed)),
                (k, X.shape[1]), "init_centers_kmeanspp")
            resp, previous = estep_and_validate(X, weights, means, variances, implementation)
            history.append(dict(iteration=0, mean_log_likelihood=float(previous)))
            for iteration in range(1, max_iter + 1):
                weights, means, variances = implementation.gmm_mstep(X, resp, reg_covar)
                weights = validate_tensor(weights, (k,), "gmm_mstep weights")
                means = validate_tensor(means, (k, X.shape[1]), "gmm_mstep means")
                variances = validate_tensor(variances, means.shape, "gmm_mstep variances")
                valid = (not bool((weights <= 0).any())
                         and bool(torch.isclose(weights.sum(), weights.new_tensor(1.0),
                                                 **runtime.normalization_tolerances()))
                         and not bool((variances <= 0).any()))
                if not valid:
                    raise ValueError("gmm_mstep: weights must be positive and normalized; variances must be positive")
                # M 步更新后重新计算似然；小幅下降也不能当作收敛。
                resp, current = estep_and_validate(X, weights, means, variances, implementation)
                delta = float(current - previous)
                history.append(dict(iteration=iteration, mean_log_likelihood=float(current),
                                    change=delta, phase="after_parameter_update"))
                decreases += int(delta < 0)
                if 0 <= delta <= tol:
                    converged, reason = True, "nonnegative_mean_likelihood_change"
                    break
                previous = current
            record = dict(restart=restart, restart_seed=restart_seed, n_iter=iteration,
                          converged=converged, stop_reason=reason, objective=float(current),
                          likelihood_decreases=decreases, history=history)
            histories.append(record)
            if best is None or current > best["objective"]:
                best = dict(record, labels=resp.argmax(dim=1), weights=weights.clone(),
                            means=means.clone(), variances=variances.clone())
        except (ValueError, FloatingPointError) as error:
            histories.append(dict(restart=restart, restart_seed=restart_seed,
                                  converged=False, stop_reason="failed", error=str(error),
                                  history=history))
    if best is None:
        raise FitFailed("GMM", histories)
    best["restarts"] = histories
    return export_model(best)
```

要点：初值用 KMeans++ 的中心、等权重、全体方差 + `reg_covar`；每次 M 步后重算似然，`0 ≤ Δ ≤ tol` 才算收敛；**选优依据是平均对数似然**（`current > best`），而报告 2.6 的异常正是"似然最高但几何指标差"——根因在"目标函数与评价指标不同"，不在实现。

### 2.3.4 指标口径：谁用子集、谁用全量

```python
METRIC_SPECS = {
    "silhouette": dict(function="silhouette_score", direction="maximize", scope="subset", bounds=(-1., 1.)),
    "calinski_harabasz": dict(function="calinski_harabasz_score", direction="maximize", scope="full", bounds=(0., None)),
    "davies_bouldin": dict(function="davies_bouldin_score", direction="minimize", scope="full", bounds=(0., None)),
}
METRICS = tuple(METRIC_SPECS)
```

```python
    # 所有候选共用同一评价子集，避免抽样差异影响比较。
    sample = np.sort(np.random.default_rng(config["silhouette_seed"]).choice(
        len(X), config["silhouette_sample_size"], replace=False))
```

```python
def compute_metric(X, labels, function):
    cluster_count = int(torch.unique(labels).numel())
    if not 2 <= cluster_count < len(X):
        return dict(value=None, status="undefined", reason="requires 2 <= actual clusters < samples")
    try:
        raw = function(X, labels)
        if isinstance(raw, torch.Tensor):
            if raw.ndim != 0 or raw.device != runtime.device:
                raise ValueError("metric must return a scalar on the configured device")
            raw = raw.item()
        if not isinstance(raw, (float, int, np.floating, np.integer)) or isinstance(raw, (bool, np.bool_)):
            raise ValueError("metric must return a scalar number")
        value = float(raw)
        if not np.isfinite(value):
            raise ValueError("metric returned a non-finite value")
        return dict(value=value, status="ok", reason=None)
    except NotImplementedError as exc:
        return dict(value=None, status="not_implemented", reason=str(exc))
    except (ValueError, FloatingPointError, TypeError, AttributeError) as exc:
        return dict(value=None, status="failed", reason=f"{type(exc).__name__}: {exc}")


def evaluate_partition(X, labels, sample, implementation):
    X = torch.as_tensor(X, dtype=runtime.dtype, device=runtime.device)
    labels = np.asarray(labels)
    if labels.shape != (len(X),) or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("evaluation requires one nonnegative integer label per input row")
    ids, sizes = np.unique(labels, return_counts=True)
    device_labels = torch.as_tensor(labels, dtype=torch.int64, device=runtime.device)
    subset = torch.as_tensor(sample, dtype=torch.int64, device=runtime.device)
    metrics = {}
    # Silhouette 取公共子集，CH 和 DB 使用全量原始特征。
    for name, spec in METRIC_SPECS.items():
        data, partition = ((X[subset], device_labels[subset]) if spec["scope"] == "subset"
                           else (X, device_labels))
        function = getattr(implementation, spec["function"], None)
        if function is None:
            metrics[name] = dict(value=None, status="failed", reason=f"missing {spec['function']}")
        else:
            metrics[name] = compute_metric(data, partition, function)
            value = metrics[name]["value"]
            low, high = spec["bounds"]
            if value is not None and ((low is not None and value < low - 1e-7)
                                      or (high is not None and value > high + 1e-7)):
                metrics[name] = dict(value=None, status="failed", reason="metric outside its valid range")
    sample_covered_clusters = int(torch.unique(device_labels[subset]).numel())
    return dict(actual_k=len(ids), cluster_ids=ids.tolist(), cluster_sizes=sizes.tolist(),
                sample_covered_clusters=sample_covered_clusters, metrics=metrics,
                **{name: metrics[name]["value"] for name in METRIC_SPECS})
```

要点：
- `scope="subset"` 只有 Silhouette → 用固定 3000 行（同一种子 20261011 抽出，**所有候选共用**，避免抽样差异污染比较）；CH/DB 为 `full`，用全量 56000×512。
- `compute_metric` 还检查指标是否落在合法区间（Silhouette ∈ [−1,1]，CH/DB ≥ 0）、是否有限标量，所以实现里退化情况要返回**有限**哨兵值。

## 2.4 表 4–表 8 的复算路径

| 报告表 | 复算方式（只读，不重训） |
|---|---|
| 表 4 候选总表 | 读 `outputs_eval_.../summary.json` 的 `groups`：每组的 Silhouette/CH/DB 均值与跨种子标准差、`min_cluster`、ARI |
| 表 5 K=10 明细 | 同目录 `runs`：目标值（惯性/对数似然）、簇大小、耗时；代表运行的 `clusters.npy` 即提交文件 |
| 表 6 十种子 | `p2_robustness` 输出（60 候选、180 重启）；`analyze_p2_results.py` 独立复算 45 对 ARI 并出图 |
| 表 7/表 8 冻结干预 | 读两个已保存的 GMM 模型（seed17、seed20261123），冻结均值只改权重/协方差，CPU float64 全量重算指标 |

---

# 第三部分 现场演示与命令

## 3.1 环境前提

本机默认 `python` **没有** torch（实测 `import torch` 报 `ModuleNotFoundError`）。演示前：

```bash
conda activate ai26
python -c 'import torch; print(torch.__version__)'
```

## 3.2 第一题（本机 CPU 可当场跑，约 10 秒级）

```bash
cd LABs/LAB2/code/q1_neural_network
python -m pytest -q                                   # 公开接口自检
python main.py --task expression --device cpu --output outputs_check/expression
python main.py --task gradient   --device cpu --output outputs_check/gradient
python -m utils.plot outputs_check/gradient           # 离线重画四图之一
```

## 3.3 第二题（全量拟合按约定走 Slurm；本机只做自检/小数据）

```bash
cd LABs/LAB2/code/q2_clustering
python extras.py self-check --device cpu                    # 8 个算法/指标用例
python extras.py check-output --output outputs_eval_T0008_20261119_223025_177703   # 需本地完整输出目录
# 全量：python main.py --device cpu --output outputs_check（耗时较长，建议按约定提交 Slurm）
```

小数据链路（演示"框架能跑到出图"最快）：

```bash
python extras.py run --device cpu --development \
  --input toy_features.npz --config config_dev.json --output outputs_dev
python extras.py check-output --development --input toy_features.npz --output outputs_dev
```

---

# 第四部分 20 问速答

| # | 追问 | 回答要点 |
|---:|---|---|
| 1 | 为什么 `hidden` 用 `ModuleList` 不用 `Sequential` | 梯度诊断要逐层 `register_forward_hook` 拿激活前 `z`，并要能 `isinstance(model.activation, ...)`；`ModuleList` 保留逐层可见性，属性名还必须叫 `hidden` 才能 `strict=True` 加载初值 |
| 2 | 输出层为什么没有激活 | 标量回归，目标是实数值；加激活会把输出限制在 (0,1) 或压缩梯度 |
| 3 | 损失为什么 `.mean()` 不是 `.sum()` | 均值使损失与批量解耦，报告里的 MSE 是逐样本均方误差；`sum` 会让学习率的有效尺度随 batch 变化 |
| 4 | 为什么记录损失要 `no_grad` | 记录不需要梯度，避免 3000 步累积计算图导致显存/内存暴涨 |
| 5 | 为什么循环写 `range(steps+1)` 又 `if step==steps: break` | 为了在 `step=0`（初始模型）和 `step=steps`（最后一次更新后）都能记录，同时保证更新次数恰为 `steps` |
| 6 | `zero_grad` 为什么必须在 `backward` 前 | 反向传播是累加 `.grad`，不清零会把上一步的梯度加进来，等价于动量式错误更新 |
| 7 | ρℓ 是怎么算的 | `gradient_profile` 用 hook 抓每层激活前输出，`autograd.grad` 求 ∂L/∂z，取 RMS 后除以输出端 RMS；首末各采一次，固定 128 样本 |
| 8 | 为什么首末采样固定 128 个 | 四组、两步之间可比；全量 1024 采样对结论没有额外信息，反而更慢 |
| 9 | KMeans++ 为什么用 `multinomial` 不用 `argmin` | `argmin` 会确定性地选中"离已有中心最远的点"，退化为中心点总是极值点，失去随机性与理论保证；`multinomial` 按 D² 概率抽样才符合 k-means++ 定义 |
| 10 | 距离为什么要展开成 `X² + μ² − 2Xμᵀ` | 一次 GEMM 得 `(N,K)`，不用存 `(N,K,D)`；`clamp_min(0)` 修掉浮点负值，避免后续 `sqrt`/比较出错 |
| 11 | 空簇为什么保留旧中心 | 框架要求返回形状恒为 `(K,D)` 且有限；随机重播种会让同类候选的重启结果不可比，置 NaN 直接触发 `non-finite` 校验失败 |
| 12 | GMM 为什么要对数域 | `exp(−½quad)` 在 512 维下方差极大时会上溢/下溢；`logsumexp` 先减最大值再指数，数值稳定 |
| 13 | E 步为什么能只用两次矩阵乘 | `Σ_d (x−μ)²/σ² = Σ x²/σ² − 2Σ xμ/σ² + Σ μ²/σ²`，三项分别是 `X² @ (1/σ²)ᵀ`、`X @ (μ/σ²)ᵀ`、行向量和，都是 `(N,K)` |
| 14 | `reg_covar` 的作用 | 保证每个对角方差严格为正；否则出现 0 方差时 `1/σ² → inf`，E 步直接 NaN。本题 1e-4 |
| 15 | M 步为什么对零计数抛错 | 零计数意味着该成分"饿死"，`N_k` 做分母会 NaN；抛 `ValueError` 让框架把这次重启记为 `failed` 并换下一个重启（`n_init=3`），而不是污染整个候选 |
| 16 | Silhouette 为什么抽样 3000 | 全量 `cdist` 是 56000²≈31 亿元素（float32 约 12.5 GB）；3000×3000 只需 36 MB。抽样固定种子、所有候选共用，比较仍公平（报告已声明口径） |
| 17 | CH 的 `W==0` 为什么返回 1.0、DB 退化为什么返回 0.0 | 数学上发散/无定义，但框架要求有限标量且检查取值区间；返回 `inf` 会被判 `failed`。这两个哨兵只在极端退化时出现 |
| 18 | 指标里为什么用 `unique`+`inverse` | 框架传进来的是**抽样后**的标签，可能缺簇、不连续（如只剩 {2,5,7}），不能假设是 `0..K−1`；`inverse` 重映射后再算，公式仍然正确 |
| 19 | `clusters.npy` 是怎么来的 | 主指标（Silhouette 跨种子均值）选出 `kmeans_k10_seed17`，取该候选代表运行的标签直接导出，形状 `(56000,) int32`，行序与原始数据一致，未重编号 |
| 20 | K=10 的 Silhouette 0.961 会不会太高 | 0.961 说明"簇内平均距离远小于最近异簇距离"，在本数据（512 维、10 个近似均衡的簇）上是可分的合理结果；它只是内部几何指标，**不等于**分类准确率，报告也只用它做相对比较 |

---

# 第五部分 边界与诚实措辞

验收时如果被问到"这套东西有什么不足"，按下面口径答，不要说过头话：

1. **Silhouette 用 3000 行子集**，不是全量；报告表 3 已写明，CH/DB 才是全量。
2. **K 选择只用 2 个种子**（17、42）；10 种子扩展只覆盖 K ∈ {8,10,12}，不是全部 8 个 K。
3. **GMM 异常只有一个种子**（20261123），且 2.6 的干预是**冻结均值、只换权重/协方差**，没有重新训练 —— 报告"适用范围与局限"已声明。
4. **`init_centers_kmeanspp` 的 fallback 有理论边界**：若 `K` 大于不同点个数，`remain` 抽空后 `torch.randint(0, 0)` 会抛 `RuntimeError`（该异常不在框架捕获范围内）。正式数据 56000×512 不可能触发；如被追问，直说"这是已知边界，更稳的写法是 `remain.numel() == 0` 时回退到 `k % N`"。
5. **`from utils.runtime import device`（第 16 行）未被使用**：模板自带，实现里靠 `X.device` 继承设备；留着无害，不影响任何结果。
6. **Q1 数字来自本机 CPU，Q2 来自 Slurm A100**：报告表 0 已分列，不可互换表述；不同设备/版本可能有末位数值差异。
7. **图 5/图 6 的绘图脚本在 `_tmp/T0009/make_figures.py`（本地，非提交内容）**，数据源是 `outputs_eval_...`；被问"图怎么画的"时，说明是只读重绘，不涉及重新拟合。

---

# 附录 本文档自检

- 代码段来源：`submit/code/q1_neural_network/models.py`、`train.py`、`submit/code/q2_clustering/submission.py` 全文；框架片段由 `_tmp/T0026/snip/*.py` 用 `sed` 从 `code/` 对应行区间提取，未手工改写。
- 行号引用：经 `grep -n` 核对（如 `train.py:89` 为 `fit_kmeans`、`:146` 为 `fit_gmm`、`evaluate.py:8` 为 `compute_metric`、`utils/data.py:12` 为 `METRIC_SPECS`）。
- 哈希：`sha256sum` 实测，与报告 2.4 节 `clusters.npy` 前缀一致。
- 未改动任何提交文件、报告或实验产物。
