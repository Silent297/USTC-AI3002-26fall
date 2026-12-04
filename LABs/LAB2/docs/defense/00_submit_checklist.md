# 00 提交物清单与校验

提交包保持原样：全部内容仍在 `LABs/LAB2/submit/`，本文件夹只是**阅读副本**（`code/` 下三个 .py 与提交版逐字节相同）。

## 五件套

| 文件 | 大小 | 行数 | SHA-256 |
|---|---:|---:|---|
| `submit/report.pdf` | 911,244 B | 16 页 | `05ab320f4981903975187b52d6c2caeda6e07b0d366091c2111391ea15b30e60` |
| `submit/code/q1_neural_network/models.py` | 1,460 B | 38 | `4f596de8ed4594d022083191fe8b5bf347383eba40f15b9c9e32f23a6b22f297` |
| `submit/code/q1_neural_network/train.py` | 1,466 B | 36 | `780ad0626a27c302b0becf6f8fa18b0ab8f1962d6885c6df3d61bc8b0fd10051` |
| `submit/code/q2_clustering/submission.py` | 6,736 B | 161 | `eb2b0d5dc061813ea0e86c1e10dddf1d66cfb216f139834627255b643e738108` |
| `submit/code/data/clusters.npy` | 224,128 B | — | `31ada1977a80ade1af2614f781ee07fe1f6ae836bc54b952cd719d88c5b1921b` |

`clusters.npy`：形状 `(56000,)`、dtype `int32`、10 个非空簇、簇大小 5,049–6,308，与报告 2.4 节写的 SHA-256 前缀 `31ada197…c5b1921b` 一致。

## 现场校验（Windows PowerShell）

```powershell
cd LABs/LAB2/submit
Get-FileHash code/data/clusters.npy -Algorithm SHA256
Get-FileHash report.pdf -Algorithm SHA256
```

或在 Git Bash / WSL：

```bash
cd LABs/LAB2/submit && sha256sum code/data/clusters.npy report.pdf
```

## 与本文件夹副本的关系

| 副本 | 源文件 | 一致性 |
|---|---|---|
| `code/q1/models.py` | `submit/code/q1_neural_network/models.py` | 逐字节（`cp`） |
| `code/q1/train.py` | `submit/code/q1_neural_network/train.py` | 逐字节 |
| `code/q2/submission.py` | `submit/code/q2_clustering/submission.py` | 逐字节 |

`report.pdf` 与 `clusters.npy` **不复制**：前者体积大且需按页翻阅，后者是二进制产物；两者均按上表哈希核对。

运行日志、完整输出目录按课程要求保留在本地：Q1 `code/q1_neural_network/outputs_T0006_20261119_01/`，Q2 `code/q2_clustering/outputs_eval_T0008_20261119_223025_177703/`。
