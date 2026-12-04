# LAB2 验收材料（2026-12-05）

> 这一册把验收要用到的东西集中到一处：提交物清单与哈希、报告页码速查、代码讲解手册、两项拓展的代码全文，以及拓展实验总清单。
> **提交包本身没有动**：仍在 `LABs/LAB2/submit/`，本册只放阅读副本。

## 10 分钟走查路线（建议顺序）

| 时间 | 做什么 | 翻这里 |
|---|---|---|
| 1 min | 确认交了什么、哈希对不对 | [00_submit_checklist.md](00_submit_checklist.md) |
| 2 min | 报告 16 页结构，知道每页讲什么 | [01_report_map.md](01_report_map.md) |
| 3 min | 必做实验的代码：`models.py` / `train.py` / `submission.py` 全文与逐行要点 | [02_code_walkthrough.md](02_code_walkthrough.md) 第 1–2 章 |
| 2 min | 报告里两项拓展（2.3 十种子、2.6 冻结干预）的代码 | [03_extension_code.md](03_extension_code.md) 第 0–2 章 |
| 2 min | 六个高频追问的口径 | 02 第 4 章（20 问）、03 第 4 章（12 问） |

## 文件夹结构

```
docs/defense/
├── README.md                  本文件：导航与用法
├── MANIFEST.md                本册全部文件的 SHA-256 与行数（可核对副本是否被改）
├── 00_submit_checklist.md     提交五件套 + 哈希 + 现场校验命令
├── 01_report_map.md           报告页码 ↔ 表 0–8 / 图 1–8 ↔ 代码与产物
├── 02_code_walkthrough.md     必做实验代码手册（提交版三个 .py 全文 + 框架调用 + 20 问）
├── 03_extension_code.md       两项拓展代码手册（7 个文件全文 + 逐函数索引 + 12 问）
├── 04_experiments_inventory.md 已执行实验总清单（必做 + 拓展 + P1/P2/PCA + 边界）
└── code/                      可直接打开阅读/运行的源码副本
    ├── q1/  models.py, train.py                 ← 提交版
    ├── q2/  submission.py                       ← 提交版
    ├── p2/  p2_robustness.py, p2_config.json,
    │        analyze_p2_results.py, run_p2_T0016.sbatch        ← 报告 2.3
    └── gmm/ gmm_anomaly.py, verify_gmm_cpu.py,
             run_gmm_anomaly_T0023.sbatch                        ← 报告 2.6
```

## 用法建议

- **打印**：`01_report_map.md` 一页 + `00_submit_checklist.md` 一页即可；两本手册各 800/1500 行，屏幕检索比纸质更快（按小节标题跳转）。
- **现场被问"代码在哪"**：先指 `code/` 下对应文件，再翻 02/03 的逐函数索引表（行号与文件一致）。
- **被问"报告里没有的拓展"**：翻 `04_experiments_inventory.md`，它把 Q1 三项消融、P1 反例、PCA 也一并登记了。
- **别在本册里改代码**：要改就改 `code/` 原路径（`submit/` 与 `code/q2_clustering/` 等），改完同步本册副本，否则 MANIFEST 会不一致。

## 与源文件的关系

| 本册文件 | 源文件 |
|---|---|
| `02_code_walkthrough.md` | `docs/reports/defense_code_digest.md`（T0026 交付） |
| `03_extension_code.md` | `docs/reports/extension_code_digest.md`（T0027 交付） |
| `04_experiments_inventory.md` | `docs/tasks/EXPERIMENTS.md` |
| `code/q1/*`、`code/q2/submission.py` | `submit/code/...`（提交版） |
| `code/p2/*`、`code/gmm/*` | `code/q2_clustering/...`（工作区） |

副本一致性以 `MANIFEST.md` 的哈希为准；`report.pdf`（16 页）与 `clusters.npy` 未复制，按 `00_submit_checklist.md` 的哈希核对原文件。

## 一句话状态

必做：Q1 八组 + Q2 32 候选全部完成并核验；拓展：6 组独立实验 + 1 组可视化，其中十种子与冻结干预已写入报告 2.3/2.6；提交物五件套哈希见 00。
