# MANIFEST：本册文件清单

生成时间：2026-12-04（T0028 返工后重新生成）｜文件数（不含本文件）：16

| 文件 | 字节 | 行 | SHA-256 |
|---|---:|---:|---|
| `00_submit_checklist.md` | 2,018 | 41 | `c3f343fdcf312b70b5632457276134e80eec37a4cc4acd1f8f80aa573bd59a8d` |
| `01_report_map.md` | 4,241 | 58 | `a32a80c73299be7cfc8fea4673002581c70593783ce46e31fc3866ec1e6c35c9` |
| `02_code_walkthrough.md` | 46,351 | 798 | `00a5cf58aa59b9d6e3943e10a62fcef7e52482ee1c066c1db7290698a245b161` |
| `03_extension_code.md` | 87,476 | 1517 | `08d61b29bbe6b2d19e10d12e07898f9bb8199c870f9ee371bcced25b9d9665b2` |
| `04_experiments_inventory.md` | 5,757 | 40 | `ab55b831d3de4b21ff26db629e78b80c94130c5a86228fc77c3bad2fc7ec7228` |
| `code/gmm/gmm_anomaly.py` | 27,105 | 464 | `3a7fd72690668aea09088ded7549177694e134f33079d659d13dfeb78116d894` |
| `code/gmm/run_gmm_anomaly_T0023.sbatch` | 2,451 | 71 | `ab69eb7bc0f7b382c15f37ca98aeff9661d19368d8d09fc97b000cc143f204f6` |
| `code/gmm/verify_gmm_cpu.py` | 7,427 | 113 | `1300c5fdeada71a029dd00cd5ca73d50cd870d55a94b95806e8141d9f79c6bad` |
| `code/p2/analyze_p2_results.py` | 11,335 | 203 | `2bc2640d38bb371443f77d66ab551c9eaf2fed67960c7c1505bc1abeb1829df9` |
| `code/p2/p2_config.json` | 391 | 16 | `ffd518d2a5be989fb6b80768be60697bdc6a7aa10b841e0f314cc052a608b1f3` |
| `code/p2/p2_robustness.py` | 19,371 | 337 | `accdd54f7817f9b4665a28393bba468455dfa18cec97caee518efb3032e4b957` |
| `code/p2/run_p2_T0016.sbatch` | 2,804 | 80 | `492fd4643cf17522a013bd27d5c2a68af6c5aad96346fb6003d769271b73e9ce` |
| `code/q1/models.py` | 1,489 | 38 | `4f596de8ed4594d022083191fe8b5bf347383eba40f15b9c9e32f23a6b22f297` |
| `code/q1/train.py` | 1,466 | 36 | `780ad0626a27c302b0becf6f8fa18b0ab8f1962d6885c6df3d61bc8b0fd10051` |
| `code/q2/submission.py` | 6,736 | 161 | `eb2b0d5dc061813ea0e86c1e10dddf1d66cfb216f139834627255b643e738108` |
| `README.md` | 3,687 | 57 | `57cc4aa19d20e16c0a826125f88734a9b904f7681daf394f9daa8720b86e66f0` |

## 用途

- 核对 `code/` 副本是否与源文件一致：与 `submit/code/...`、`code/q2_clustering/...` 逐字节相同。
- 核对两本手册副本是否与 `docs/reports/` 下权威版本一致。
- 本文件不覆盖 `report.pdf` 与 `clusters.npy`（未复制），其哈希见 `00_submit_checklist.md`。
- 注意：本仓库工作区文件为 CRLF（`core.autocrlf=true`），哈希按工作区原始字节计算，不要做行尾转换后再比对。
