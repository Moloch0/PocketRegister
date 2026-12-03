# PocketRegister pair 与稀疏模式正式基准

本报告采用固定的 10k 数据库同长度分层 cohort，对公开单对 API `align()` 和公开
稀疏批量 API `align_pairs()` 进行等价性与性能比较。四组实验严格复用相同的
88,476 对样本。

## 正式口径

- 数据库节点数：9,999；
- 同长度分层数：132；
- 每个长度层最多抽取 800 对；
- 抽样种子：`20261119`；
- cohort 数量：88,476 对；
- cohort SHA-256：`d95a98b997a6491c99976bffa7047550d0331ad1356ea2726ff8e8d84945314d`；
- pair 模式：32 个单线程进程并行调用 `align()`；
- sparse 模式：单进程调用 `align_pairs(..., num_threads=32)`；
- RMSD：`objective="rmsd"`；
- TM：`objective="tm", d0=0.5`；
- sparse 使用公开默认值 `return_alignment=False`；
- CPU affinity 固定为 CPU 0–31，`OMP_NUM_THREADS=32`、`OMP_DYNAMIC=FALSE`，
  `OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。

每组实验报告两个正式指标：

1. **32 核总时长**：公开 Python API 调用及结果收集的端到端墙钟时间；
2. **单核吞吐量**：`pair_count / summed_native_seconds`，沿用历史 benchmark 的
   累计原生耗时口径。

sparse 的逐对 `elapsed_ns` 只统计 prepared pair alignment，不包含共享 node
准备时间；共享准备属于32核总时长。pair 的逐对原生耗时包含每次 `align()` 的
端到端原生计算。

## 性能结果

| Objective | 模式 | 32 核总时长（秒） | 单核吞吐量（对/秒） |
| --- | --- | ---: | ---: |
| RMSD | pair | 7.547416 | 508.87 |
| RMSD | sparse | **4.954653** | **570.86** |
| TM，`d0=0.5` | pair | 4.999264 | 643.82 |
| TM，`d0=0.5` | sparse | **4.209037** | **667.22** |

相对 pair 模式：

- sparse/RMSD 的32核总时长减少 34.35%，速度为 1.52×；单核吞吐量提高 12.18%；
- sparse/TM 的32核总时长减少 15.81%，速度为 1.19×；单核吞吐量提高 3.63%。

## 结果一致性

88,476 对样本全部成功。pair 与 sparse 在以下字段上逐对完全一致：

| Objective | 字段 | 对比结果 |
| --- | --- | ---: |
| RMSD | RMSD | 最大绝对差 0 |
| RMSD | loss | 最大绝对差 0 |
| RMSD | matched count | 不一致 0 对 |
| RMSD | steps | 不一致 0 对 |
| RMSD | unique assignments | 不一致 0 对 |
| TM | RMSD | 最大绝对差 0 |
| TM | TM score | 最大绝对差 0 |
| TM | loss | 最大绝对差 0 |
| TM | matched count | 不一致 0 对 |
| TM | steps | 不一致 0 对 |
| TM | unique assignments | 不一致 0 对 |

数值比较容差为 `1e-9`，实际观测到的最大差值为 0。因此，本 benchmark 同时确认
pair 与 sparse 的公开结果语义完全一致，并确认 sparse 在 RMSD 和 TM 两种目标下均
提高了32核端到端性能与单核累计吞吐量。

## 运行环境

- 日期：2026-12-03；
- 主机：`gpu4`；
- CPU：Intel Xeon Gold 6530；
- Python：3.12.3；
- PocketRegister native API：5；
- native SHA-256：`e191dfb1a59829fd02a1f99f60004fcd96de5f1d1459e90647af10472a745ff9`。

复跑命令和输出字段说明见 [`README.md`](README.md)。
