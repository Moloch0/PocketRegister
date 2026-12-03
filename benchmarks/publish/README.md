# Pair 与稀疏模式发布基准

`run.py` 在完全相同的分层抽样 cohort 上比较四种公开 API 调用：

- 32 个进程并行调用单对 `align(..., objective="rmsd")`；
- 32 个原生线程调用 `align_pairs(..., objective="rmsd")`；
- 32 个进程并行调用单对 `align(..., objective="tm", d0=0.5)`；
- 32 个原生线程调用 `align_pairs(..., objective="tm", d0=0.5)`。

正式口径使用 10k 数据库、`seed=20261119` 和每个点数层最多
800 对的抽样规则，固定得到 88,476 对。cohort 只生成一次，四种调用严格复用相同的
pair 顺序。

正式结果见 [`report.md`](report.md)。每组实验报告32核端到端总时长和按
累计原生耗时计算的单核吞吐量。

## 运行

从 `PocketRegister` 根目录运行：

```bash
py=/public/home/luoliheng/miniconda3/envs/lightning_env/bin/python
out=/tmp/pocketregister_pair_vs_sparse_32c_88476

export PYTHONPATH=/public/home/luoliheng/project_sys/lib/pepclust/pocketclust:\
/public/home/luoliheng/project_sys/lib/pepclust/algorithm/PocketRegister
export OMP_NUM_THREADS=32
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

taskset -c 0-31 "$py" benchmarks/publish/run.py \
  --workers 32 \
  --threads 32 \
  --output "$out"
```

输出目录必须尚不存在。若需要换用其他数据库或 cohort 大小，可以传入
`--database`、`--cap-per-length`、`--seed`，并用 `--expected-pairs 0` 关闭默认的
88,476 对数量检查。

## 输出

- `cohort.csv`：四种调用共同使用的固定样本；
- `pair_scores.csv`：每对样本在每种 objective 和模式下的结果及原生耗时；
- `mode_differences.csv`：稀疏模式减去 pair 模式的逐对数值差；
- `summary.json`：配置、指纹、墙钟性能、共享准备时间和一致性检查；
- `report.md`：适合直接阅读或发布的汇总表。

报告中的总时长包含公开 Python API 调用和结果收集。单核吞吐量按
`pair_count / summed_native_seconds` 计算。pair 模式的 `align()` 总是返回完整
alignment；稀疏模式按公开默认值使用 `return_alignment=False`。稀疏结果中的逐对
`elapsed_ns` 不包含共享 node 准备时间，该时间在 `summary.json` 中单独报告。
