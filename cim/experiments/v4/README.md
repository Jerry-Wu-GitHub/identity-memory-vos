# 第4轮实验脚本（VeriMem-R 诊断）

这些脚本是第4轮实际运行的实验脚本，保留硬编码的实验机路径（m1/m2 的 `/tmp/formal377*`、`/mnt/workspace/cv_group/cim`）。复现前请先按 `v4_repro.md` 准备数据/权重/venv。

## Python

| 脚本 | 用途 |
|---|---|
| `diag_s2.py` | S2 dev 重现事件、缺席长度、基线重现 IoU、缺席空率（D1/D4） |
| `oracle_reinit.py` | GT 重现帧注入 oracle；`--min_absent` 控制是否只做≥N 帧；per-object 清理 |
| `analyze_s2.py` | 读取 baseline/oracle/eval 的 `video_metrics.jsonl`，输出整体、分桶、胜负、top 案例 |
| `cand_ceiling_args.py` | 给定 collect 缓存与视频列表，统计候选数/正确数/trigger any-correct（候选天花板） |
| `train_candidate_selector.py` | 628 pool verifier-val 上训练 11 维 Logistic candidate selector |
| `eval_cand_5.py` | 5 个困难视频上比较 IVer/selector 的 top-1 与 trigger precision/recall |

## Shell（实验机命令）

| 脚本 | 用途 |
|---|---|
| `run_d5.sh` | 官方模型 valid15 `vcim_stats_only` |
| `run_oracle_perobj.sh` / `run_oracle_min5.sh` | S2 dev per-object oracle（全部事件 / 缺席≥5） |
| `run_collect_ms_full.sh` | S2 dev 多尺度候选 collect |
| `run_ms_sel_full.sh` | S2 dev 多尺度+selector+W=3（A6） |
| `run_a3.sh` / `run_a4.sh` / `run_a5.sh` / `run_a7.sh` / `run_a8.sh` / `run_a9.sh` | 消融 A3/A4/A5/A7/A8/A9 |
| `run_neg_s2dev.sh` | S2 dev 负原型采集（D5/selector 辅助） |

## 注意

- 脚本中的 `/tmp/v4/...` 是实验临时目录；结果已按 `v4_repro.md` 归档到 `cim/results/v4/`。
- 预测 PNG、collect npz、valid zip 不随仓库提交；只提交指标/诊断 JSON。
- 脚本不含 token/密钥；Codabench 提交记录见 `submission_log_v2.md` 等。
