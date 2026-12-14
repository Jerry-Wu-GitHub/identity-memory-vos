# 第6轮结果目录说明

> 对应报告：`round6_research_report.md`；实验记录：`round6_experiment_log.md`；复现：`v6_repro.md`。
> 大体积候选 JSONL/预测 PNG 不随仓库分发；以下为远程路径与关键数字。

## 远程路径（m1/m2）

| 内容 | 路径 |
|---|---|
| 340 事件 | `/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json` |
| GT-dedup shard A/B（部分） | `/mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_shard_a.json.jsonl`、`s2dev_shard_b.json.jsonl` |
| no-GT shard A（170 事件） | `/mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_nogt_a.json.jsonl` |
| no-GT shard B（170 事件） | `/mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_nogt_b.json.jsonl` |
| no-GT hard5（23 事件） | `/mnt/workspace/cv_group/cim/results/v6/candidates/hard5_nogt_1200.json`（m1） |
| DINO patch hard5 | `/mnt/workspace/cv_group/cim/results/v6/patch_hard5.json`（m3） |

## 关键数字

- no-GT 1,200 全量 340 事件 any-correct 62.6%（213/340）；default-failure 47.2%；hard5 65.2%（15/23）。
- GT-dedup 211 事件 any-correct 67.3%；verifier OOF top-1 64.5%（泄漏）。
- GT-dedup → no-GT hard5 top-1 4.3%。
- no-GT 170 OOF top-1 22.4%；A→B top-1 19.4%、top-5 30.0%；A→hard5 13.0%。
- DINO patch hard5 最好 top-1 26.1%（6/23）。
- 最佳 valid：control 54.40（1104053）；本轮不提交。

## 重建

- 候选：`cim/experiments/v6/build_candidate_bank_v6.py`（`--dedup-no-gt --max-keep 1200`）。
- 统计：`cim/experiments/v6/ceiling_stats.py`。
- verifier：`cim/experiments/v6/train_verifier_v7.py`、`verifier_transfer.py`。
- DINO patch：`cim/experiments/v6/dino_patch_pilot.py`。
