# 第7轮复现说明（BRIDGE 诊断）

> 2026-12-14。对应 `verimem_plan_v7.md`、`round7_experiment_log.md`、`decision_log_v7.md`、`method_freeze_v7.md`。
> 本轮为诊断性实验，不用于 valid 提交；valid 保留 control **54.40（1104053）**。

## 1. 环境

- m1：`/tmp/venv-cim/bin/python`（torch 2.10.0+cu128，CUDA available）；`import sam2` 指向 `/tmp/sam2_rcms_dev/sam2`（v6 补丁版）。
- 数据：`/tmp/formal377/train`（S2 dev 帧+标注）；baseline 预测 `/tmp/v4/a3_s2dev`；事件 `/mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json`。
- 脚本：`cim/experiments/v7/`（m1 同步在 `/tmp/v7/`）。
- 辅助：本地 `m1lib.py` 通过 m1 OpenCode 2004 `/session/{id}/shell` 运行/上传；m2/m3 可用 `rc.py` + 7860 terminal。

## 2. 关键命令（m1）

```bash
cd /mnt/workspace/cv_group/cim/core
PY=/tmp/venv-cim/bin/python

# E1 未来恢复诊断
$PY /tmp/v7/future_recovery.py \
  --events /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --ann /tmp/formal377/train/Annotations --pred /tmp/v4/a3_s2dev \
  --out /mnt/workspace/cv_group/cim/results/v7/diag/future_recovery.json

# E2 延迟锚点 oracle（hard5 可加 --videos 0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186）
$PY /tmp/v7/delayed_anchor_repair.py \
  --events /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --anchor-source gt \
  --out-dir /tmp/v7/oracle_delayed_s2dev \
  --log /mnt/workspace/cv_group/cim/results/v7/diag/oracle_delayed_s2dev.jsonl \
  --rev-root /tmp/v7/rev_oracle

# E3 baseline 自锚点
$PY /tmp/v7/delayed_anchor_repair.py \
  --events /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --anchor-source pred \
  --out-dir /tmp/v7/self_anchor_s2dev \
  --log /mnt/workspace/cv_group/cim/results/v7/diag/self_anchor_s2dev.jsonl \
  --rev-root /tmp/v7/rev_self

# 补齐无事件视频的 baseline symlink（保证 100 视频齐全）
$PY /tmp/v7/fill_baseline.py --out /tmp/v7/oracle_delayed_s2dev
$PY /tmp/v7/fill_baseline.py --out /tmp/v7/self_anchor_s2dev

# 评测 + 聚合
$PY /mnt/workspace/cv_group/cim/eval/run_eval.py --tag oracle_delayed_s2dev \
  --videos /mnt/workspace/cv_group/cim/data/splits/s2_dev.json \
  --pred-root /tmp/v7/oracle_delayed_s2dev \
  --ann-root /tmp/formal377/train/Annotations \
  --meta /mnt/workspace/datasets/MOSEv2/meta_train.json \
  --out /tmp/v7/eval_oracle_delayed_s2dev --workers 4
$PY /mnt/workspace/cv_group/cim/eval/aggregate.py --results /tmp/v7/eval_oracle_delayed_s2dev \
  --out /tmp/v7/eval_oracle_delayed_s2dev --name oracle_delayed_s2dev

# E4a 提案 probe / 保存 anchor
$PY /tmp/v7/proposal_probe.py \
  --out /mnt/workspace/cv_group/cim/results/v7/proposals/proposal_probe_s2dev.json \
  --local-radius 250
$PY /tmp/v7/proposal_anchor_save.py \
  --out-dir /mnt/workspace/cv_group/cim/results/v7/proposals/anchors_first \
  --meta-out /mnt/workspace/cv_group/cim/results/v7/proposals/proposal_anchors_first_s2dev.json
```

## 3. 结果路径

- 诊断：`cim/results/v7/diag/{future_recovery.json,oracle_delayed_s2dev.jsonl,self_anchor_s2dev.jsonl,...}`
- 评测：`cim/results/v7/metrics/{oracle_delayed_s2dev.jsonl,self_anchor_s2dev.jsonl,summary_*.json,...}`
- 提案：`cim/results/v7/proposals/{proposal_probe_s2dev.json,proposal_probe_hard5.json,proposal_anchors_first_s2dev.json,anchors_first/}`
- 临时预测：`/tmp/v7/{oracle_delayed_s2dev,self_anchor_s2dev,oracle_delayed_hard5,self_anchor_hard5}`（不随仓库分发）。

## 4. 注意事项

- `/tmp/v4/a3_s2dev` 是 baseline 预测；evaluate 时必须 `--ann-root /tmp/formal377/train/Annotations`（不是 `/mnt/workspace/datasets/MOSEv2/Annotations`，后者未解压）。
- 事件视频 98 个；S2 dev 另有 5twvf4ju、61urdhg8 无重现事件，需 `fill_baseline.py` 补齐，否则 eval 只有 98 视频、与 baseline 不可比。
- 本轮未运行 test/valid；control 54.40 保持。
