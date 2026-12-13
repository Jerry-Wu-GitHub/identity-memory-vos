# 第4轮复现与资产说明（VeriMem-R 诊断）

> 2026-12-13。三机 m1/m2/m3（3 × L20 48GB）。**本轮无 valid 提交**；control 54.40 保持最佳。
> 关联：`verimem_plan_v4.md`、`round4_experiment_log.md`、`decision_log_v4.md`、`method_freeze_v4.md`。

## 1. 代码与数据

- 代码根：`cim/core`；venv：`/tmp/venv-cim`（重启后按 `cim/requirements.txt` 重建）。
- m1：`/tmp/formal377/train/{JPEGImages,Annotations}`（367 视频）；`/tmp/valid_all`（valid）。
- m2：`/tmp/formal377_m2/{JPEGImages,Annotations}`（367 视频，从 train 分卷抽取）；`/tmp/mose_train_pool`（628 pool）。
- m3：本轮未参与；venv 已建。
- 关键代码：`sam2_rcms_cim/sam2/sam2_video_predictor.py`（`verimem_*`、`cim_multiscale_candidate`、`cim_selector_*`、`cim_confirm_*`）、`run_batch.py`。

## 2. 资产与哈希

| 资产 | 路径 | SHA / 说明 |
|---|---|---|
| IVer-D | `cim/results/v2/iver_d/iver.pt` | `cb1b318da38e9141080d4732a2fec3feb51679e07e1a3cd2a06a31f3300c3307` |
| IVer v3 官方 | `cim/results/v3/iver_official/iver.pt` | AUROC 0.8553（m1） |
| TrustGate 检测器 | `cim/results/v2/gate_final/detector.json` | `a0deeeebf87577c714953f96fe2569cb622e268b3802e6cb33e8abeee4491ed8` |
| Candidate selector | `cim/results/v4/candidate_selector/selector.json` | 11 维 Logistic，val AUC 0.868 |
| control 包 | `cim/results/v3/valid433_control.zip` | `533bb42d685d76d0cca251323bb26cce0a7404d7b78c731bc709e75185a1b465`，54.40 |
| baseline 包 | `/mnt/workspace/12_3_class/submission_official_sam21L_rcms_full433.zip` | 54.35 |

## 3. 复现命令

### 3.1 D1/D4 重现统计

```bash
# m1; 输出 cim/results/v4/diag/s2dev_events.json
python diag_s2.py   # 见 tmp 脚本；读取 /tmp/formal377/train 与 /tmp/formal/dev_base
```

### 3.2 D2 Oracle GT re-init

```bash
# m1; 输出 /tmp/v4/oracle_s2dev_perobj
python /tmp/oc4_oracle_reinit.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377/train/JPEGImages \
  --ann_dir /tmp/formal377/train/Annotations \
  --out_dir /tmp/v4/oracle_s2dev_perobj \
  --videos ../data/splits/s2_dev.json --dtype fp16 --min_absent 1
```

### 3.3 S2 dev V-CIM 消融 A3/A4/A5/A8/A9

```bash
# A3: 单帧 verified recovery
python run_batch.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir /tmp/formal377/train/JPEGImages --ann_dir /tmp/formal377/train/Annotations \
  --out_dir /tmp/v4/a3_s2dev --video_list ../data/splits/s2_dev.json --dtype fp16 \
  --cim 1 --redetect 1 --readout 0 \
  --vcim 1 --vcim_veto 0 --vcim_tau_hi 0.5 --vcim_delta 0.15 \
  --vcim_stride 5 --vcim_max_trigger 200 \
  --verimem_global 0 --verimem_repair 1 --verimem_write_absent 0 \
  --vcim_ckpt ../results/v2/iver_d/iver.pt --save_masks 1
# A4: + write freeze（--verimem_write_absent 1）
# A5: + global（--verimem_global 1 --verimem_use_anchors 1 --verimem_global_stride 1）
# A8: A5 + --neg_topk 0
# A9: A5 + --vcim_anchor_add 1.1（只用首帧 anchor）
```

### 3.4 多尺度 + selector + W=3（最终安全变体）

```bash
DATA_ROOT=/tmp/formal377/train   # m2 用 /tmp/formal377_m2
python run_batch.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir "$DATA_ROOT/JPEGImages" --ann_dir "$DATA_ROOT/Annotations" \
  --out_dir /tmp/v4/ms_sel_full_s2dev --video_list ../data/splits/s2_dev.json --dtype fp16 \
  --cim 1 --redetect 1 --readout 0 \
  --vcim 1 --vcim_veto 1 --vcim_veto_tau 1.1 --vcim_accept_tau 0.0 \
  --cim_raw_candidates 1 --cim_multiscale_candidate 1 \
  --cim_selector_json ../results/v4/candidate_selector/selector.json \
  --cim_selector_tau 0.8 --cim_confirm_w 3 --cim_confirm_gap 4 \
  --vcim_ckpt ../results/v2/iver_d/iver.pt --save_masks 1
```

### 3.5 评测

```bash
python eval/run_eval.py --tag ms_sel_full --videos ../data/splits/s2_dev.json \
  --pred-root /tmp/v4/ms_sel_full_s2dev \
  --ann-root "$DATA_ROOT/Annotations" \
  --out /tmp/v4/eval_ms_sel_full --workers 6
```

## 4. 结果文件

- `cim/results/v4/metrics/`：`base_s2dev.jsonl`、`oracle_perobj.jsonl`、`oracle_min5.jsonl`、`raw_only*.jsonl`、`raw_full*.jsonl`、`ms_sel_full.jsonl`。
- `cim/results/v4/diag/`：`s2dev_events.json`、`oracle_*_analysis.json`、`candidate_stats.json`、`s2dev_candidate_ceiling.json`、`s2dev_multiscale_ceiling.json`、`ms_sel_full_analysis.json`、`d5_valid15_behavior.json`。
- 预测目录（临时，不随仓库）：`/tmp/v4/oracle_s2dev_perobj`、`/tmp/v4/ms_sel_full_s2dev`、`/tmp/v4/a3_s2dev` 等。

## 5. 注意事项

1. **test/valid 未运行**：G2/G3 未通过，按计划 Gate-3/Gate-4 不进入 test/valid；control 54.40 保留。
2. **多尺度候选**是必要组件，但全量 S2 dev any-correct trigger 仅 11.51%；selector 不能改变候选基础 precision。
3. `cim_confirm_w=3` 能挡瞬时误检，但不能挡 `ntx3bu3p`/`toff20or` 的持续性高置信误检。
4. 关闭 `--cim_raw_candidates`/`--cim_multiscale_candidate`/`--cim_selector_json`/`--cim_confirm_w` 时逐位回退到 CIM/B0。
5. valid 官方行为观察（D5）只使用首帧 GT + `vcim_stats_only`，不使用逐帧 GT。
