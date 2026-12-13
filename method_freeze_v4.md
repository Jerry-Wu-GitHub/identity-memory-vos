# VeriMem-R（第4轮）方法冻结 v1

> 2026-12-13。对应实验 `round4_experiment_log.md`、决策 `decision_log_v4.md`。
> **状态：诊断性方法冻结，不用于 valid 提交。** S2 dev 上未超过 baseline，按计划保留 control 54.40。

## 1. 组成

| 模块 | 说明 | 资产/开关 |
|---|---|---|
| 基线 | 零样本 SAM2.1-Large（train）/ 官方 Large MSS-LVT16 + RCMS（valid 观察） | 外部权重 |
| CIM v1 | 负原型 + 局部重检测 + 保守门控 | `cim/core/sam2_rcms_cim` |
| IVer-D | 默认/候选身份校验器（1078 维） | `cim/results/v2/iver_d/iver.pt` |
| 多尺度候选 | 1/16 + 1/8 + 1/4，正原型相关峰 top-2，每峰 decode 3 个 multimask | `--cim_multiscale_candidate 1` |
| Candidate selector | 11 维 Logistic，排序多尺度候选 | `cim/results/v4/candidate_selector/selector.json` |
| 原始候选模式 | 绕过 CIM 面积/负证据/运动门控，交给 selector | `--cim_raw_candidates 1` |
| W=3 时序确认 | 连续 3 个 redetect 事件面积比 0.5–2、质心位移≤0.2、frame gap≤4 才提交 | `--cim_confirm_w 3 --cim_confirm_gap 4` |
| per-object 记忆修复 | 提交后只清空当前目标的非条件记忆 | `--verimem_repair 1`（V-CIM 路径） |

## 2. 冻结参数（第4轮 dev 实验）

- 多尺度：levels `[1,0]`（1/8、1/4），每层 top-2，multimask 3。
- Selector：`cim_selector_tau=0.8`；特征 `[IVer score, log 面积比, |log 面积比|, log10 面积, object score, IoU 头, p0, neg_max, log w, log h, 质心位移]`。
- 时序确认：`W=3`、`gap=4`、面积比 [0.5,2]、质心位移 ≤0.2。
- V-CIM 消融路径：`vcim_tau_hi=0.5`、`vcim_delta=0.15`、`vcim_stride=5`、`vcim_max_trigger=200`；global `absent_n=3`、`global_stride=1`、`use_anchors=1`。
- 修复：per-object non-cond memory clear（radius=`num_maskmem*stride`）。

## 3. 冻结结果

| 变体 | S2 dev J&F | Δ vs B0 | 说明 |
|---|---:|---:|---|
| B0 | 72.09 | — | 零样本 SAM2.1-L |
| Oracle per-object（非部署） | 82.64 | +10.55 | 完美 GT 重捕获上限 |
| A3/A4/A5/A8/A9（保守 V-CIM） | 72.09 | 0.00 | 0 切换；安全但惰性 |
| A6 多尺度 + selector + W=3 | 71.60 | **−0.49** | 9 胜/11 负/80 平；ntx3bu3p −32.45、toff20or −13.65 |
| A7 A6 + raw per-object repair | 71.08 | **−1.01** | repair 反而伤 5s7/o5w9z7uf |
| 5 困难视频（A6） | 59.59 | +0.08 | W=3 挡住瞬时误检；5s7 +0.43 |

- **不进入 test/valid**：G2/G3 未通过。
- 最佳官方 valid 仍为 **control 54.40（1104053）**；baseline 54.35（1102402）第二保险。

## 4. 复现命令（S2 dev）

```bash
cd /mnt/workspace/cv_group/cim/core
DATA_ROOT=${DATA_ROOT:-/tmp/formal377/train}   # m2 用 /tmp/formal377_m2
python run_batch.py --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --video_dir "$DATA_ROOT/JPEGImages" \
  --ann_dir "$DATA_ROOT/Annotations" \
  --out_dir /tmp/v4/ms_sel_full_s2dev \
  --video_list ../data/splits/s2_dev.json --dtype fp16 \
  --cim 1 --redetect 1 --readout 0 \
  --vcim 1 --vcim_veto 1 --vcim_veto_tau 1.1 --vcim_accept_tau 0.0 \
  --cim_raw_candidates 1 --cim_multiscale_candidate 1 \
  --cim_selector_json ../results/v4/candidate_selector/selector.json \
  --cim_selector_tau 0.8 --cim_confirm_w 3 --cim_confirm_gap 4 \
  --vcim_ckpt ../results/v2/iver_d/iver.pt --save_masks 1
```

> 注：上面的 `video_dir`/`ann_dir` 是示意；m2 用 `/tmp/formal377_m2/{JPEGImages,Annotations}`，m1 用 `/tmp/formal377/train/{JPEGImages,Annotations}`。

## 5. 版本纪律

- 本文件冻结第4轮“多尺度 + selector + W=3”变体；任何阈值/特征改动必须新建 v2 并在 S2 dev 重新评估。
- 该变体为负结果，不得用于 valid 提交；valid 保留 control 54.40。
