# 第6轮复现说明（VERITAS：候选生成 scale + no-GT 验证）

> 对应报告：`round6_research_report.md`；实验记录：`round6_experiment_log.md`；决策：`decision_log_v6.md`；方法冻结：`method_freeze_v6.md`。
> 设备：3 × NVIDIA L20（45GB）、8 核 / 62GB；数据/权重在 `/mnt/workspace`，临时数据在 `/tmp`。
> 结论：GT-dedup 会高估；no-GT 1,200 hard5 ceiling 65.2%，但 metadata verifier 仅 22.6% OOF / 8.7% 迁移；G2 未过；valid 保留 control 54.40。

## 1. 环境与资产

```bash
# 三机
source /tmp/venv-cim/bin/activate
# torch 2.10.0+cu128、cv2 4.11、scikit-learn 1.8
```

| 资产 | 路径 | 说明 |
|---|---|---|
| 零样本 SAM2.1-L | m1/m2 `/mnt/workspace/models/sam2/sam2.1_hiera_large.pt`；m3 `/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_large.pt` | 候选生成 |
| 官方 MOSEv2 L | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` | 未用于本轮方法 |
| DINOv2 ViT-S/14 | `~/.cache/torch/hub/facebookresearch_dinov2_main` + `dinov2_vits14_pretrain.pth` | patch pilot |
| 第5轮 GridVer | `cim/results/v5/gridver_v2.pt`（m1） | DINO pilot 的 p |
| 事件 | `cim/results/v6/events/s2dev_events.json` | 340 事件 |
| control zip | `cim/results/v3/valid433_control.zip` | 54.40 |

## 2. 关键脚本

| 脚本 | 用途 |
|---|---|
| `cim/experiments/v6/build_candidate_bank_v6.py` | batched 模板/grid/ROI 候选；`--dedup-no-gt --max-keep 1200`；JSONL 增量 + resume |
| `/tmp/v6/train_verifier_v6c.py` | 事件级相对特征 + HGB；GroupKFold by video；OOF/阈值 |
| `/tmp/v6/train_verifier_v7.py` | 更丰富特征（rank/z/margin/source） + 正例权重；支持 `--eval-jsonl` |
| `/tmp/v6/verifier_transfer.py` | 训练/评估跨集迁移 |
| `/tmp/v6/dino_patch_pilot.py` | DINOv2 patch/CLS/grid/负原型；hard5 23 事件 |
| `/tmp/v6/ceiling_stats.py` | 事件级 ceiling、default-failure、缺席/面积分层 |

## 3. 关键命令（m1 示例）

```bash
cd /mnt/workspace/cv_group/cim/core
source /tmp/venv-cim/bin/activate

# GT-dedup 候选（诊断；不要用于可部署结论）
python /mnt/workspace/cv_group/cim/experiments/v6/build_candidate_bank_v6.py \
  --data-root /tmp/formal377/train \
  --events-json /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --videos-file /tmp/v6/shard_a.txt \
  --out /mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_shard_a.json \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --grid-stride 24 --roi-stride 64 --radius 200 --crop-size 1024 --batch-size 64

# no-GT 1,200 候选（可部署口径）
python /mnt/workspace/cv_group/cim/experiments/v6/build_candidate_bank_v6.py \
  --data-root /tmp/formal377/train \
  --events-json /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --videos-file /tmp/v6/shard_a.txt \
  --out /mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_nogt_a.json \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --grid-stride 24 --roi-stride 64 --radius 200 --crop-size 1024 --batch-size 64 \
  --dedup-no-gt --max-keep 1200

# ceiling 统计
python /tmp/v6/ceiling_stats.py \
  /mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_shard_a.json.jsonl \
  /mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_shard_b.json.jsonl

# 事件级 verifier（no-GT）
python /tmp/v6/train_verifier_v7.py \
  /mnt/workspace/cv_group/cim/results/v6/candidates/s2dev_nogt_a.json.jsonl \
  --eval-jsonl /mnt/workspace/cv_group/cim/results/v6/candidates/hard5_nogt_1200.json.jsonl \
  --folds 3 --iters 150

# DINO patch pilot（hard5；m3 数据根）
python /tmp/v6/dino_patch_pilot.py \
  --data-root /tmp/formal377_hard5 \
  --events-json /mnt/workspace/cv_group/cim/results/v6/events/s2dev_events.json \
  --videos 0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186 \
  --gridver /mnt/workspace/cv_group/cim/results/v6/gridver_v2.pt \
  --ckpt /mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --out /mnt/workspace/cv_group/cim/results/v6/patch_hard5.json
```

## 4. 结果与结论

| 实验 | 关键结果 |
|---|---|
| GT-dedup 211 事件 | any-correct 67.3%；default-failure 53.1%；≥30 帧 27.3%；<0.5% 62.0% |
| no-GT hard5 1,200 | any-correct 65.2%（15/23）；26,670 候选 / 558 正确 |
| GT-dedup verifier 211 OOF | top-1 64.5%（**泄漏**） |
| GT-dedup → no-GT hard5 | top-1 4.3%（1/23） |
| no-GT 53 事件 OOF | top-1 22.6%；commit precision th=0.7 0.50 |
| no-GT 53 → hard5 | top-1 8.7%（2/23） |
| DINO patch hard5 | best top-1 26.1%（6/23）；未超第5轮 D8 30.4% |

- G2 未通过；不集成、不提交 valid；control **54.40** 保持。
- 复现注意：
  - GT-dedup 与 no-GT 必须分开目录/文件名；报告中明确标注。
  - 候选 JSONL 支持增量写入；中断后重跑同一 `--out` 会自动 resume（跳过已完成事件）。
  - m1/m2 2000 端口 terminal 服务不可用；使用 7860 `/terminal` 或 OpenCode 2004 `/pty`。
  - 三机 `/mnt/workspace` 不共享；结果需按机器同步。
