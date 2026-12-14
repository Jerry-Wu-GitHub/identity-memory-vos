# 第5轮复现说明（TRACE / GridVer / DINO）

> 对应报告：`round5_research_report.md`；实验记录：`round5_experiment_log.md`；决策：`decision_log_v5.md`。
> 设备：3 × NVIDIA L20（45GB）、8 核 / 62GB；数据/权重在 `/mnt/workspace`，临时帧/预测在 `/tmp`。
> 结论：候选生成从 13.8% 提升到约 70% ceiling；最好可部署 top-1 30.4%（D8），未达 G2；valid 保留 control 54.40。

## 1. 环境与资产

```bash
# 三机：venv（已有）
source /tmp/venv-cim/bin/activate
# 依赖：torch 2.10.0+cu128、torchvision 0.25、timm 1.0.27、scikit-learn 1.8、transformers 5.8
```

| 资产 | 路径 | 说明 |
|---|---|---|
| 零样本 SAM2.1-L | `/mnt/workspace/models/sam2/sam2.1_hiera_large.pt` | train/dev 推理 |
| 官方 MOSEv2 Large | `/mnt/workspace/12_3_class/models/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt` | valid |
| 第4轮 IVer-D | `cim/results/v2/iver_d/iver.pt` | GridVer 初始化/对照 |
| 官方 IVer v3 | `cim/results/v3/iver_official/iver.pt` | valid 观察 |
| 第4轮 selector | `cim/results/v4/candidate_selector/selector.json` | 仅对照 |
| DINOv2 ViT-S/14 | `torch.hub` 缓存：`/root/.cache/torch/hub/facebookresearch_dinov2_main`、`checkpoints/dinov2_vits14_pretrain.pth` | 84MB；HF 不通，权重从 dl.fbaipublicfiles 下载 |
| control zip | `cim/results/v3/valid433_control.zip` | SHA `533bb42d…`；54.40 |

## 2. 第5轮脚本

所有脚本在 `cim/experiments/v5/`；远程执行时同步到 `/tmp/v5/`。

| 步骤 | 脚本 | 输出 |
|---|---|---|
| D1 事件级候选天花板 | `d1_events_json.py` | `cim/results/v5/diag/event_ceiling_ms_340.json` |
| D2 模板/网格/ROI 候选 | `d2_template_probe.py`、`d2_grid_probe.py`、`d2_grid_roi_probe.py` | `d2_*.json` |
| D3 候选 bank/特征 | `d3_candidate_bank.py`、`d3_bank_iver.py` | `d3_bank_*.json` |
| D4 1-step 时序 | `d4_temporal_shadow.py` | `d4_temporal_hard5.json` |
| D5 W=3 颜色链 | `d5_shadow_chain.py` | `d5_shadow_hard5.json` |
| D6 DINO 重排序 | `d6_dino_rerank.py` | `d6_dino_hard5*.json` |
| D7 DINO 影子链 | `d7_dino_shadow.py` | `d7_dino_shadow_hard5.json` |
| D8/D8b 密集候选/DINO | `d6_dino_rerank.py --stride 24`（+ ROI） | `d6_dino_hard5_s24*.json` |
| D9 pool reranker | `make_image_grid.py`（DINO 版）+ `train_dino_fusion.py` | `dino_fusion_pool*.json` |
| trace_probe 钩子 | `patch_trace_probe.py`、`patch_trace_method.py`、`trace_method.txt` | 默认关闭；备份 `.orig_trace` |

## 3. 关键命令（m1 示例）

```bash
cd /mnt/workspace/cv_group
source /tmp/venv-cim/bin/activate

# D1：340 事件与多尺度候选对齐
python /tmp/v5/d1_events_json.py \
  --npz-dir /tmp/v4/collect_ms_s2dev_m1 \
  --events-json /mnt/workspace/cv_group/cim/results/v4/diag/s2dev_events.json \
  --out cim/results/v5/diag/event_ceiling_ms_340.json --window 2

# D6/D8：DINO 重排序（hard5；stride 24 为 D8）
python /tmp/v5/d6_dino_rerank.py \
  --data-root /tmp/formal377/train \
  --events-json cim/results/v4/diag/s2dev_events.json \
  --videos 0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186 \
  --gridver cim/results/v5/gridver_v2.pt \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --stride 24 --radius 200 --out cim/results/v5/d6_dino_hard5_s24.json

# D7：DINO W=3 影子链
python /tmp/v5/d7_dino_shadow.py ... --out cim/results/v5/d7_dino_shadow_hard5.json

# D9：628 pool DINO image-grid（m1 分片）
python /tmp/v5/make_image_grid.py \
  --data-root /tmp/mose_train_pool \
  --events-json cim/results/v5/pool_events_m1.json \
  --videos-json cim/data/splits/pool_m1.json \
  --out-dir cim/results/v5/image_grid_dino_m1 \
  --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --stride 24 --radius 200 --max-events-per-video 3

# D9：学习式 DINO+GridVer reranker
python /tmp/v5/train_dino_fusion.py \
  --npz-dir cim/results/v5/image_grid_dino_m1 \
  --train-videos-json cim/data/splits/pool_m1.json \
  --gridver cim/results/v5/gridver_v2.pt \
  --hard5-json cim/results/v5/d6_dino_hard5_s24_feat.json \
  --out cim/results/v5/dino_fusion_pool_feat.json
```

## 4. 结果与结论

| 实验 | 关键结果 |
|---|---|
| D1 | 340 事件；trigger ±2 90.6%；any-correct ±2 13.8%（default-failure 16.7%） |
| D2 | 5 困难视频合并 any-correct 约 70%（16/23） |
| D4/D5 | 1-step 时序 13–17%，W=3 颜色链 8.7%；均负 |
| D6 | DINO 融合 top-1 26.1%、top-5 recall 72.7% |
| D7 | DINO 影子链 8.7–13.0%；负 |
| D8 | stride24+DINO `0.3p+dino` top-1 **30.4%（7/23）**、top-5 34.8% |
| D8b | 最佳候选集 ceiling 16/23（69.6%），但 DINO 融合 top-1 26.1% |
| D9 | pool 学习式 reranker hard5 AUC 0.934/0.892，但 top-1 5–6/23、阈值 precision 0.2–0.46 |

## 5. 注意事项

- `/mnt/workspace` 不是三机共享，结果/代码需要按机器分别同步；m1 的 `sam2` 实际导入 `/tmp/sam2_rcms_dev`，m2/m3 导入 repo 路径。
- `trace_probe` 默认关闭；未打补丁不影响 B0/CIM/TrustGate。
- HF 不可达；DINOv2 通过 `torch.hub` + `dl.fbaipublicfiles.com` 加载，m1 已缓存；m2 需复制缓存或直接下载权重。
- 所有阈值只在 S2 dev/S1 dev/5 困难 videos 上选择；未运行 S2/S1 test，未提交 valid 方法包；control 54.40 保持。
