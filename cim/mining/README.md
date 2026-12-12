# cim/mining — 首帧竞争候选挖掘（Agent C）

为 CIM 的负证据记忆提供首帧竞争者：AMG 类无关提案 + 多目标视频其他实例首帧 GT。
只读首帧标注，不读逐帧 GT。

## 快速使用

```bash
# 1) 生成缓存（valid/dev60 同上，换 --data / --videos）
python amg_cache.py --data /mnt/workspace/cv_group/data/valid \
  --videos 2smf7uq9 c8lutf29 8jsm23a7

# 小目标建议开 crop（只影响挖掘，不改推理器）
python amg_cache.py --data ... --out .../out_crop1 \
  --crop-n-layers 1 --videos 36cc4055 8jsm23a7

# 2) 自检（PNG/RLE/面积/IoU/sim 全量复核）
python check_cache.py --cache .../out

# 3) 可视化
python ../viz/first_frame_panel.py --videos 2smf7uq9 c8lutf29  # 见 viz 目录
```

## 产物

```
out/
  competitors/<video_id>.json      # 目标/竞争者元数据 + crowding 统计
  masks/<video_id>/*.png           # 视频原始分辨率二值 mask（目标+竞争者）
  emb/<video_id>.npz               # target_<oid>/comp_<oid> 嵌入（256 维，FP16）
  manifest.json                    # 每个视频的秒数与 crowding 汇总
```

格式细节见 `schema.md`；供 A 的推理器读取用 `comp_loader.py`：

```python
from comp_loader import apply_to_state
state = predictor.init_state(...)
apply_to_state(predictor, state, cache_root, video_id)  # 必须在 add_new_mask 之前
for oid in ids: predictor.add_new_mask(state, 0, oid, mask0 == oid)
```

## 覆盖与质量（2026-12-10/11）

- valid 15：20 个 target，163 竞争者，自检 0 error。
- dev60：60 视频 72 target，AMG 提案中位 30.5，候选中位 8，top1 sim 中位 0.718。
- 拥挤场景（火烈鸟/考拉/豚鼠/兔群）候选覆盖同类物；单目标场景 top-k 会混入背景。
- 极小目标（36cc4055 0.04%、lcgc29va 0.04%）：crop_n_layers=1 后候选数 2→7/22→69，
  top1 sim 0.293→0.562 / 0.604→0.665；建议 target area<1% 时启用。
- 旧 RCMS-dev 的逐帧改选路径上，AMG 竞争者只改 s_neg/restore，不改最终 mask（见
  `ablation_amg.md`）；潜在增量在 A 的 redetect 门控，需要 dev A/B 验证。

## 归因

- 权重：SAM2.1-Large 零样本（`/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_large.pt`）。
- AMG：`points_per_side=32, pred_iou_thresh=0.8, stability_score_thresh=0.9, crop_n_layers=0/1`。
- 过滤：`iou_target<0.1`，`area_ratio∈[0.25,4]`，按 sim top-8，IoU>0.85 去重；GT 其他实例必入池。
- 嵌入与 A 端 `_cim_raw_hw` 同源（`forward_image → _prepare_backbone_features → vision_feats[-1]`）。
