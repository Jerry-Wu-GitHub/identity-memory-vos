# Competitor cache schema (draft v0, 2026-12-10)

Owner: Agent C (`cim/mining/`). Frozen at H2. Consumer: Agent A (`core/` CIM readout).

## Directory layout

```
mining/out/
  competitors/<video_id>.json
  masks/<video_id>/<obj_id>_target.png
  masks/<video_id>/<obj_id>_comp<k>_<source>.png
  emb/<video_id>.npz
  manifest.json
```

## JSON per video

```json
{
  "video_id": "2smf7uq9",
  "frame": 0,
  "frame_size": [1080, 1920],
  "source": {
    "amg_checkpoint": "/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_large.pt",
    "amg_config": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "points_per_side": 32,
    "pred_iou_thresh": 0.8,
    "stability_score_thresh": 0.9,
    "crop_n_layers": 0,
    "feature_level": "backbone_fpn[-1] (no no_mem_embed)",
    "feat_size": [64, 64],
    "embed_dim": 256
  },
  "targets": {
    "1": {
      "target_mask_png": "masks/2smf7uq9/1_target.png",
      "area": 12345,
      "keyframes": [0],
      "n_amg_proposals": 87,
      "n_gt_instances": 0,
      "crowding": {"n_candidates": 8, "sim_top1": 0.9123, "sim_mean": 0.8511},
      "competitors": [
        {
          "frame": 0,
          "source": "amg" | "gt_instance",
          "amg_index": 13,
          "mask_png": "masks/2smf7uq9/1_comp0_amg.png",
          "mask_rle": "<compressed COCO RLE counts, utf-8 string>",
          "area": 1234,
          "area_ratio": 1.31,
          "iou_target": 0.012,
          "sim": 0.8712,
          "embedding_row": 0,
          "mask_size": [1080, 1920]
        }
      ]
    }
  }
}
```

## Embeddings (`emb/<video_id>.npz`)

- `target_<obj_id>`: float16 `(256,)`, L2-normalized masked average pooling of
  `model.forward_image` -> `_prepare_backbone_features` -> `vision_feats[-1]`
  (lowest-resolution FPN, same tensor as `SAM2VideoPredictor._track_step`'s
  `current_vision_feats[-1]`, i.e. `_cim_raw_hw` in Agent A's patch).
- `comp_<obj_id>`: float16 `(K, 256)`, same pooling for kept competitors, row
  order == `competitors` order (`embedding_row`).
- Pooling rule: bilinear resize mask to feat size, threshold (target: >0.0 on
  bilinear values to match `_cim_pool` with logits; competitors: >0.5), masked
  mean over spatial tokens, then L2 normalize.

`sim` is cosine(target, competitor) in that embedding space. Agent A may ignore
the cached `sim`/embeddings and recompute from `mask_png` with
`set_cim_competitor_masks`; both paths are numerically consistent.

## Mining rules (draft)

- AMG proposals per video first frame: `SAM2AutomaticMaskGenerator` with
  `points_per_side=32, pred_iou_thresh=0.8, stability_score_thresh=0.9,
  crop_n_layers=0` (Agent A's fixed params).
- Per target, keep proposals with `iou_target < 0.1` and
  `area_ratio in [0.25, 4]`; rank by cosine sim to target anchor; take top
  `K=8`; deduplicate selected proposals with pairwise mask IoU > 0.85.
- Other annotated instances in the first frame (palette PNG values > 0) are
  always added as `source="gt_instance"` competitors (legal: first-frame
  exhaustive annotation when `first_frame_exhaustive_anno=true`).
- No per-frame GT is ever read; only frame 0 annotation is used.
