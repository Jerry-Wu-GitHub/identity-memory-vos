#!/usr/bin/env python3
"""Build first-frame competitor caches for CIM.

Usage:
  python amg_cache.py --videos 2smf7uq9 c8lutf29 8jsm23a7
  python amg_cache.py --list /path/videos.txt --out /mnt/workspace/cv_group/cim/mining/out
"""

import argparse
import base64
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2

DEFAULT_WEIGHTS = "/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_large.pt"
DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_DATA = "/mnt/workspace/cv_group/data/valid"
DEFAULT_OUT = "/mnt/workspace/cv_group/cim/mining/out"
TOP_K = 8


def l2(x, eps=1e-6):
    return x / max(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def mask_rle(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return base64.b64encode(rle["counts"]).decode("ascii")


def save_mask(path, mask):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(max(union, 1))


class FeaturePooler:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.transforms = None
        import sam2.sam2_image_predictor as ip

        self.transforms = ip.SAM2Transforms(
            resolution=model.image_size,
            mask_threshold=0.0,
            max_hole_area=0.0,
            max_sprinkle_area=0.0,
        )

    def __call__(self, image_rgb):
        t = self.transforms(image_rgb)[None].to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            backbone_out = self.model.forward_image(t)
            _, vision_feats, _, feat_sizes = self.model._prepare_backbone_features(
                backbone_out
            )
        low = vision_feats[-1]  # (HW, 1, C)
        c = low.shape[-1]
        h, w = feat_sizes[-1]
        feats = low.permute(1, 2, 0).view(1, c, h, w).float()
        return feats, (h, w)

    @staticmethod
    def pool(feats, mask, thresh):
        h, w = feats.shape[-2:]
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(feats.device)
        m = torch.nn.functional.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
        m = (m > thresh).float().flatten(1)
        f = feats.reshape(feats.shape[1], -1)
        pooled = (f @ m[0]) / m[0].sum().clamp_min(1.0)
        v = pooled.cpu().numpy().astype(np.float32)
        return v / max(np.linalg.norm(v), 1e-6)


def process_video(video_id, model, amg, pooler, data_root, out_root, weights=DEFAULT_WEIGHTS, ann_subdir="Annotations"):
    img_path = os.path.join(data_root, "JPEGImages", video_id, "00000.jpg")
    image = np.array(Image.open(img_path).convert("RGB"))
    h, w = image.shape[:2]
    ann_dir = os.path.join(data_root, ann_subdir, video_id)
    flat = os.path.join(ann_dir, "00000.png")
    target_masks = {}
    if os.path.exists(flat):
        ann = np.array(Image.open(flat))
        obj_ids = [int(v) for v in np.unique(ann) if int(v) > 0]
        target_masks = {str(o): (ann == o) for o in obj_ids}
    else:
        for name in sorted(os.listdir(ann_dir)):
            d = os.path.join(ann_dir, name)
            p = os.path.join(d, "00000.png")
            if os.path.isdir(d) and os.path.exists(p):
                m = np.array(Image.open(p))
                if m.ndim == 3:
                    m = m[..., 0] if m.shape[-1] == 1 else m.max(axis=-1)
                target_masks[name] = m > 127
        obj_ids = sorted(int(k) for k in target_masks if str(k).isdigit())
        target_masks = {str(o): target_masks[str(o)] for o in obj_ids}
    if not obj_ids:
        raise RuntimeError(f"{video_id}: no foreground object in first-frame annotation")
    image_hw = (h, w)
    for k, m in target_masks.items():
        if m.shape != image_hw:
            raise RuntimeError(f"{video_id}: mask {k} shape {m.shape} != image {image_hw}")

    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        amg_masks = amg.generate(image)
    feats, feat_size = pooler(image)
    amg_secs = time.time() - t0

    target_pos = {
        str(o): pooler.pool(feats, target_masks[str(o)], thresh=0.0) for o in obj_ids
    }
    entry = {
        "video_id": video_id,
        "frame": 0,
        "frame_size": [h, w],
        "source": {
            "amg_checkpoint": os.path.abspath(weights),
            "amg_config": DEFAULT_CONFIG,
            "points_per_side": AMG_KWARGS["points_per_side"],
            "pred_iou_thresh": AMG_KWARGS["pred_iou_thresh"],
            "stability_score_thresh": AMG_KWARGS["stability_score_thresh"],
            "crop_n_layers": AMG_KWARGS["crop_n_layers"],
            "feature_level": "backbone_fpn[-1] (no no_mem_embed)",
            "feat_size": list(feat_size),
            "embed_dim": int(feats.shape[1]),
            "amg_seconds": round(amg_secs, 2),
        },
        "targets": {},
    }
    npz_arrays = {}
    for oid in obj_ids:
        okey = str(oid)
        tmask = target_masks[okey]
        tarea = int(tmask.sum())
        tpos = target_pos[okey]
        npz_arrays[f"target_{okey}"] = tpos.astype(np.float16)

        comps, comp_embs = [], []
        selected = []

        gt_comp = []
        for other in obj_ids:
            if other == oid:
                continue
            omask = target_masks[str(other)]
            sim = float(np.dot(tpos, target_pos[str(other)]))
            gt_comp.append((sim, other, omask))
        gt_comp.sort(key=lambda x: -x[0])

        def try_add(cand_mask, cand_sim, source, amg_index=None):
            for _, existing, _ in selected:
                if mask_iou(cand_mask, existing) > 0.85:
                    return False
            emb = pooler.pool(feats, cand_mask, thresh=0.5)
            row = len(comp_embs)
            comp_embs.append(emb)
            selected.append((cand_sim, cand_mask, emb))
            area = int(cand_mask.sum())
            comps.append(
                {
                    "frame": 0,
                    "source": source,
                    "amg_index": amg_index,
                    "mask_png": None,
                    "area": area,
                    "area_ratio": round(float(area) / max(tarea, 1), 4),
                    "iou_target": round(mask_iou(cand_mask, tmask), 6),
                    "sim": round(float(cand_sim), 6),
                    "embedding_row": row,
                    "mask_size": [h, w],
                }
            )
            return True

        for sim, other, omask in gt_comp:
            try_add(omask, sim, "gt_instance")

        amg_cands = []
        for i, m in enumerate(amg_masks):
            cm = m["segmentation"].astype(np.uint8)
            area = int(cm.sum())
            ratio = area / max(tarea, 1)
            if not (0.25 <= ratio <= 4.0):
                continue
            iou = mask_iou(cm, tmask)
            if iou >= 0.1:
                continue
            emb = pooler.pool(feats, cm.astype(bool), thresh=0.5)
            sim = float(np.dot(tpos, emb))
            amg_cands.append((sim, i, cm.astype(bool), emb))
        amg_cands.sort(key=lambda x: -x[0])
        n_before = len(selected)
        for sim, i, cm, emb in amg_cands:
            if len(selected) - n_before >= TOP_K:
                break
            try_add(cm, sim, "amg", amg_index=i)

        for k, c in enumerate(comps):
            p = os.path.join(out_root, "masks", video_id, f"{okey}_comp{k}_{c['source']}.png")
            save_mask(p, selected[k][1])
            c["mask_png"] = os.path.relpath(p, out_root)
            c["mask_rle"] = mask_rle(selected[k][1])

        tp = os.path.join(out_root, "masks", video_id, f"{okey}_target.png")
        save_mask(tp, tmask)
        sims = [c["sim"] for c in comps]
        entry["targets"][okey] = {
            "target_mask_png": os.path.relpath(tp, out_root),
            "area": tarea,
            "keyframes": [0],
            "n_amg_proposals": len(amg_masks),
            "n_gt_instances": len(gt_comp),
            "crowding": {
                "n_candidates": len(comps),
                "sim_top1": round(max(sims), 4) if sims else None,
                "sim_mean": round(float(np.mean(sims)), 4) if sims else None,
            },
            "competitors": comps,
        }
        npz_arrays[f"comp_{okey}"] = np.stack(comp_embs).astype(np.float16) if comp_embs else np.zeros((0, feats.shape[1]), np.float16)

    os.makedirs(os.path.join(out_root, "competitors"), exist_ok=True)
    with open(os.path.join(out_root, "competitors", f"{video_id}.json"), "w") as f:
        json.dump(entry, f, indent=2)
    os.makedirs(os.path.join(out_root, "emb"), exist_ok=True)
    np.savez_compressed(os.path.join(out_root, "emb", f"{video_id}.npz"), **npz_arrays)
    return entry


AMG_KWARGS = dict(
    points_per_side=32,
    pred_iou_thresh=0.8,
    stability_score_thresh=0.9,
    crop_n_layers=0,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--list", default=None)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--ann-subdir", default="Annotations")
    ap.add_argument("--crop-n-layers", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    videos = list(args.videos)
    if args.list:
        with open(args.list) as f:
            videos += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    videos = sorted(set(videos))
    if not videos:
        raise SystemExit("no videos given")

    AMG_KWARGS["crop_n_layers"] = args.crop_n_layers
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam2(args.config, args.weights, device=device, apply_postprocessing=False)
    model.eval()
    amg = SAM2AutomaticMaskGenerator(model, **AMG_KWARGS)
    pooler = FeaturePooler(model, device)

    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    for vid in videos:
        done = os.path.join(args.out, "competitors", f"{vid}.json")
        if os.path.exists(done) and not args.overwrite:
            print(f"[skip] {vid}")
            continue
        t0 = time.time()
        try:
            e = process_video(vid, model, amg, pooler, args.data, args.out, args.weights, args.ann_subdir)
        except Exception as exc:
            print(f"[fail] {vid}: {exc}")
            manifest.setdefault(vid, {})["error"] = str(exc)
            with open(manifest_path, "w") as f:
                json.dump(manifest, f, indent=2)
            continue
        manifest[vid] = {
            "frame_size": e["frame_size"],
            "seconds": round(time.time() - t0, 1),
            "targets": {
                k: {
                    "area": v["area"],
                    **v["crowding"],
                    "n_amg": v["n_amg_proposals"],
                    "n_gt": v["n_gt_instances"],
                }
                for k, v in e["targets"].items()
            },
            "schema": "v0",
        }
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[ok] {vid} {manifest[vid]['seconds']}s targets={list(e['targets'])}")


if __name__ == "__main__":
    main()
