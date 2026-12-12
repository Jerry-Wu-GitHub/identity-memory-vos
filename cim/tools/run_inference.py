#!/usr/bin/env python3
"""Resumable SAM2.1 video inference on MOSEv2 splits (B-side evaluation runs).

Saves per-frame palette PNGs to <pred-root>/<vid>/<frame>.png with pixel value
= object id. Supports fp16/fp32 autocast (bf16 available for legacy alignment).

Example:
  python run_inference.py --tag dev_b0_zs_l --videos data/splits/s1_dev.json \
    --data-root /mnt/workspace/datasets/MOSEv2 --pred-root results/preds/dev_b0_zs_l \
    --model-cfg configs/sam2.1/sam2.1_hiera_l.yaml \
    --ckpt /mnt/workspace/models/sam2/sam2.1_hiera_large.pt --dtype fp16
"""

import argparse
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image


def gray_palette():
    pal = []
    for i in range(256):
        pal.extend([i, i, i])
    return pal


PALETTE = gray_palette()


def load_label(path):
    return np.asarray(Image.open(path).convert("P"))


def save_label(path, label):
    im = Image.fromarray(label, mode="P")
    im.putpalette(PALETTE)
    im.save(path, compress_level=3)


def dtype_from_name(name):
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--data-root", default="/mnt/workspace/datasets/MOSEv2")
    ap.add_argument("--ann-root", default=None, help="GT dir (default <data-root>/Annotations)")
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_train.json")
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--model-cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument(
        "--ckpt", default="/mnt/workspace/models/sam2/sam2.1_hiera_large.pt"
    )
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--max-frames", type=int, default=1200)
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--force", action="store_true", default=False)
    ap.add_argument("--hydra-overrides", nargs="*", default=None)
    ap.add_argument("--num-prev-frames-to-promote", type=float, default=4)
    ap.add_argument("--low-quality-threshold", type=float, default=0.6)
    ap.add_argument("--out", default=None, help="run summary dir (default pred-root)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sam2.build_sam import build_sam2_video_predictor

    with open(args.meta) as f:
        meta_all = json.load(f)["videos"]
    with open(args.videos) as f:
        vids = json.load(f)
    if isinstance(vids, dict):
        vids = vids.get("videos", [])
    vids = [v for v in vids if v in meta_all]

    frame_root = os.path.join(args.data_root, "JPEGImages")
    ann_root = args.ann_root or os.path.join(args.data_root, "Annotations")
    os.makedirs(args.pred_root, exist_ok=True)
    out_dir = args.out or args.pred_root
    os.makedirs(out_dir, exist_ok=True)

    overrides = args.hydra_overrides or [
        "++model.non_overlap_masks=true",
        "++model.non_overlap_masks_for_mem_enc=true",
    ]
    build_kwargs = dict(
        config_file=args.model_cfg,
        ckpt_path=args.ckpt,
        device="cuda",
        hydra_overrides_extra=overrides,
        apply_postprocessing=False,
        num_prev_frames_to_promote=args.num_prev_frames_to_promote,
        low_quality_threshold=args.low_quality_threshold,
    )
    predictor = build_sam2_video_predictor(**build_kwargs)
    amp_dtype = dtype_from_name(args.dtype)
    print(
        f"START tag={args.tag} videos={len(vids)} dtype={args.dtype} "
        f"cfg={args.model_cfg} ckpt={args.ckpt}",
        flush=True,
    )

    stats = {"done": 0, "skipped_done": 0, "skipped_len": 0, "failed": 0, "frames": 0}
    t0 = time.time()
    processed = 0
    for vid in vids:
        if args.limit_videos and processed >= args.limit_videos:
            break
        meta = meta_all[vid]
        n = int(meta["length"])
        frame_stems = [os.path.splitext(f)[0] for f in meta["frames"]]
        pdir = os.path.join(args.pred_root, vid)
        marker = os.path.join(pdir, ".complete")
        if os.path.exists(marker) and not args.force:
            stats["skipped_done"] += 1
            continue
        if n > args.max_frames:
            stats["skipped_len"] += 1
            print(f"SKIP {vid}: length {n} > {args.max_frames}", flush=True)
            continue
        try:
            os.makedirs(pdir, exist_ok=True)
            state = predictor.init_state(
                video_path=os.path.join(frame_root, vid),
                offload_video_to_cpu=True,
                offload_state_to_cpu=False,
                async_loading_frames=True,
            )
            h = int(state["video_height"])
            w = int(state["video_width"])
            ann0 = load_label(os.path.join(ann_root, vid, frame_stems[0] + ".png"))
            if ann0.shape != (h, w):
                ann0 = np.asarray(
                    Image.fromarray(ann0).resize((w, h), Image.NEAREST)
                )
            obj_ids0 = [int(x) for x in np.unique(ann0) if x > 0]
            for oid in obj_ids0:
                predictor.add_new_mask(
                    state, frame_idx=0, obj_id=oid, mask=(ann0 == oid).astype(np.uint8)
                )
            if obj_ids0:
                with torch.inference_mode(), torch.autocast(
                    "cuda", dtype=amp_dtype
                ):
                    for fi, obj_ids, mask_logits in predictor.propagate_in_video(
                        state
                    ):
                        masks = (mask_logits > 0)[:, 0].cpu().numpy()
                        label = np.zeros((h, w), dtype=np.uint8)
                        for i in np.argsort(obj_ids):
                            label[masks[i]] = obj_ids[i]
                        save_label(
                            os.path.join(pdir, frame_stems[fi] + ".png"), label
                        )
                        stats["frames"] += 1
            else:
                blank = np.zeros((h, w), dtype=np.uint8)
                for stem in frame_stems:
                    save_label(os.path.join(pdir, stem + ".png"), blank)
            with open(marker, "w") as f:
                f.write(f"dtype={args.dtype}\n")
            del state
            gc.collect()
            torch.cuda.empty_cache()
            stats["done"] += 1
            processed += 1
            print(
                f"DONE {vid} len={n} objs={len(obj_ids0)} "
                f"({stats['done']}/{len(vids)}) elapsed={time.time() - t0:.0f}s",
                flush=True,
            )
        except Exception as e:
            stats["failed"] += 1
            print(f"FAIL {vid}: {type(e).__name__}: {e}", flush=True)
            print(traceback.format_exc()[-1500:], flush=True)
            try:
                del predictor
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()
            predictor = build_sam2_video_predictor(**build_kwargs)
            continue

    summary = {
        "tag": args.tag,
        "dtype": args.dtype,
        "model_cfg": args.model_cfg,
        "ckpt": os.path.abspath(args.ckpt),
        "videos": len(vids),
        "processed": stats["done"],
        "skipped_already_done": stats["skipped_done"],
        "skipped_too_long": stats["skipped_len"],
        "failed": stats["failed"],
        "frames": stats["frames"],
        "wall_seconds": time.time() - t0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("RUN_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
