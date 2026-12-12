#!/usr/bin/env python3
"""Run official SAM2.1-Large (+RCMS/MSS) inference on the MOSEv2 valid split.

Fallback/contingency runner for Agent C (A normally owns valid inference).

Usage:
  python run_valid.py --data /tmp/valid433 --meta /mnt/workspace/datasets/MOSEv2/meta_valid.json \
    --out /mnt/workspace/cv_group/results/valid_o0_rcms --cim 0
  # CIM with competitor cache:
  python run_valid.py ... --cim 1 --comp-dir /mnt/workspace/cv_group/cim/mining/out

Notes:
- first-frame annotation can be flat palette (<ann>/<vid>/00000.png) or per-object
  (<ann>/<vid>/<obj>/00000.png).
- --fallback-ann <dir> can provide first-frame masks when the valid archive lacks them
  (e.g. teacher output frame 00000 for 418 videos).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/mnt/workspace/cv_group/cim/handoff_a/core/sam2_rcms_cim")
from sam2.build_sam import build_sam2_video_predictor
sys.path.insert(0, "/mnt/workspace/cv_group/cim/mining")
from comp_loader import apply_to_state


def frames_in(vdir):
    fs = [f for f in os.listdir(vdir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return sorted(fs, key=lambda f: int(os.path.splitext(f)[0]))


def load_first_mask(ann_root, vid, fallback_root=None):
    d = os.path.join(ann_root, vid)
    p = os.path.join(d, "00000.png")
    if os.path.exists(p):
        return np.array(Image.open(p))
    # per-object layout -> palette
    if os.path.isdir(d):
        objs = []
        for name in os.listdir(d):
            q = os.path.join(d, name, "00000.png")
            if os.path.isfile(q):
                objs.append((int(name) if name.isdigit() else len(objs) + 1, q))
        if objs:
            objs.sort()
            arr0 = np.array(Image.open(objs[0][1]))
            out = np.zeros(arr0.shape[:2], np.uint8)
            for oid, q in objs:
                m = np.array(Image.open(q))
                if m.ndim == 3:
                    m = m[..., 0]
                out[m > 127] = oid
            return out
    if fallback_root:
        p = os.path.join(fallback_root, vid, "00000.png")
        if os.path.exists(p):
            return np.array(Image.open(p))
    raise FileNotFoundError(f"no first-frame annotation for {vid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root with JPEGImages/ and Annotations/")
    ap.add_argument("--meta", default="/mnt/workspace/datasets/MOSEv2/meta_valid.json")
    ap.add_argument("--videos", default=None, help="json list; default all meta videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml")
    ap.add_argument("--ckpt", default="/mnt/workspace/models/sam2/checkpoints/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt")
    ap.add_argument("--cim", type=int, default=0)
    ap.add_argument("--comp-dir", default=None)
    ap.add_argument("--fallback-ann", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    meta = json.load(open(args.meta))["videos"]
    vids = json.load(open(args.videos)) if args.videos else sorted(meta)
    vids = vids[args.start : (args.start + args.limit if args.limit else None)]
    print(f"videos={len(vids)} cim={args.cim} out={args.out}", flush=True)

    predictor = build_sam2_video_predictor(
        config_file=args.cfg, ckpt_path=args.ckpt, apply_postprocessing=False,
        vos_optimized=False, hydra_overrides_extra=["++model.non_overlap_masks=true"],
        num_prev_frames_to_promote=4, low_quality_threshold=0.6,
    )
    predictor.cim_enabled = bool(args.cim)
    predictor.cim_redetect_enabled = bool(args.cim)
    predictor.cim_use_anchors = True
    predictor.cim_lambda_pos = 0.3
    predictor.cim_lambda_neg = 0.5
    predictor.cim_redetect_tau_low = 0.10
    predictor.cim_redetect_tau_gap = 0.25
    predictor.cim_switch_margin = 0.15
    predictor.cim_redetect_radius = 8
    predictor.cim_redetect_stride = 2
    predictor.cim_map_neg_weight = 0.5

    t_start = time.time()
    done = 0
    for i, vid in enumerate(vids):
        vdir = os.path.join(args.data, "JPEGImages", vid)
        odir = os.path.join(args.out, vid)
        if not os.path.isdir(vdir):
            print(f"[{i+1}/{len(vids)}] {vid} MISSING FRAMES", flush=True)
            continue
        frames = frames_in(vdir)
        if os.path.isdir(odir) and len(os.listdir(odir)) >= len(frames):
            print(f"[{i+1}/{len(vids)}] {vid} skip ({len(frames)} frames)", flush=True)
            done += 1
            continue
        try:
            mask0 = load_first_mask(os.path.join(args.data, "Annotations"), vid, args.fallback_ann)
            ids = [int(v) for v in np.unique(mask0) if v > 0]
            if not ids:
                raise RuntimeError("no foreground in first-frame mask")
            state = predictor.init_state(video_path=vdir, async_loading_frames=False)
            h, w = state["video_height"], state["video_width"]
            if args.cim and args.comp_dir:
                apply_to_state(predictor, state, args.comp_dir, vid)
            for oid in ids:
                predictor.add_new_mask(state, 0, oid, mask0 == oid)
            os.makedirs(odir, exist_ok=True)
            n = 0
            t0 = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                for idx, _, scores in predictor.propagate_in_video(state):
                    scores = scores.float()
                    if scores.shape[0] > 1:
                        scores = predictor._apply_non_overlapping_constraints(scores)
                    m = np.zeros((h, w), np.uint8)
                    for j in range(scores.shape[0]):
                        m[(scores[j, 0] > 0).cpu().numpy()] = ids[j]
                    Image.fromarray(m).save(os.path.join(odir, f"{idx:05d}.png"))
                    n += 1
            del state
            torch.cuda.empty_cache()
            print(f"[{i+1}/{len(vids)}] {vid} frames={n} {time.time()-t0:.1f}s", flush=True)
            done += 1
        except Exception as exc:
            print(f"[{i+1}/{len(vids)}] {vid} ERROR {exc}", flush=True)
    print(f"done {done}/{len(vids)} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
