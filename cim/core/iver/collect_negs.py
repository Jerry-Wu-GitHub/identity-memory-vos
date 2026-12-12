#!/usr/bin/env python3
"""Collect CIM grid hard-negative prototypes at the first frame.

For every video/object this saves the 1/16 hard-negative bank (`neg`, Nneg x 256)
and the target prototype (`pos`, 256) produced by CIM initialization. These are
used as extra verifier features (negative evidence) during IVer training.

Usage:
  python iver/collect_negs.py --video-dir /tmp/mose_train_pool/JPEGImages \
    --ann-dir /tmp/mose_train_pool/Annotations --videos data/splits/pool_m1.json \
    --out-dir /tmp/iver_neg_m1
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sam2.build_sam import build_sam2_video_predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--ckpt", default="/mnt/workspace/models/sam2/sam2.1_hiera_large.pt")
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--ann-dir", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    predictor = build_sam2_video_predictor(
        config_file=args.cfg,
        ckpt_path=args.ckpt,
        apply_postprocessing=False,
        vos_optimized=False,
        hydra_overrides_extra=["++model.non_overlap_masks=true"],
    )
    predictor.cim_enabled = True
    videos = json.load(open(args.videos))
    if args.limit:
        videos = videos[: args.limit]
    for i, vid in enumerate(videos):
        vdir = os.path.join(args.video_dir, vid)
        adir = os.path.join(args.ann_dir, vid)
        if not os.path.isdir(vdir) or not os.path.exists(os.path.join(adir, "00000.png")):
            print(f"[{i+1}/{len(videos)}] {vid} SKIP missing", flush=True)
            continue
        try:
            gt = np.array(Image.open(os.path.join(adir, "00000.png")).convert("P"))
            ids = [int(x) for x in np.unique(gt) if x > 0]
            state = predictor.init_state(video_path=vdir, async_loading_frames=False)
            for oid in ids:
                predictor.add_new_mask(state, frame_idx=0, obj_id=oid, mask=(gt == oid))
            objs, offs, negs, poss = [], [0], [], []
            for oid in ids:
                oi = predictor._obj_id_to_idx(state, oid)
                od = state["output_dict_per_obj"][oi]
                cim = od.get("_cim", {})
                neg = cim.get("neg")
                pos = cim.get("pos")
                if neg is None or pos is None or neg.numel() == 0:
                    continue
                n = neg.detach().float().cpu().numpy().astype(np.float16)
                p = pos.detach().float().cpu().reshape(-1).numpy().astype(np.float16)
                objs.append(oid)
                negs.append(n)
                poss.append(p)
                offs.append(offs[-1] + len(n))
            if negs:
                np.savez_compressed(
                    os.path.join(args.out_dir, vid + ".npz"),
                    obj=np.array(objs, dtype=np.int16),
                    off=np.array(offs, dtype=np.int32),
                    neg=np.concatenate(negs, axis=0),
                    pos=np.stack(poss, axis=0),
                )
            del state
            print(f"[{i+1}/{len(videos)}] {vid} objs={len(objs)} negs={sum(len(x) for x in negs)}", flush=True)
        except Exception as exc:  # keep going
            print(f"[{i+1}/{len(videos)}] {vid} FAILED {type(exc).__name__}: {exc}", flush=True)
    print("COLLECT_NEG_DONE", flush=True)


if __name__ == "__main__":
    main()
