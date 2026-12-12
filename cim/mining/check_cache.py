#!/usr/bin/env python3
"""Self-check a competitor cache produced by amg_cache.py.

Verifies per target: PNG decode, size/area match, RLE roundtrip, IoU<=0.1,
area_ratio bounds, sim == cosine(npz target, npz comp[row]).
"""

import argparse
import base64
import json
import os

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/mnt/workspace/cv_group/cim/mining/out")
    args = ap.parse_args()
    root = args.cache
    files = sorted(os.listdir(os.path.join(root, "competitors")))
    n_err = 0
    n_comp = 0
    for fn in files:
        if not fn.endswith(".json"):
            continue
        video = fn[:-5]
        d = json.load(open(os.path.join(root, "competitors", fn)))
        z = np.load(os.path.join(root, "emb", f"{video}.npz"))
        for oid, t in d["targets"].items():
            tmask = np.array(Image.open(os.path.join(root, t["target_mask_png"])).convert("L")) > 127
            assert tmask.sum() == t["area"], (video, oid, "target area mismatch")
            tpos = z[f"target_{oid}"].astype(np.float32)
            cemb = z.get(f"comp_{oid}")
            for k, c in enumerate(t["competitors"]):
                n_comp += 1
                pm = os.path.join(root, c["mask_png"])
                m = np.array(Image.open(pm).convert("L")) > 127
                if m.shape != tuple(d["frame_size"]):
                    print("ERR size", video, oid, k, m.shape)
                    n_err += 1
                if int(m.sum()) != c["area"]:
                    print("ERR area", video, oid, k, m.sum(), c["area"])
                    n_err += 1
                rle = {"size": list(m.shape), "counts": base64.b64decode(c["mask_rle"])}
                mr = mask_utils.decode(rle) > 0
                if not np.array_equal(mr, m):
                    print("ERR rle", video, oid, k)
                    n_err += 1
                inter = np.logical_and(m, tmask).sum()
                union = np.logical_or(m, tmask).sum()
                iou = inter / max(union, 1)
                if abs(iou - c["iou_target"]) > 1e-4:
                    print("ERR iou", video, oid, k, iou, c["iou_target"])
                    n_err += 1
                ratio = m.sum() / max(tmask.sum(), 1)
                if abs(ratio - c["area_ratio"]) > 1e-3:
                    print("ERR ratio", video, oid, k, ratio, c["area_ratio"])
                    n_err += 1
                if not (0.25 <= ratio <= 4.0 and iou < 0.1):
                    print("ERR filter", video, oid, k, ratio, iou)
                    n_err += 1
                if cemb is not None and c["embedding_row"] < len(cemb):
                    sim = float(np.dot(tpos, cemb[c["embedding_row"]].astype(np.float32)))
                    if abs(sim - c["sim"]) > 2e-3:
                        print("ERR sim", video, oid, k, sim, c["sim"])
                        n_err += 1
    print(f"videos={len([f for f in files if f.endswith('.json')])} competitors={n_comp} errors={n_err}")
    raise SystemExit(1 if n_err else 0)


if __name__ == "__main__":
    main()
