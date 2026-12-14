"""D7: DINO-conditioned W=3 shadow chain.

Uses D5 candidate generation (image-grid candidates at t,t+1,t+2) and D6 DINOv2
features. Chain score = mean(DINO max-cosine to first/last templates)
+ 0.3*mean(GridVer p) + 0.2*mean(mask IoU). Evaluates top-1/top-k on the
5 hard videos / 23 events.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/mnt/workspace/cv_group/cim/core")

from d5_shadow_chain import gen
from d6_dino_rerank import crop_dino, dino_feats
from make_image_grid import desc_for_masks, iou, load_frame, load_gt
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from train_gridver import IVer

torch.set_grad_enabled(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--events-json", required=True)
    ap.add_argument("--videos", default="0zp43ehc,3k6x255n,5s7d1x2b,zlxq5x54,e3dcd186")
    ap.add_argument("--gridver", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--radius", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    vs = set(v.strip() for v in args.videos.split(",") if v.strip())
    events = [e for e in json.load(open(args.events_json))["events"] if e["vid"] in vs]
    ck = torch.load(args.gridver, map_location="cpu", weights_only=False)
    gridver = IVer(dim=int(ck["input_dim"]), hidden=int(ck.get("hidden", 256))).to(args.device)
    gridver.load_state_dict(ck["state_dict"])
    gridver.eval()
    try:
        dino = torch.hub.load(
            "/root/.cache/torch/hub/facebookresearch_dinov2_main",
            "dinov2_vits14",
            source="local",
        ).to(args.device).eval()
    except Exception:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(args.device).eval()
    predictor = SAM2ImagePredictor(build_sam2(args.cfg, args.ckpt, device=args.device))
    cache = {}
    rows = []
    for e in events:
        vid = e["vid"]; oid = int(e["oid"]); t = int(e["reappear_frame"])
        key = (vid, oid)
        if key not in cache:
            gt0 = load_gt(args.data_root, vid, 0)
            m0 = gt0 == oid
            if m0.sum() == 0:
                cache[key] = None
            else:
                f0 = load_frame(args.data_root, vid, 0)
                predictor.set_image(f0)
                anchor = desc_for_masks(predictor, [m0], batch=1)[0]
                c0 = crop_dino(f0, m0)
                hist0 = None
                cache[key] = (anchor, float(m0.mean()), c0, hist0)
        pair = cache[key]
        if pair is None:
            continue
        anchor, anchor_area, first_crop, _ = pair
        ls = max(0, t - int(e["absent_len"]) - 1)
        gt_ls = load_gt(args.data_root, vid, ls)
        mls = gt_ls == oid
        if mls.sum() == 0:
            continue
        ys, xs = np.where(mls)
        ls_cx, ls_cy = float(xs.mean()), float(ys.mean())
        last_frame = load_frame(args.data_root, vid, ls)
        last_crop = crop_dino(last_frame, mls)
        # D5 gen needs color hist; import from d5 module
        from d5_shadow_chain import color_hist
        last_hist = color_hist(last_frame, mls)
        first_frame = load_frame(args.data_root, vid, 0)
        first_hist = color_hist(first_frame, load_gt(args.data_root, vid, 0) == oid)
        frames = []
        for u in [t, t + 1, t + 2]:
            jp = os.path.join(args.data_root, "JPEGImages", vid, f"{u:05d}.jpg")
            if not os.path.exists(jp):
                break
            gt = load_gt(args.data_root, vid, u) == oid
            frames.append((u, load_frame(args.data_root, vid, u), gt))
        if len(frames) < 3:
            continue
        cs = []
        for (u, fr, gt) in frames:
            cs.append(
                gen(
                    predictor, fr, gt, oid, ls_cx, ls_cy, args.radius, args.stride,
                    anchor, anchor_area, gridver, args.device, last_hist, first_hist,
                )
            )
        if not cs[0] or not cs[1] or not cs[2]:
            continue
        tfeats = dino_feats(dino, [c for c in [first_crop, last_crop] if c is not None])
        if len(tfeats) == 0:
            continue
        for ci, cand_list in enumerate(cs):
            crops = [crop_dino(frames[ci][1], c["mask"]) for c in cand_list]
            keep = [i for i, c in enumerate(crops) if c is not None]
            feats = dino_feats(dino, [crops[i] for i in keep])
            sims = feats @ tfeats.T
            dsim = sims.max(1)
            for j, i in enumerate(keep):
                cand_list[i]["dino_sim"] = float(dsim[j])
        for c0 in cs[0]:
            if "dino_sim" not in c0:
                continue
            c1 = max(cs[1], key=lambda c: iou(c0["mask_small"], c["mask_small"]))
            i1 = iou(c0["mask_small"], c1["mask_small"])
            c2 = max(cs[2], key=lambda c: iou(c1["mask_small"], c["mask_small"]))
            i2 = iou(c1["mask_small"], c2["mask_small"])
            c0["chain"] = [c0, c1, c2]
            c0["chain_iou"] = [float(i1), float(i2)]
            c0["chain_ok"] = bool(i1 >= 0.25 and i2 >= 0.25)
        cues = {
            "p_t": lambda c: c["p"],
            "dino_chain": lambda c: (
                np.mean([x.get("dino_sim", 0.0) for x in c["chain"]]) if c["chain_ok"] else -1
            ),
            "dino_p_chain": lambda c: (
                np.mean([x.get("dino_sim", 0.0) for x in c["chain"]])
                + 0.3 * np.mean([x["p"] for x in c["chain"]])
                if c["chain_ok"] else -1
            ),
            "dino_p_iou_chain": lambda c: (
                np.mean([x.get("dino_sim", 0.0) for x in c["chain"]])
                + 0.3 * np.mean([x["p"] for x in c["chain"]])
                + 0.2 * np.mean(c["chain_iou"])
                if c["chain_ok"] else -1
            ),
        }
        res = {"vid": vid, "frame": t, "obj": oid, "ceiling": any(c["iou_gt"] >= 0.5 for c in cs[0])}
        for name, fn in cues.items():
            sel = max(cs[0], key=fn)
            res[name] = {"iou": float(sel["iou_gt"]), "correct": bool(sel["iou_gt"] >= 0.5)}
        rows.append(res)
        print(res, flush=True)
    if rows:
        n = len(rows); ceil = sum(r["ceiling"] for r in rows)
        print("events", n, "ceiling", ceil)
        for name in ["p_t", "dino_chain", "dino_p_chain", "dino_p_iou_chain"]:
            hit = sum(r[name]["correct"] for r in rows)
            print(name, hit, "/", n, "rate", round(hit / n, 3), "recall", round(hit / max(ceil, 1), 3))
        if args.out:
            json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
